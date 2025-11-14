//! Gateway + routing + inference integration over mock backends (no network,
//! no cost): routing, fallback, privacy, caching, streaming, cancellation,
//! breaker and resource-aware behaviour.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use rift_cache_engine::CacheEngine;
use rift_cache_engine::CacheEngineConfig;
use rift_cache_engine::memory::{MemoryIndex, MemoryKv};
use rift_cache_engine::testing::HashEmbedder;
use rift_common::api::{DependencyStatus, ErrorResponse, ReadinessResponse};
use rift_common::{AppConfig, InferenceConfig};
use rift_embedding_engine::EmbeddingService;
use rift_gateway::inference::InferenceHub;
use rift_gateway::{AppState, build_router};
use rift_inference_adapter::{InferenceBackend, InferenceError, MockBackend, MockBehavior};
use rift_routing_engine::ModelRegistry;
use serde_json::{Value, json};
use tower::ServiceExt;

const REGISTRY: &str = r#"{"models":[
  {"id":"rift-local","provider":"llama.cpp","location":"local","backend":"llama","upstream_model":"rift-local","max_complexity":"medium","context_tokens":4096,"max_output_tokens":1024},
  {"id":"rift-cloud","provider":"openrouter","location":"cloud","backend":"litellm","upstream_model":"rift-cloud","max_complexity":"high","context_tokens":32768,"max_output_tokens":4096,"price":{"input_per_mtok_usd":1.0,"output_per_mtok_usd":2.0}}
]}"#;

const HARD: &str =
    "Analyze and compare these two architecture designs step by step:\n```rust\nfn a(){}\n```";

struct Env {
    app: Router,
    hub: Arc<InferenceHub>,
    local: Arc<MockBackend>,
    cloud: Arc<MockBackend>,
    cache: Arc<CacheEngine>,
}

fn mk_env(tune: impl FnOnce(&mut InferenceConfig)) -> Env {
    let local = Arc::new(
        MockBackend::new("llama", MockBehavior::Reply("jawaban lokal".into()))
            .with_models(&["rift-local"]),
    );
    let cloud = Arc::new(
        MockBackend::new("litellm", MockBehavior::Reply("jawaban cloud".into()))
            .with_models(&["rift-cloud"])
            .with_reported_cost(0.00123),
    );
    let mut cfg = InferenceConfig {
        enabled: true,
        health_ttl: Duration::ZERO,
        breaker_failure_threshold: 2,
        breaker_cooldown: Duration::from_secs(60),
        local_queue_wait: Duration::from_millis(100),
        ..InferenceConfig::default()
    };
    tune(&mut cfg);
    let mut backends: HashMap<String, Arc<dyn InferenceBackend>> = HashMap::new();
    backends.insert("llama".into(), local.clone());
    backends.insert("litellm".into(), cloud.clone());
    let hub = Arc::new(InferenceHub::new(
        &cfg,
        ModelRegistry::from_json(REGISTRY).unwrap(),
        backends,
    ));

    let kv = Arc::new(MemoryKv::new());
    let index = Arc::new(MemoryIndex::new(64));
    let embeddings = EmbeddingService::ready(Arc::new(HashEmbedder::new(64)), Default::default());
    let cache = Arc::new(CacheEngine::new(
        kv,
        Some(index),
        embeddings,
        CacheEngineConfig {
            semantic_threshold: 0.99,
            ..CacheEngineConfig::default()
        },
    ));
    let mut app_cfg = AppConfig::default();
    app_cfg.cache.dev_tenant_id = "tenant-dev".into();
    app_cfg.inference = cfg;
    let state = AppState::with_cache(app_cfg, cache.clone()).with_hub(hub.clone());
    Env {
        app: build_router(state),
        hub,
        local,
        cloud,
        cache,
    }
}

fn env() -> Env {
    mk_env(|_| {})
}

async fn post(
    app: &Router,
    body: Value,
    extra: &[(&str, &str)],
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json");
    for (k, v) in extra {
        req = req.header(*k, *v);
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let (parts, body) = resp.into_parts();
    (
        parts.status,
        parts.headers,
        body.collect().await.unwrap().to_bytes().to_vec(),
    )
}

fn chat(text: &str) -> Value {
    json!({"messages":[{"role":"user","content":text}]})
}

fn h<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
}

/// Wait for the (asynchronous) cache write without issuing probing requests
/// that would themselves miss and call the backend.
async fn wait_for_store(cache: &CacheEngine, expected: u64) {
    for _ in 0..80 {
        if cache.stats().stores >= expected {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("response was never cached");
}

#[tokio::test]
async fn simple_request_routes_local_and_is_cached() {
    let e = env();
    let (s, headers, body) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert_eq!(h(&headers, "x-rift-model"), "rift-local");
    assert_eq!(h(&headers, "x-rift-reason"), "local_preferred");
    assert_eq!(h(&headers, "x-rift-cache"), "miss");
    assert_eq!(h(&headers, "x-rift-fallback"), "false");
    assert_eq!(
        h(&headers, "x-rift-cost-usd"),
        "",
        "local price unconfigured => cost unavailable, not 0"
    );
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "jawaban lokal");
    assert_eq!(v["model"], "rift-local");

    wait_for_store(&e.cache, 1).await;
    let (_, hit, _) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(h(&hit, "x-rift-route"), "cache");
    assert_eq!(h(&hit, "x-rift-cache"), "hit-exact");
    assert_eq!(e.local.calls(), 1, "second request served from cache");
}

#[tokio::test]
async fn complex_request_routes_to_cloud_with_cost_metadata() {
    let e = env();
    let (s, headers, _) = post(&e.app, chat(HARD), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "cloud");
    assert_eq!(h(&headers, "x-rift-reason"), "complexity_favours_cloud");
    assert_eq!(h(&headers, "x-rift-complexity"), "high");
    assert_eq!(h(&headers, "x-rift-cost-kind"), "estimated");
    assert_eq!(h(&headers, "x-rift-provider-cost-usd"), "0.00123000");
    assert!(!h(&headers, "x-rift-est-cost-usd").is_empty());
    assert_eq!(e.local.calls(), 0);
}

#[tokio::test]
async fn local_failure_falls_back_to_cloud() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::Timeout));
    let (s, headers, body) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "cloud");
    assert_eq!(h(&headers, "x-rift-fallback"), "true");
    assert_eq!(h(&headers, "x-rift-attempts"), "2");
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["choices"][0]["message"]["content"],
        "jawaban cloud"
    );
}

#[tokio::test]
async fn cloud_failure_falls_back_to_local_best_effort() {
    let e = env();
    e.cloud
        .set_behavior(MockBehavior::Fail(InferenceError::Upstream(500)));
    let (s, headers, _) = post(&e.app, chat(HARD), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert_eq!(h(&headers, "x-rift-fallback"), "true");
}

#[tokio::test]
async fn total_failure_returns_envelope_and_is_not_cached() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::Timeout));
    e.cloud
        .set_behavior(MockBehavior::Fail(InferenceError::Unavailable(
            "down".into(),
        )));
    let (s, _, body) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    let err: ErrorResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(err.error.code, "inference_unavailable");
    assert!(
        !String::from_utf8_lossy(&body).contains("down"),
        "upstream detail must not leak"
    );
    assert_eq!(e.cache.stats().stores, 0);

    // After recovery nothing stale/erroneous is served from cache.
    e.local.set_behavior(MockBehavior::Reply("pulih".into()));
    let (s, headers, _) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-cache"), "miss");
}

#[tokio::test]
async fn bad_request_from_upstream_does_not_trigger_fallback() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::BadRequest(
            "too long".into(),
        )));
    let (s, _, body) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "inference_bad_request"
    );
    assert_eq!(e.cloud.calls(), 0);
}

#[tokio::test]
async fn sensitive_requests_never_reach_cloud() {
    let e = env();
    let sensitive = format!("{HARD}\nemail saya budi@example.com");
    let (s, headers, _) = post(&e.app, chat(&sensitive), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert_eq!(h(&headers, "x-rift-reason"), "privacy_restricted_to_local");

    // Local failure must NOT fall back to cloud for sensitive data.
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::Timeout));
    let (s, _, body) = post(&e.app, chat(&format!("{sensitive} lagi")), &[]).await;
    assert_eq!(s, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "inference_timeout"
    );
    assert_eq!(e.cloud.calls(), 0, "cloud must never see sensitive content");

    // Local down at routing time -> refused outright (403), not rerouted.
    e.local.set_health(DependencyStatus::Unavailable);
    let (s, _, body) = post(&e.app, chat(&format!("{sensitive} ketiga")), &[]).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "privacy_policy_blocked"
    );
    assert_eq!(e.cloud.calls(), 0);
}

#[tokio::test]
async fn client_can_force_local_but_cannot_override_tenant_policy() {
    let e = env();
    let (_, headers, _) = post(&e.app, chat(HARD), &[("x-rift-privacy", "local-only")]).await;
    assert_eq!(h(&headers, "x-rift-route"), "local");
    // A header claiming cloud is fine cannot relax a tenant that forbids cloud.
    let e2 = mk_env(|c| c.tenant_cloud_allowed = false);
    let (_, headers, _) = post(&e2.app, chat(HARD), &[("x-rift-privacy", "cloud-ok")]).await;
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert_eq!(e2.cloud.calls(), 0);
}

#[tokio::test]
async fn unknown_and_pinned_models() {
    let e = env();
    let mut b = chat("Halo");
    b["model"] = json!("gpt-nope");
    let (s, _, body) = post(&e.app, b, &[]).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "model_not_found"
    );

    let mut b = chat("Halo pinned");
    b["model"] = json!("rift-cloud");
    let (_, headers, _) = post(&e.app, b, &[]).await;
    assert_eq!(h(&headers, "x-rift-route"), "cloud");
    assert_eq!(h(&headers, "x-rift-reason"), "pinned_model");
}

#[tokio::test]
async fn successful_completion_is_stored_exactly_once() {
    let e = env();
    let (s, _, _) = post(&e.app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::OK);
    wait_for_store(&e.cache, 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(e.cache.stats().stores, 1);
}

#[tokio::test]
async fn circuit_breaker_opens_and_routing_skips_the_backend() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::Unavailable("x".into())));
    for i in 0..2 {
        let (s, headers, _) = post(&e.app, chat(&format!("Halo {i}")), &[]).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(h(&headers, "x-rift-fallback"), "true");
    }
    assert_eq!(e.local.calls(), 2);
    // Threshold (2) reached: local is skipped at routing time, no more calls.
    let (_, headers, _) = post(&e.app, chat("Halo 3"), &[]).await;
    assert_eq!(h(&headers, "x-rift-route"), "cloud");
    assert_eq!(h(&headers, "x-rift-reason"), "local_ineligible_used_cloud");
    assert_eq!(h(&headers, "x-rift-attempts"), "1");
    assert_eq!(e.local.calls(), 2);

    let status = e.hub.status().await;
    let local = status.models.iter().find(|m| m.id == "rift-local").unwrap();
    assert!(!local.available);
    assert_eq!(local.detail.as_deref(), Some("circuit open"));
}

#[tokio::test]
async fn local_saturation_routes_to_cloud() {
    let e = mk_env(|c| {
        c.local_max_concurrent = 1;
        c.local_max_queue = 0;
    });
    e.local.set_behavior(MockBehavior::Slow(
        Duration::from_millis(400),
        "lambat".into(),
    ));
    let app = e.app.clone();
    let slow = tokio::spawn(async move { post(&app, chat("Halo satu"), &[]).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(e.hub.resources().local_inflight, 1);
    let (_, headers, _) = post(&e.app, chat("Halo dua"), &[]).await;
    assert_eq!(
        h(&headers, "x-rift-route"),
        "cloud",
        "local runtime at capacity"
    );
    let (s, headers, _) = slow.await.unwrap();
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert_eq!(e.hub.resources().local_inflight, 0);
}

#[tokio::test]
async fn deadline_hint_bounds_slow_backends() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Slow(Duration::from_secs(5), "x".into()));
    e.cloud
        .set_behavior(MockBehavior::Slow(Duration::from_secs(5), "x".into()));
    let started = std::time::Instant::now();
    let (s, _, body) = post(&e.app, chat("Halo"), &[("x-rift-deadline-ms", "300")]).await;
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "deadline not honoured"
    );
    assert_eq!(s, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "inference_timeout"
    );
}

fn sse_events(body: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(body)
        .split("\n\n")
        .filter_map(|b| b.trim().strip_prefix("data:").map(|d| d.trim().to_owned()))
        .collect()
}

#[tokio::test]
async fn streaming_end_to_end_bypasses_cache() {
    let e = env();
    let mut b = chat("Halo stream");
    b["stream"] = json!(true);
    let (s, headers, body) = post(&e.app, b.clone(), &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert!(h(&headers, header::CONTENT_TYPE.as_str()).starts_with("text/event-stream"));
    assert_eq!(h(&headers, "x-rift-route"), "local");
    assert!(!h(&headers, "x-rift-ttft-ms").is_empty());
    let ev = sse_events(&body);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let first: Value = serde_json::from_str(&ev[0]).unwrap();
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    let text: String = ev
        .iter()
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| {
            v["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(text, "jawaban lokal");
    assert!(ev.iter().any(|d| d.contains("\"finish_reason\":\"stop\"")));
    assert!(
        ev.iter().any(|d| d.contains("\"usage\"")),
        "usage chunk present"
    );

    // Batch 1 decision: streaming requests neither read nor write the cache.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(e.cache.stats().stores, 0);
    let (_, headers, _) = post(&e.app, b, &[]).await;
    assert_eq!(
        h(&headers, "x-rift-route"),
        "local",
        "second streamed request hits the backend again"
    );
    assert_eq!(e.local.calls(), 2);
}

#[tokio::test]
async fn stream_falls_back_before_first_token() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::Fail(InferenceError::Unavailable("x".into())));
    let mut b = chat("Halo");
    b["stream"] = json!(true);
    let (s, headers, body) = post(&e.app, b, &[]).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h(&headers, "x-rift-route"), "cloud");
    assert_eq!(h(&headers, "x-rift-fallback"), "true");
    assert_eq!(sse_events(&body).last().unwrap(), "[DONE]");
}

#[tokio::test]
async fn mid_stream_failure_ends_with_error_event_and_is_not_cached() {
    let e = env();
    e.local.set_behavior(MockBehavior::StreamThenFail(
        vec!["sebagian ".into()],
        InferenceError::Unavailable("boom".into()),
    ));
    let mut b = chat("Halo putus");
    b["stream"] = json!(true);
    let (s, _, body) = post(&e.app, b, &[]).await;
    assert_eq!(s, StatusCode::OK, "headers were already sent");
    let ev = sse_events(&body);
    assert!(ev.iter().any(|d| d.contains("sebagian")));
    let last: Value = serde_json::from_str(ev.last().unwrap()).unwrap();
    assert_eq!(last["error"]["code"], "inference_unavailable");
    assert!(
        !ev.iter().any(|d| d == "[DONE]"),
        "incomplete stream must not look complete"
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(e.cache.stats().stores, 0);
}

#[tokio::test]
async fn client_disconnect_cancels_stream_and_frees_capacity() {
    let e = env();
    e.local
        .set_behavior(MockBehavior::StreamThenHang(vec!["satu ".into()]));
    let mut b = chat("Halo hang");
    b["stream"] = json!(true);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(b.to_string()))
        .unwrap();
    let resp = e.app.clone().oneshot(req).await.unwrap();
    assert_eq!(e.hub.resources().local_inflight, 1);
    let mut body = resp.into_body();
    let frame = body.frame().await.unwrap().unwrap();
    assert!(frame.into_data().is_ok());
    drop(body); // client disconnects
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(e.hub.resources().local_inflight, 0, "slot released");
    assert_eq!(e.hub.stats().cancelled_streams, 1);
}

#[tokio::test]
async fn status_and_readiness_report_real_state() {
    let e = env();
    post(&e.app, chat("Halo"), &[]).await;
    let resp = e
        .app
        .clone()
        .oneshot(Request::get("/v1/rift/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["inference"]["enabled"], true);
    assert_eq!(v["inference"]["stats"]["executed_local"], 1);
    assert_eq!(v["inference"]["models"].as_array().unwrap().len(), 2);
    assert!(
        v["inference"]["resources"]["gpu_percent"].is_null(),
        "unmeasured values are null, not faked"
    );
    assert!(
        !v.to_string().contains("jawaban"),
        "no prompt/response content in status"
    );

    let resp = e
        .app
        .clone()
        .oneshot(Request::get("/health/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let r: ReadinessResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(r.checks.iter().any(|c| c.name == "llama" && c.healthy));
    assert!(r.checks.iter().any(|c| c.name == "litellm" && c.healthy));
}

#[tokio::test]
async fn inference_disabled_keeps_501_on_miss() {
    let state = AppState::new(AppConfig::default());
    let app = build_router(state);
    let (s, _, body) = post(&app, chat("Halo"), &[]).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        serde_json::from_slice::<ErrorResponse>(&body)
            .unwrap()
            .error
            .code,
        "not_implemented"
    );
}
