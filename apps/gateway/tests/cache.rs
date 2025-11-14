//! Gateway + cache integration over in-memory backends: hits, misses,
//! tenant context, readiness and failure behaviour.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use rift_cache_engine::memory::{MemoryIndex, MemoryKv};
use rift_cache_engine::testing::HashEmbedder;
use rift_cache_engine::{
    CacheContext, CacheEngine, CacheEngineConfig, StoreOutcome, TaskCategory, TenantContext,
    TenantId,
};
use rift_common::AppConfig;
use rift_common::api::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, DependencyStatus,
    ErrorResponse, ReadinessResponse, ReadinessStatus, Role, Usage,
};
use rift_embedding_engine::EmbeddingService;
use rift_gateway::{AppState, build_router};
use tower::ServiceExt;

struct Env {
    app: Router,
    state: AppState,
    cache: Arc<CacheEngine>,
    kv: Arc<MemoryKv>,
    index: Arc<MemoryIndex>,
}

fn env() -> Env {
    let kv = Arc::new(MemoryKv::new());
    let index = Arc::new(MemoryIndex::new(64));
    let embeddings = EmbeddingService::ready(Arc::new(HashEmbedder::new(64)), Default::default());
    let cfg = CacheEngineConfig {
        semantic_threshold: 0.75,
        health_timeout: Duration::from_millis(300),
        ..CacheEngineConfig::default()
    };
    let cache = Arc::new(CacheEngine::new(
        kv.clone(),
        Some(index.clone()),
        embeddings,
        cfg,
    ));
    let mut app_cfg = AppConfig::default();
    app_cfg.cache.dev_tenant_id = "tenant-dev".into();
    let state = AppState::with_cache(app_cfg, cache.clone());
    Env {
        app: build_router(state.clone()),
        state,
        cache,
        kv,
        index,
    }
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let (parts, body) = resp.into_parts();
    (
        parts.status,
        parts.headers,
        body.collect().await.unwrap().to_bytes().to_vec(),
    )
}

fn chat(body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        // A spoofed tenant header must have no effect.
        .header("x-tenant-id", "attacker")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn request(user: &str) -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({"messages":[{"role":"user","content":user}]}))
        .unwrap()
}

fn response(text: &str) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: "cmpl-9".into(),
        object: "chat.completion".into(),
        created: 1,
        model: "m".into(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content: text.into(),
            },
            finish_reason: Some("stop".into()),
        }],
        usage: Usage {
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        },
    }
}

async fn seed(env: &Env, tenant: &str, user: &str, answer: &str) {
    let ctx = CacheContext::from_request(
        TenantContext::development(TenantId::parse(tenant).unwrap()),
        &request(user),
        &env.cache.config().model_version,
        TaskCategory::General,
    );
    let out = env.cache.store(&ctx, 200, &response(answer)).await.unwrap();
    assert!(matches!(out, StoreOutcome::Stored { .. }));
}

#[tokio::test]
async fn exact_hit_returns_cached_completion() {
    let e = env();
    seed(
        &e,
        "tenant-dev",
        "Apa itu ownership di Rust?",
        "Ownership adalah ...",
    )
    .await;
    let (status, headers, body) = send(
        &e.app,
        chat(r#"{"messages":[{"role":"user","content":"Apa itu ownership di Rust?"}]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("x-rift-cache").unwrap(), "hit-exact");
    let parsed: ChatCompletionResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.choices[0].message.content, "Ownership adalah ...");
}

#[tokio::test]
async fn semantic_hit_reports_score() {
    let e = env();
    seed(
        &e,
        "tenant-dev",
        "Apa itu ownership di Rust?",
        "Ownership adalah ...",
    )
    .await;
    let (status, headers, _) = send(
        &e.app,
        chat(r#"{"messages":[{"role":"user","content":"Jelaskan apa itu ownership di Rust"}]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("x-rift-cache").unwrap(), "hit-semantic");
    let score: f32 = headers
        .get("x-rift-cache-score")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(score >= 0.75);
}

#[tokio::test]
async fn miss_keeps_501_and_is_never_cached() {
    let e = env();
    let body = r#"{"messages":[{"role":"user","content":"Pertanyaan baru yang belum ada"}]}"#;
    for _ in 0..2 {
        let (status, headers, resp) = send(&e.app, chat(body)).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert!(headers.get("x-rift-cache").is_none());
        let err: ErrorResponse = serde_json::from_slice(&resp).unwrap();
        assert_eq!(err.error.code, "not_implemented");
    }
    assert!(
        e.kv.keys().iter().all(|k| !k.contains(":exact:")),
        "error envelope must not be cached"
    );
    assert!(e.index.is_empty());
}

#[tokio::test]
async fn client_tenant_header_is_not_trusted() {
    let e = env();
    // Entry belongs to the header's claimed tenant; the gateway must still use its own tenant.
    seed(
        &e,
        "attacker",
        "Apa itu ownership di Rust?",
        "data milik attacker",
    )
    .await;
    let (status, headers, _) = send(
        &e.app,
        chat(r#"{"messages":[{"role":"user","content":"Apa itu ownership di Rust?"}]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(headers.get("x-rift-cache").is_none());
    assert_eq!(e.state.tenant.tenant_id().as_str(), "tenant-dev");
}

#[tokio::test]
async fn streaming_and_volatile_requests_bypass_cache() {
    let e = env();
    seed(&e, "tenant-dev", "Apa itu ownership di Rust?", "x").await;
    let (status, headers, _) = send(
        &e.app,
        chat(r#"{"stream":true,"messages":[{"role":"user","content":"Apa itu ownership di Rust?"}]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(headers.get("x-rift-cache").is_none());
}

#[tokio::test]
async fn invalid_requests_never_touch_the_cache() {
    let e = env();
    let (status, _, _) = send(&e.app, chat(r#"{"messages":[]}"#)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(e.cache.stats().lookups, 0);
}

#[tokio::test]
async fn redis_outage_fails_open_and_marks_not_ready() {
    let e = env();
    let ready = |app: Router| async move {
        let (status, _, body) = send(
            &app,
            Request::get("/health/ready").body(Body::empty()).unwrap(),
        )
        .await;
        (
            status,
            serde_json::from_slice::<ReadinessResponse>(&body).unwrap(),
        )
    };
    e.cache.initialize().await.unwrap();
    let (status, r) = ready(e.app.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(r.status, ReadinessStatus::Ready);

    e.kv.set_available(false);
    let (status, r) = ready(e.app.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.status, ReadinessStatus::NotReady);
    assert_eq!(
        r.checks.iter().find(|c| c.name == "redis").unwrap().status,
        DependencyStatus::Unavailable
    );

    // Requests still get the normal miss behaviour (no 500).
    let (status, _, _) = send(
        &e.app,
        chat(r#"{"messages":[{"role":"user","content":"halo dunia"}]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);

    // Liveness is independent of dependencies.
    let (status, _, _) = send(
        &e.app,
        Request::get("/health/live").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn qdrant_outage_is_degraded_when_semantic_is_optional() {
    let kv = Arc::new(MemoryKv::new());
    let index = Arc::new(MemoryIndex::new(64));
    let embeddings = EmbeddingService::ready(Arc::new(HashEmbedder::new(64)), Default::default());
    let cfg = CacheEngineConfig {
        semantic_required: false,
        ..CacheEngineConfig::default()
    };
    let cache = Arc::new(CacheEngine::new(kv, Some(index.clone()), embeddings, cfg));
    let app = build_router(AppState::with_cache(AppConfig::default(), cache));
    index.set_available(false);
    let (status, _, body) = send(
        &app,
        Request::get("/health/ready").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let r: ReadinessResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(r.status, ReadinessStatus::Degraded);

    // Same outage with semantic cache required => not ready.
    let e = env();
    e.index.set_available(false);
    let (status, _, _) = send(
        &e.app,
        Request::get("/health/ready").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_identical_requests_coalesce() {
    let e = env();
    e.kv.set_delay(Duration::from_millis(80));
    let body =
        r#"{"messages":[{"role":"user","content":"Pertanyaan yang sama dari banyak klien"}]}"#;
    let tasks: Vec<_> = (0..10)
        .map(|_| {
            let app = e.app.clone();
            tokio::spawn(async move { send(&app, chat(body)).await.0 })
        })
        .collect();
    for t in tasks {
        assert_eq!(t.await.unwrap(), StatusCode::NOT_IMPLEMENTED);
    }
    assert!(
        e.cache.stats().coalesced >= 1,
        "stats: {:?}",
        e.cache.stats()
    );
    assert_eq!(e.cache.inflight(), 0);
}
