//! `POST /v1/chat/completions`.
//!
//! Lifecycle: validate → trusted tenant → exact/semantic cache → (miss)
//! analyze + route → execute with fallback → normalize → cache write →
//! respond with routing metadata headers. With inference disabled a miss
//! still answers `501 not_implemented` (Batch 1 behaviour).

use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use rift_cache_engine::{CacheContext, CacheSource, LookupOutcome, TaskCategory};
use rift_common::api::ChatCompletionRequest;
use rift_routing_engine::{Location, Privacy, Quality, RequestHints, RoutingError, analyze};

use crate::app::AppState;
use crate::error::ApiError;
use crate::inference::sse;
use crate::inference::{Executed, InferenceHub};

const CACHE_HEADER: HeaderName = HeaderName::from_static("x-rift-cache");
const ROUTE_HEADER: HeaderName = HeaderName::from_static("x-rift-route");

fn set(headers: &mut axum::http::HeaderMap, name: &'static str, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), v);
    }
}

/// Client hints can only tighten policy (local-only, higher quality, shorter deadline).
fn hints_from_headers(h: &HeaderMap) -> RequestHints {
    let get = |n: &str| {
        h.get(n)
            .and_then(|v| v.to_str().ok())
            .map(|v| v.trim().to_ascii_lowercase())
    };
    RequestHints {
        privacy: if get("x-rift-privacy").as_deref() == Some("local-only") {
            Privacy::LocalOnly
        } else {
            Privacy::Default
        },
        quality: if get("x-rift-quality").as_deref() == Some("high") {
            Quality::High
        } else {
            Quality::Standard
        },
        deadline_ms: get("x-rift-deadline-ms")
            .and_then(|v| v.parse::<u64>().ok())
            .map(|v| v.clamp(100, 600_000)),
    }
}

fn route_headers(
    headers: &mut axum::http::HeaderMap,
    meta: &Executed,
    hub_reason: &str,
    complexity: &str,
) {
    headers.insert(
        ROUTE_HEADER,
        HeaderValue::from_static(match meta.location {
            Location::Local => "local",
            Location::Cloud => "cloud",
        }),
    );
    headers.insert(CACHE_HEADER, HeaderValue::from_static("miss"));
    set(headers, "x-rift-model", &meta.model_id);
    set(headers, "x-rift-provider", &meta.provider);
    set(headers, "x-rift-reason", hub_reason);
    set(headers, "x-rift-complexity", complexity);
    set(headers, "x-rift-attempts", &meta.attempts.len().to_string());
    set(
        headers,
        "x-rift-fallback",
        if meta.fallback_used { "true" } else { "false" },
    );
    if let Some(c) = meta.estimate.estimated_usd {
        set(headers, "x-rift-est-cost-usd", &format!("{c:.8}"));
    }
}

pub async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload.map_err(|e| match e.status() {
        StatusCode::PAYLOAD_TOO_LARGE => {
            ApiError::PayloadTooLarge("request body too large".to_owned())
        }
        _ => ApiError::InvalidRequest(e.body_text()),
    })?;
    request.validate().map_err(ApiError::InvalidRequest)?;

    // Streaming requests bypass the cache entirely (Batch 1 decision D18:
    // lookups are skipped and the admission policy rejects `stream`).
    let ctx = state.cache.as_ref().map(|cache| {
        CacheContext::from_request(
            state.tenant.clone(),
            &request,
            &cache.config().model_version,
            TaskCategory::General,
        )
    });

    if let (Some(cache), Some(ctx)) = (&state.cache, &ctx) {
        // Single-flight: concurrent identical requests share one lookup.
        let (outcome, _role) = cache.lookup_coalesced(ctx).await;
        if let LookupOutcome::Hit(hit) = outcome {
            let (source, score) = match hit.source {
                CacheSource::Exact => ("hit-exact", None),
                CacheSource::Semantic { score } => ("hit-semantic", Some(score)),
            };
            let mut response = Json(hit.response).into_response();
            let h = response.headers_mut();
            h.insert(CACHE_HEADER, HeaderValue::from_static(source));
            h.insert(ROUTE_HEADER, HeaderValue::from_static("cache"));
            if let Some(score) = score {
                set(h, "x-rift-cache-score", &format!("{score:.4}"));
            }
            return Ok(response);
        }
    }

    let Some(hub) = state.hub.clone() else {
        return Err(ApiError::NotImplemented(
            "chat completions execution is not enabled (set RIFT_INFERENCE_ENABLED=true)"
                .to_owned(),
        ));
    };
    infer(&state, &hub, headers, request, ctx).await
}

async fn infer(
    state: &AppState,
    hub: &InferenceHub,
    headers: HeaderMap,
    request: ChatCompletionRequest,
    ctx: Option<CacheContext>,
) -> Result<Response, ApiError> {
    let hints = hints_from_headers(&headers);
    let profile = analyze(&request.messages, request.max_tokens, request.stream, hints);
    let availability = hub.availability().await;
    let resources = hub.resources();
    let decision = hub
        .router()
        .decide(&profile, request.model.as_deref(), hub.policy(), &resources, &availability)
        .map_err(|e| {
            hub.note_no_route();
            match e {
                RoutingError::UnknownModel(m) => ApiError::ModelNotFound(format!("model `{m}` is not registered")),
                RoutingError::NoEligibleModel { rejected, privacy_blocked } => {
                    let why = rejected
                        .iter()
                        .map(|r| format!("{}:{:?}", r.model, r.code))
                        .collect::<Vec<_>>()
                        .join(", ");
                    tracing::warn!(rejected = %why, privacy_blocked, "no eligible model");
                    ApiError::NoRoute {
                        message: if privacy_blocked {
                            "privacy or tenant policy forbids every available model for this request".to_owned()
                        } else {
                            "no model is currently eligible for this request".to_owned()
                        },
                        privacy: privacy_blocked,
                    }
                }
            }
        })?;
    let complexity = format!("{:?}", profile.complexity).to_ascii_lowercase();
    let reason = serde_json::to_value(decision.reason)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default();
    tracing::info!(
        route = ?decision.primary.location, model = %decision.primary.model_id, %reason,
        complexity = %complexity, task = ?profile.task, signals = ?profile.signals,
        sensitive = profile.sensitive, fallbacks = decision.fallbacks.len(),
        "routing decision"
    );
    let deadline = hints.deadline_ms.map(Duration::from_millis);

    if request.stream {
        let started = hub
            .start_stream(&decision, &request, deadline)
            .await
            .map_err(|f| fail(&f))?;
        let mut response =
            sse::from_hub_stream(started.stream, started.meta.model_id.clone()).into_response();
        let h = response.headers_mut();
        route_headers(h, &started.meta, &reason, &complexity);
        set(h, "x-rift-ttft-ms", &started.ttft_ms.to_string());
        return Ok(response);
    }

    let done = hub
        .complete(&decision, &request, deadline)
        .await
        .map_err(|f| fail(&f))?;
    let mut output = done.output;
    output.response.model = done.meta.model_id.clone();

    // Only complete, natural endings are cached.
    let cacheable = output.response.choices.first().is_some_and(|c| {
        c.finish_reason.as_deref() == Some("stop") && !c.message.content.trim().is_empty()
    });
    if let (Some(cache), Some(ctx), true) = (&state.cache, ctx, cacheable) {
        let cache = cache.clone();
        let resp = output.response.clone();
        tokio::spawn(async move {
            if let Err(e) = cache.store(&ctx, 200, &resp).await {
                tracing::warn!(error = %e, "cache write failed");
            }
        });
    }

    let mut response = Json(output.response).into_response();
    let h = response.headers_mut();
    route_headers(h, &done.meta, &reason, &complexity);
    set(h, "x-rift-latency-ms", &done.latency_ms.to_string());
    if let Some(c) = done.cost.estimated_usd {
        set(h, "x-rift-cost-usd", &format!("{c:.8}"));
        set(h, "x-rift-cost-kind", "estimated");
    }
    if let Some(c) = done.cost.provider_reported_usd {
        set(h, "x-rift-provider-cost-usd", &format!("{c:.8}"));
    }
    tracing::info!(
        model = %done.cost.model, input = done.cost.input_tokens, output = done.cost.output_tokens,
        est_usd = ?done.cost.estimated_usd, reported_usd = ?done.cost.provider_reported_usd,
        latency_ms = done.latency_ms, "inference completed"
    );
    Ok(response)
}

fn fail(f: &crate::inference::ExecFailure) -> ApiError {
    tracing::warn!(attempts = ?f.attempts, error = %f.error, "inference failed");
    ApiError::Inference(f.error.clone())
}
