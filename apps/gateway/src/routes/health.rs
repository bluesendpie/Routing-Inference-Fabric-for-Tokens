//! Liveness and readiness endpoints.

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use rift_common::api::{
    DependencyCheck, DependencyStatus, LivenessResponse, ReadinessResponse, ReadinessStatus,
};

use crate::app::AppState;

/// Process is up and able to serve HTTP. Never checks dependencies.
pub async fn live() -> Json<LivenessResponse> {
    Json(LivenessResponse {
        status: "ok".to_owned(),
        service: "rift-gateway".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
    })
}

/// Readiness reflects real dependency state. Required dependencies that are
/// unavailable yield 503 `not_ready`; optional ones yield 200 `degraded`.
/// Each check is bounded by `RIFT_HEALTH_TIMEOUT_MS`.
pub async fn ready(State(state): State<AppState>) -> (StatusCode, Json<ReadinessResponse>) {
    let mut checks = vec![DependencyCheck::new(
        "gateway",
        DependencyStatus::Healthy,
        true,
    )];
    match &state.cache {
        Some(cache) => checks.extend(cache.health().await),
        None => {
            for name in ["redis", "qdrant", "embedding", "cache"] {
                checks.push(
                    DependencyCheck::new(name, DependencyStatus::Disabled, false)
                        .with_detail("cache subsystem disabled (RIFT_CACHE_ENABLED=false)"),
                );
            }
        }
    }
    match &state.hub {
        Some(hub) => checks.extend(hub.readiness().await),
        None => {
            for name in ["llama", "litellm"] {
                checks.push(
                    DependencyCheck::new(name, DependencyStatus::Disabled, false)
                        .with_detail("inference disabled (RIFT_INFERENCE_ENABLED=false)"),
                );
            }
        }
    }
    let status = ReadinessStatus::aggregate(&checks);
    let code = if status == ReadinessStatus::NotReady {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (code, Json(ReadinessResponse { status, checks }))
}
