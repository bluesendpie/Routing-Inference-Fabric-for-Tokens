//! Router assembly and cross-cutting middleware.

use std::sync::Arc;

use axum::Router;
use axum::http::{HeaderName, StatusCode};
use axum::routing::{get, post};
use rift_cache_engine::{CacheEngine, TenantContext, TenantId};
use rift_common::AppConfig;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer};
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

use crate::error::error_response;
use crate::inference::InferenceHub;
use crate::routes;

pub const REQUEST_ID_HEADER: &str = "x-request-id";

#[derive(Debug, Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    /// `None` when the cache subsystem is disabled by configuration.
    pub cache: Option<Arc<CacheEngine>>,
    /// `None` when inference is disabled: cache misses answer 501 as in Batch 1.
    pub hub: Option<Arc<InferenceHub>>,
    /// Trusted tenant for all requests until authentication exists (Batch 3).
    /// Never derived from request headers.
    pub tenant: TenantContext,
}

impl AppState {
    /// State without a cache (cache disabled).
    pub fn new(config: AppConfig) -> Self {
        let tenant = dev_tenant(&config);
        Self {
            config: Arc::new(config),
            cache: None,
            hub: None,
            tenant,
        }
    }

    pub fn with_cache(config: AppConfig, cache: Arc<CacheEngine>) -> Self {
        let tenant = dev_tenant(&config);
        Self {
            config: Arc::new(config),
            cache: Some(cache),
            hub: None,
            tenant,
        }
    }
}

impl AppState {
    pub fn with_hub(mut self, hub: Arc<InferenceHub>) -> Self {
        self.hub = Some(hub);
        self
    }
}

fn dev_tenant(config: &AppConfig) -> TenantContext {
    let id = TenantId::parse(&config.cache.dev_tenant_id)
        .unwrap_or_else(|_| TenantId::parse("dev-local").expect("static tenant id is valid"));
    TenantContext::development(id)
}

/// Build the full gateway router with middleware applied.
///
/// Layer order (outermost first): request id -> trace -> timeout -> body limit.
pub fn build_router(state: AppState) -> Router {
    let request_id = HeaderName::from_static(REQUEST_ID_HEADER);
    let timeout = state.config.server.request_timeout;
    let body_limit = state.config.server.body_limit_bytes;

    Router::new()
        .route("/health/live", get(routes::health::live))
        .route("/health/ready", get(routes::health::ready))
        .route("/v1/chat/completions", post(routes::chat::completions))
        .route("/v1/rift/status", get(routes::status::status))
        .fallback(fallback)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(state)
        .layer(RequestBodyLimitLayer::new(body_limit))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            timeout,
        ))
        .layer(TraceLayer::new_for_http())
        .layer(PropagateRequestIdLayer::new(request_id.clone()))
        .layer(SetRequestIdLayer::new(request_id, MakeRequestUuid))
}

async fn fallback() -> axum::response::Response {
    error_response(StatusCode::NOT_FOUND, "not_found", "route not found")
}

async fn method_not_allowed() -> axum::response::Response {
    error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        "method not allowed for this route",
    )
}
