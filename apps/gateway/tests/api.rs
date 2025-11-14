use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use rift_common::AppConfig;
use rift_common::api::{
    DependencyStatus, ErrorResponse, LivenessResponse, ReadinessResponse, ReadinessStatus,
};
use rift_gateway::{AppState, build_router};
use tower::ServiceExt;

fn app() -> Router {
    build_router(AppState::new(AppConfig::default()))
}

async fn send(app: Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app.oneshot(req).await.unwrap();
    let (parts, body) = resp.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes().to_vec();
    (parts.status, parts.headers, bytes)
}

fn json_post(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

#[tokio::test]
async fn liveness_reports_ok() {
    let req = Request::get("/health/live").body(Body::empty()).unwrap();
    let (status, _, body) = send(app(), req).await;
    assert_eq!(status, StatusCode::OK);
    let parsed: LivenessResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.status, "ok");
    assert_eq!(parsed.service, "rift-gateway");
}

#[tokio::test]
async fn readiness_with_cache_disabled_reports_disabled_not_healthy() {
    let req = Request::get("/health/ready").body(Body::empty()).unwrap();
    let (status, _, body) = send(app(), req).await;
    assert_eq!(status, StatusCode::OK);
    let parsed: ReadinessResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.status, ReadinessStatus::Ready);
    let find = |n: &str| parsed.checks.iter().find(|c| c.name == n).unwrap();
    assert_eq!(find("gateway").status, DependencyStatus::Healthy);
    for name in ["redis", "qdrant", "embedding", "cache"] {
        assert_eq!(find(name).status, DependencyStatus::Disabled, "{name}");
        assert!(!find(name).healthy, "{name} must not look healthy");
    }
}

#[tokio::test]
async fn response_carries_generated_request_id() {
    let req = Request::get("/health/live").body(Body::empty()).unwrap();
    let (_, headers, _) = send(app(), req).await;
    let id = headers.get("x-request-id").expect("request id header");
    assert!(!id.is_empty());
}

#[tokio::test]
async fn client_request_id_is_propagated() {
    let req = Request::get("/health/live")
        .header("x-request-id", "client-abc-123")
        .body(Body::empty())
        .unwrap();
    let (_, headers, _) = send(app(), req).await;
    assert_eq!(headers.get("x-request-id").unwrap(), "client-abc-123");
}

#[tokio::test]
async fn unknown_route_returns_standard_error() {
    let req = Request::get("/nope").body(Body::empty()).unwrap();
    let (status, _, body) = send(app(), req).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let parsed: ErrorResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.error.code, "not_found");
}

#[tokio::test]
async fn wrong_method_returns_standard_error() {
    let req = Request::get("/v1/chat/completions")
        .body(Body::empty())
        .unwrap();
    let (status, _, body) = send(app(), req).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    let parsed: ErrorResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.error.code, "method_not_allowed");
}

#[tokio::test]
async fn malformed_json_is_rejected_with_invalid_request() {
    let (status, _, body) = send(app(), json_post("/v1/chat/completions", "{not json")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: ErrorResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.error.code, "invalid_request");
}

#[tokio::test]
async fn semantically_invalid_request_is_rejected() {
    let (status, _, body) = send(
        app(),
        json_post("/v1/chat/completions", r#"{"messages":[]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: ErrorResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.error.code, "invalid_request");
}

#[tokio::test]
async fn valid_request_returns_not_implemented() {
    let body = r#"{"messages":[{"role":"user","content":"halo"}]}"#;
    let (status, _, resp) = send(app(), json_post("/v1/chat/completions", body)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    let parsed: ErrorResponse = serde_json::from_slice(&resp).unwrap();
    assert_eq!(parsed.error.code, "not_implemented");
}

#[tokio::test]
async fn oversized_body_is_rejected() {
    let mut cfg = AppConfig::default();
    cfg.server.body_limit_bytes = 64;
    let app = build_router(AppState::new(cfg));
    let big = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "x".repeat(512)
    );
    let (status, _, _) = send(app, json_post("/v1/chat/completions", &big)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
}
