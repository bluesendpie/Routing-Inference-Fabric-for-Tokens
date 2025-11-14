//! Standardized API errors. Every failure leaves the gateway as an
//! `ErrorResponse` JSON envelope with a stable machine-readable code.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rift_common::api::{ErrorBody, ErrorResponse};
use rift_inference_adapter::InferenceError;

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    InvalidRequest(String),
    #[error("{0}")]
    PayloadTooLarge(String),
    #[error("{0}")]
    NotImplemented(String),
    #[error("{0}")]
    ModelNotFound(String),
    /// No model passed routing constraints; `privacy` = cloud was excluded by policy.
    #[error("{message}")]
    NoRoute { message: String, privacy: bool },
    #[error("{0}")]
    Inference(InferenceError),
    #[error("{0}")]
    Internal(String),
}

impl ApiError {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::InvalidRequest(_) => StatusCode::BAD_REQUEST,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
            Self::ModelNotFound(_) => StatusCode::NOT_FOUND,
            Self::NoRoute { privacy: true, .. } => StatusCode::FORBIDDEN,
            Self::NoRoute { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Inference(e) => match e {
                InferenceError::Timeout => StatusCode::GATEWAY_TIMEOUT,
                InferenceError::RateLimited => StatusCode::TOO_MANY_REQUESTS,
                InferenceError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
                InferenceError::BadRequest(_) => StatusCode::BAD_REQUEST,
                InferenceError::Cancelled => {
                    StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST)
                }
                _ => StatusCode::BAD_GATEWAY,
            },
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) => "invalid_request",
            Self::PayloadTooLarge(_) => "payload_too_large",
            Self::NotImplemented(_) => "not_implemented",
            Self::ModelNotFound(_) => "model_not_found",
            Self::NoRoute { privacy: true, .. } => "privacy_policy_blocked",
            Self::NoRoute { .. } => "no_eligible_model",
            Self::Inference(e) => e.code(),
            Self::Internal(_) => "internal_error",
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        // Internal details are logged, never returned to the client.
        let message = match &self {
            Self::Internal(detail) => {
                tracing::error!(error = %detail, "internal error");
                "internal server error".to_owned()
            }
            Self::Inference(e) => match e {
                InferenceError::Timeout => "the inference backend timed out".to_owned(),
                InferenceError::RateLimited => {
                    "the inference backend is rate limiting requests".to_owned()
                }
                InferenceError::Unavailable(_) => {
                    "no inference backend is currently available".to_owned()
                }
                InferenceError::BadRequest(_) => {
                    "the inference backend rejected the request".to_owned()
                }
                _ => "the inference backend failed to produce a valid response".to_owned(),
            },
            other => other.to_string(),
        };
        let body = ErrorResponse {
            error: ErrorBody {
                code: self.code().to_owned(),
                message,
            },
        };
        (self.status(), Json(body)).into_response()
    }
}

/// Build an error envelope response for failures raised by middleware/extractors.
pub fn error_response(status: StatusCode, code: &str, message: &str) -> Response {
    let body = ErrorResponse {
        error: ErrorBody {
            code: code.to_owned(),
            message: message.to_owned(),
        },
    };
    (status, Json(body)).into_response()
}
