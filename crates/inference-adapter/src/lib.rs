//! Unified inference adapter. Local (llama.cpp) and cloud (LiteLLM) runtimes
//! both speak the OpenAI chat API, so one HTTP backend serves both; routing
//! and policy decisions live elsewhere (`rift-routing-engine`, gateway).

mod mock;
mod openai;

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use rift_common::api::{ChatCompletionResponse, ChatMessage, DependencyStatus, Usage};

pub use mock::{MockBackend, MockBehavior};
pub use openai::{BackendKind, OpenAiBackend, OpenAiConfig};

/// Application-level request, independent of any provider.
#[derive(Debug, Clone, PartialEq)]
pub struct InferenceRequest {
    /// Model name as the upstream runtime knows it (registry `upstream_model`).
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
}

/// Non-streaming result plus provider-reported metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct InferenceOutput {
    pub response: ChatCompletionResponse,
    /// Cost reported by the provider (e.g. LiteLLM `x-litellm-response-cost`), USD.
    pub reported_cost_usd: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Delta(String),
    /// Terminal event. `usage` is present only if the provider reported it.
    Done {
        finish_reason: Option<String>,
        usage: Option<Usage>,
    },
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, InferenceError>> + Send>>;

/// Standardized inference errors with stable codes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InferenceError {
    #[error("inference timed out")]
    Timeout,
    #[error("inference backend unavailable: {0}")]
    Unavailable(String),
    #[error("backend rejected credentials")]
    Auth,
    #[error("backend rate limited the request")]
    RateLimited,
    #[error("backend rejected the request: {0}")]
    BadRequest(String),
    #[error("backend error (status {0})")]
    Upstream(u16),
    #[error("invalid backend response: {0}")]
    InvalidResponse(String),
    #[error("inference cancelled")]
    Cancelled,
}

impl InferenceError {
    /// Stable machine-readable code (snake_case).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Timeout => "inference_timeout",
            Self::Unavailable(_) => "inference_unavailable",
            Self::Auth => "inference_auth_failed",
            Self::RateLimited => "inference_rate_limited",
            Self::BadRequest(_) => "inference_bad_request",
            Self::Upstream(_) => "inference_upstream_error",
            Self::InvalidResponse(_) => "inference_invalid_response",
            Self::Cancelled => "inference_cancelled",
        }
    }

    /// Whether another attempt (same or other backend) can plausibly succeed.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Timeout | Self::Unavailable(_) | Self::RateLimited | Self::Upstream(_)
        )
    }

    /// Whether the failure says something about backend health (feeds circuit breakers).
    /// Bad requests and cancellations are not the backend's fault.
    pub fn counts_against_backend(&self) -> bool {
        !matches!(self, Self::BadRequest(_) | Self::Cancelled)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendHealth {
    pub status: DependencyStatus,
    pub detail: String,
}

#[async_trait]
pub trait InferenceBackend: Send + Sync + std::fmt::Debug {
    fn id(&self) -> &str;
    async fn health(&self) -> BackendHealth;
    /// Model names the runtime reports as loaded/available.
    async fn models(&self) -> Result<Vec<String>, InferenceError>;
    async fn chat(&self, req: &InferenceRequest) -> Result<InferenceOutput, InferenceError>;
    /// Starts a streaming completion. Dropping the returned stream cancels the
    /// upstream request (the connection is closed).
    async fn chat_stream(&self, req: &InferenceRequest) -> Result<EventStream, InferenceError>;
}

/// Crude token estimate (≈4 chars/token). Always an *estimate*; used only when
/// the provider reports no usage.
pub fn estimate_tokens(text: &str) -> u32 {
    (text.chars().count() as u32).div_ceil(4)
}
