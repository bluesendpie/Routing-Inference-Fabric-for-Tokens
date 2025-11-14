//! Public HTTP API contracts (wire types) for RIFT.
//!
//! The inference contract follows the OpenAI Chat Completions shape so that
//! existing clients can point at RIFT without changes. Batch 0 only defines and
//! validates the contract; execution is implemented in later batches.

use serde::{Deserialize, Serialize};

/// Response body of `GET /health/live`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LivenessResponse {
    pub status: String,
    pub service: String,
    pub version: String,
}

/// Response body of `GET /health/ready`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadinessResponse {
    pub status: ReadinessStatus,
    /// Per-dependency checks (gateway, redis, qdrant, embedding, cache).
    pub checks: Vec<DependencyCheck>,
}

/// Aggregate readiness. `Degraded` still accepts traffic (HTTP 200): an
/// optional dependency is impaired. `NotReady` (HTTP 503) means a required
/// dependency is unavailable.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessStatus {
    Ready,
    Degraded,
    NotReady,
}

/// State of a single dependency. `Disabled` is never reported as healthy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum DependencyStatus {
    Healthy,
    Degraded,
    Unavailable,
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DependencyCheck {
    pub name: String,
    pub status: DependencyStatus,
    /// Whether an `unavailable` status makes the gateway not ready.
    pub required: bool,
    /// `true` only when `status == healthy` (kept for Batch 0 clients).
    pub healthy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl DependencyCheck {
    pub fn new(name: impl Into<String>, status: DependencyStatus, required: bool) -> Self {
        Self {
            name: name.into(),
            status,
            required,
            healthy: status == DependencyStatus::Healthy,
            latency_ms: None,
            detail: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn with_latency_ms(mut self, ms: u64) -> Self {
        self.latency_ms = Some(ms);
        self
    }
}

impl ReadinessStatus {
    /// Aggregate per-dependency checks into one readiness status.
    pub fn aggregate(checks: &[DependencyCheck]) -> Self {
        let mut degraded = false;
        for c in checks {
            match c.status {
                DependencyStatus::Healthy | DependencyStatus::Disabled => {}
                DependencyStatus::Unavailable if c.required => return Self::NotReady,
                DependencyStatus::Unavailable | DependencyStatus::Degraded => degraded = true,
            }
        }
        if degraded {
            Self::Degraded
        } else {
            Self::Ready
        }
    }
}

/// Standard error envelope returned by every failing endpoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorBody {
    /// Stable, machine-readable error code (snake_case).
    pub code: String,
    /// Human-readable message. Never contains secrets or internal details.
    pub message: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

/// Request body of `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    /// Requested model alias. `None` lets the router decide (Batch 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
}

pub const MAX_MESSAGES: usize = 256;
pub const MAX_TOKENS_LIMIT: u32 = 32_768;

impl ChatCompletionRequest {
    /// Semantic validation beyond what deserialization enforces.
    pub fn validate(&self) -> Result<(), String> {
        if self.messages.is_empty() {
            return Err("`messages` must contain at least one message".into());
        }
        if self.messages.len() > MAX_MESSAGES {
            return Err(format!("`messages` must not exceed {MAX_MESSAGES} entries"));
        }
        if self.messages.iter().all(|m| m.content.trim().is_empty()) {
            return Err("`messages` must contain non-empty content".into());
        }
        if let Some(model) = &self.model {
            if model.trim().is_empty() {
                return Err("`model` must not be blank when provided".into());
            }
        }
        if let Some(max) = self.max_tokens {
            if max == 0 || max > MAX_TOKENS_LIMIT {
                return Err(format!(
                    "`max_tokens` must be between 1 and {MAX_TOKENS_LIMIT}"
                ));
            }
        }
        if let Some(t) = self.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err("`temperature` must be between 0.0 and 2.0".into());
            }
        }
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err("`top_p` must be in (0.0, 1.0]".into());
            }
        }
        Ok(())
    }
}

/// Response body of `POST /v1/chat/completions` (non-streaming).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(json: &str) -> ChatCompletionRequest {
        serde_json::from_str(json).expect("valid json")
    }

    #[test]
    fn minimal_request_is_valid() {
        let req = request(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(req.validate().is_ok());
        assert!(!req.stream);
        assert!(req.model.is_none());
    }

    #[test]
    fn empty_messages_are_rejected() {
        assert!(request(r#"{"messages":[]}"#).validate().is_err());
    }

    #[test]
    fn whitespace_only_content_is_rejected() {
        let req = request(r#"{"messages":[{"role":"user","content":"   "}]}"#);
        assert!(req.validate().is_err());
    }

    #[test]
    fn out_of_range_parameters_are_rejected() {
        for body in [
            r#"{"messages":[{"role":"user","content":"x"}],"temperature":2.5}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_p":0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"model":" "}"#,
        ] {
            assert!(request(body).validate().is_err(), "should reject: {body}");
        }
    }

    #[test]
    fn unknown_fields_and_roles_fail_deserialization() {
        assert!(
            serde_json::from_str::<ChatCompletionRequest>(
                r#"{"messages":[{"role":"user","content":"x"}],"surprise":1}"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<ChatCompletionRequest>(
                r#"{"messages":[{"role":"robot","content":"x"}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn readiness_aggregation_distinguishes_required_and_optional() {
        use DependencyStatus::*;
        let c = |status, required| DependencyCheck::new("x", status, required);
        assert_eq!(ReadinessStatus::aggregate(&[]), ReadinessStatus::Ready);
        assert_eq!(
            ReadinessStatus::aggregate(&[c(Healthy, true), c(Disabled, false)]),
            ReadinessStatus::Ready
        );
        assert_eq!(
            ReadinessStatus::aggregate(&[c(Healthy, true), c(Unavailable, false)]),
            ReadinessStatus::Degraded
        );
        assert_eq!(
            ReadinessStatus::aggregate(&[c(Degraded, true)]),
            ReadinessStatus::Degraded
        );
        assert_eq!(
            ReadinessStatus::aggregate(&[c(Degraded, false), c(Unavailable, true)]),
            ReadinessStatus::NotReady
        );
    }

    #[test]
    fn disabled_dependency_is_never_healthy() {
        let check = DependencyCheck::new("qdrant", DependencyStatus::Disabled, false);
        assert!(!check.healthy);
        let json = serde_json::to_value(&check).unwrap();
        assert_eq!(json["status"], "disabled");
    }

    #[test]
    fn readiness_status_serializes_snake_case() {
        let json = serde_json::to_string(&ReadinessStatus::NotReady).unwrap();
        assert_eq!(json, r#""not_ready""#);
    }
}
