//! Configurable model registry. Prices are metadata supplied by the operator;
//! an absent price means "unavailable", never zero.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::analysis::{Complexity, TaskCategory};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Location {
    Local,
    Cloud,
}

/// USD per one million tokens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Price {
    pub input_per_mtok_usd: f64,
    pub output_per_mtok_usd: f64,
    /// Free-text provenance (e.g. "openrouter listing 2026-12-01" or
    /// "local amortization assumption"). Shown in cost records.
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceNeeds {
    #[serde(default)]
    pub vram_mb: Option<u64>,
    #[serde(default)]
    pub ram_mb: Option<u64>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Public alias clients may request (`model` field).
    pub id: String,
    pub provider: String,
    pub location: Location,
    /// Id of the configured inference backend serving this model.
    pub backend: String,
    /// Model name sent upstream (llama.cpp alias or LiteLLM `model_name`).
    pub upstream_model: String,
    /// Highest complexity the model is trusted with.
    pub max_complexity: Complexity,
    /// Tasks it is suited for; empty = all.
    #[serde(default)]
    pub tasks: Vec<TaskCategory>,
    pub context_tokens: u32,
    pub max_output_tokens: u32,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default = "yes")]
    pub supports_streaming: bool,
    #[serde(default)]
    pub price: Option<Price>,
    #[serde(default)]
    pub resources: ResourceNeeds,
    /// Rough typical total latency for a short request; used for deadlines
    /// and tie-breaking only. Operator-supplied, not measured.
    #[serde(default)]
    pub expected_latency_ms: Option<u64>,
}

impl ModelSpec {
    pub fn supports_task(&self, task: TaskCategory) -> bool {
        self.tasks.is_empty() || self.tasks.contains(&task)
    }
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum RegistryError {
    #[error("invalid registry JSON: {0}")]
    Parse(String),
    #[error("model `{id}`: {reason}")]
    Invalid { id: String, reason: String },
    #[error("duplicate model id `{0}`")]
    Duplicate(String),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelRegistry {
    models: Vec<ModelSpec>,
}

#[derive(Deserialize)]
struct RegistryFile {
    models: Vec<ModelSpec>,
}

impl ModelRegistry {
    pub fn new(models: Vec<ModelSpec>) -> Result<Self, RegistryError> {
        let mut seen = HashSet::new();
        for m in &models {
            let bad = |reason: &str| RegistryError::Invalid {
                id: m.id.clone(),
                reason: reason.to_owned(),
            };
            if m.id.trim().is_empty()
                || m.backend.trim().is_empty()
                || m.upstream_model.trim().is_empty()
            {
                return Err(bad("id, backend and upstream_model must be non-empty"));
            }
            if m.id.eq_ignore_ascii_case("auto") {
                return Err(bad("`auto` is reserved for router selection"));
            }
            if m.context_tokens == 0 || m.max_output_tokens == 0 {
                return Err(bad("context_tokens and max_output_tokens must be > 0"));
            }
            if m.max_output_tokens > m.context_tokens {
                return Err(bad("max_output_tokens must not exceed context_tokens"));
            }
            if let Some(p) = &m.price {
                let ok = |v: f64| v.is_finite() && v >= 0.0;
                if !ok(p.input_per_mtok_usd) || !ok(p.output_per_mtok_usd) {
                    return Err(bad("prices must be finite and >= 0"));
                }
            }
            if !seen.insert(m.id.clone()) {
                return Err(RegistryError::Duplicate(m.id.clone()));
            }
        }
        Ok(Self { models })
    }

    /// Parse `{"models":[...]}`.
    pub fn from_json(text: &str) -> Result<Self, RegistryError> {
        let file: RegistryFile =
            serde_json::from_str(text).map_err(|e| RegistryError::Parse(e.to_string()))?;
        Self::new(file.models)
    }

    pub fn models(&self) -> &[ModelSpec] {
        &self.models
    }

    pub fn get(&self, id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.id == id)
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: &str = r#"{"models":[
      {"id":"local-small","provider":"llama.cpp","location":"local","backend":"llama","upstream_model":"local","max_complexity":"medium","context_tokens":4096,"max_output_tokens":1024},
      {"id":"cloud-x","provider":"openrouter","location":"cloud","backend":"litellm","upstream_model":"cloud-x","max_complexity":"high","context_tokens":32000,"max_output_tokens":4096,"price":{"input_per_mtok_usd":0.5,"output_per_mtok_usd":1.5}}
    ]}"#;

    #[test]
    fn parses_and_defaults() {
        let r = ModelRegistry::from_json(OK).unwrap();
        assert_eq!(r.models().len(), 2);
        let local = r.get("local-small").unwrap();
        assert!(local.enabled && local.supports_streaming);
        assert!(local.price.is_none(), "unknown price stays unknown");
        assert!(r.get("cloud-x").unwrap().price.is_some());
    }

    #[test]
    fn rejects_bad_entries() {
        let dup = OK.replace("cloud-x\",\"provider", "local-small\",\"provider");
        assert!(matches!(
            ModelRegistry::from_json(&dup),
            Err(RegistryError::Duplicate(_))
        ));
        let neg = OK.replace("0.5", "-0.5");
        assert!(matches!(
            ModelRegistry::from_json(&neg),
            Err(RegistryError::Invalid { .. })
        ));
        let unknown = OK
            .replace("\"enabled\"", "\"x\"")
            .replace("\"backend\":\"llama\"", "\"backend\":\"llama\",\"bogus\":1");
        assert!(matches!(
            ModelRegistry::from_json(&unknown),
            Err(RegistryError::Parse(_))
        ));
        assert!(ModelRegistry::from_json("{").is_err());
    }
}
