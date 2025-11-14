//! Vector index abstraction for the semantic cache.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::StoreError;

pub const PAYLOAD_SCHEMA: u32 = 1;

/// Metadata stored next to every vector. The response itself lives in the
/// exact cache (Redis) under `exact_key`, so TTL and invalidation have a
/// single source of truth.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticPayload {
    pub schema: u32,
    pub tenant_id: String,
    pub generation: u64,
    pub model: String,
    pub model_version: String,
    pub embedding_model: String,
    pub task: String,
    pub system_prompt_hash: String,
    pub params_hash: String,
    pub lang: String,
    pub exact_key: String,
    /// Original (sensitive-data screened) query; used by the lexical guard.
    #[serde(default)]
    pub query_text: String,
    pub created_at: u64,
    pub expires_at: u64,
}

/// Mandatory filter for every semantic search: only entries from the same
/// tenant and the same compatible context are candidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticFilter {
    pub tenant_id: String,
    pub generation: u64,
    pub model: String,
    pub model_version: String,
    pub embedding_model: String,
    pub task: String,
    pub system_prompt_hash: String,
    pub params_hash: String,
    pub lang: String,
    /// Only entries with `expires_at > now`.
    pub now: u64,
}

impl SemanticFilter {
    pub fn matches(&self, p: &SemanticPayload) -> bool {
        p.schema == PAYLOAD_SCHEMA
            && p.tenant_id == self.tenant_id
            && p.generation == self.generation
            && p.model == self.model
            && p.model_version == self.model_version
            && p.embedding_model == self.embedding_model
            && p.task == self.task
            && p.system_prompt_hash == self.system_prompt_hash
            && p.params_hash == self.params_hash
            && p.lang == self.lang
            && p.expires_at > self.now
    }

    /// Keyword equality conditions as (field, value) pairs.
    pub fn keyword_conditions(&self) -> [(&'static str, &str); 8] {
        [
            ("tenant_id", &self.tenant_id),
            ("model", &self.model),
            ("model_version", &self.model_version),
            ("embedding_model", &self.embedding_model),
            ("task", &self.task),
            ("system_prompt_hash", &self.system_prompt_hash),
            ("params_hash", &self.params_hash),
            ("lang", &self.lang),
        ]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemanticMatch {
    pub id: String,
    pub score: f32,
    pub payload: SemanticPayload,
}

#[async_trait]
pub trait VectorIndex: Send + Sync + std::fmt::Debug {
    /// Configured vector dimension.
    fn dimension(&self) -> usize;
    /// Idempotent: creates the collection if missing, verifies it otherwise.
    /// Never drops or recreates an existing collection.
    async fn ensure_collection(&self) -> Result<(), StoreError>;
    async fn upsert(
        &self,
        id: &str,
        vector: Vec<f32>,
        payload: &SemanticPayload,
    ) -> Result<(), StoreError>;
    /// Best matches with `score >= threshold`, highest first.
    async fn search(
        &self,
        vector: &[f32],
        filter: &SemanticFilter,
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<SemanticMatch>, StoreError>;
    async fn delete(&self, id: &str) -> Result<(), StoreError>;
    /// Remove entries with `expires_at <= now`.
    async fn purge_expired(&self, now: u64) -> Result<(), StoreError>;
    async fn delete_tenant(&self, tenant_id: &str) -> Result<(), StoreError>;
    /// Reachable and collection present.
    async fn health(&self) -> Result<(), StoreError>;
}

/// Validate a vector before sending it anywhere.
pub fn check_vector(vector: &[f32], dimension: usize) -> Result<(), StoreError> {
    if vector.len() != dimension {
        return Err(StoreError::Schema(format!(
            "vector has {} dims, collection expects {dimension}",
            vector.len()
        )));
    }
    if vector.iter().any(|x| !x.is_finite()) {
        return Err(StoreError::Serialization("vector contains NaN/inf".into()));
    }
    Ok(())
}
