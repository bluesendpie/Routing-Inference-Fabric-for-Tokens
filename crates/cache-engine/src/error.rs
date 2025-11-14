use rift_embedding_engine::EmbeddingError;

/// Failure of a storage backend (Redis/Valkey, Qdrant, in-memory).
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum StoreError {
    #[error("backend unavailable: {0}")]
    Unavailable(String),
    #[error("backend operation timed out")]
    Timeout,
    #[error("backend error: {0}")]
    Backend(String),
    /// Existing collection/schema is incompatible (never auto-recreated).
    #[error("schema mismatch: {0}")]
    Schema(String),
    #[error("serialization error: {0}")]
    Serialization(String),
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum CacheError {
    #[error("invalid tenant id: {0}")]
    InvalidTenant(String),
    #[error("invalid cache configuration: {0}")]
    Config(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Embedding(#[from] EmbeddingError),
}
