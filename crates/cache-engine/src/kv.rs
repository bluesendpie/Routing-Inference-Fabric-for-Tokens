//! Key-value storage abstraction for the exact cache and coordination data.

use std::time::Duration;

use async_trait::async_trait;

use crate::StoreError;

#[async_trait]
pub trait KvStore: Send + Sync + std::fmt::Debug {
    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError>;
    /// Store with a mandatory TTL (cache entries never live forever).
    async fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<(), StoreError>;
    async fn delete(&self, key: &str) -> Result<bool, StoreError>;
    /// Atomically increment an integer key (no TTL), returning the new value.
    async fn incr(&self, key: &str) -> Result<u64, StoreError>;
    /// Remaining TTL, `None` if the key is missing or has no TTL.
    async fn ttl(&self, key: &str) -> Result<Option<Duration>, StoreError>;
    async fn ping(&self) -> Result<(), StoreError>;
}

/// Read an integer key, 0 when absent.
pub async fn get_u64(store: &dyn KvStore, key: &str) -> Result<u64, StoreError> {
    match store.get(key).await? {
        None => Ok(0),
        Some(raw) => std::str::from_utf8(&raw)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| StoreError::Serialization(format!("{key} is not an integer"))),
    }
}
