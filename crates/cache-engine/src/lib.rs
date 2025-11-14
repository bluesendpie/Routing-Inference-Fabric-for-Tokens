//! RIFT cache engine: exact cache (Redis/Valkey), semantic cache (Qdrant +
//! embeddings), context-aware validation, admission policy, tenant isolation
//! and request coalescing.
//!
//! Storage backends sit behind [`KvStore`] and [`VectorIndex`] so the rest of
//! RIFT never depends on Redis or Qdrant details. In-memory implementations
//! ([`memory`]) are provided for tests and development.

pub mod context;
pub mod dedup;
pub mod engine;
pub mod error;
pub mod guard;
pub mod kv;
pub mod memory;
pub mod policy;
pub mod qdrant;
pub mod redis_kv;
pub mod stats;
pub mod tenant;
pub mod testing;
pub mod validation;
pub mod vector;

pub use context::{CacheContext, Lang, TaskCategory};
pub use dedup::{FlightError, SingleFlight};
pub use engine::{
    CacheEngine, CacheEngineConfig, CacheHit, CacheSource, LookupOutcome, MissReason, StoreOutcome,
};
pub use error::{CacheError, StoreError};
pub use kv::KvStore;
pub use policy::{Admission, CachePolicy, Eligibility, PolicyConfig, RejectReason, SkipReason};
pub use stats::{CacheStats, StatsSnapshot};
pub use tenant::{TenantContext, TenantId, TenantSource};
pub use vector::{SemanticFilter, SemanticMatch, SemanticPayload, VectorIndex};

/// Seconds since the Unix epoch (0 if the clock is before 1970).
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(data))
}
