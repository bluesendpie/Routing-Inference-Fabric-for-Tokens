//! Cache counters (exported via readiness detail now, Prometheus in Batch 3).

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

#[derive(Debug, Default)]
pub struct CacheStats {
    pub lookups: AtomicU64,
    pub exact_hits: AtomicU64,
    pub semantic_hits: AtomicU64,
    pub misses: AtomicU64,
    pub skipped: AtomicU64,
    pub validation_rejections: AtomicU64,
    pub guard_vetoes: AtomicU64,
    pub admission_rejections: AtomicU64,
    pub stores: AtomicU64,
    pub coalesced: AtomicU64,
    pub backend_errors: AtomicU64,
    pub stale_points_removed: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StatsSnapshot {
    pub lookups: u64,
    pub exact_hits: u64,
    pub semantic_hits: u64,
    pub misses: u64,
    pub skipped: u64,
    pub validation_rejections: u64,
    pub guard_vetoes: u64,
    pub admission_rejections: u64,
    pub stores: u64,
    pub coalesced: u64,
    pub backend_errors: u64,
    pub stale_points_removed: u64,
}

impl CacheStats {
    pub(crate) fn inc(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        StatsSnapshot {
            lookups: g(&self.lookups),
            exact_hits: g(&self.exact_hits),
            semantic_hits: g(&self.semantic_hits),
            misses: g(&self.misses),
            skipped: g(&self.skipped),
            validation_rejections: g(&self.validation_rejections),
            guard_vetoes: g(&self.guard_vetoes),
            admission_rejections: g(&self.admission_rejections),
            stores: g(&self.stores),
            coalesced: g(&self.coalesced),
            backend_errors: g(&self.backend_errors),
            stale_points_removed: g(&self.stale_points_removed),
        }
    }
}
