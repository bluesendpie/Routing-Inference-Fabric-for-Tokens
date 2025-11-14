//! Cache orchestration: exact → semantic lookup with validation, admission-
//! controlled storage, invalidation, coalescing and health.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rift_common::CacheConfig;
use rift_common::api::{ChatCompletionResponse, DependencyCheck, DependencyStatus};
use rift_embedding_engine::EmbeddingService;

use crate::context::{CacheContext, generation_key};
use crate::dedup::{FlightError, FlightRole, SingleFlight};
use crate::kv::{KvStore, get_u64};
use crate::policy::{Admission, CachePolicy, PolicyConfig, RejectReason, SkipReason};
use crate::qdrant::QdrantIndex;
use crate::redis_kv::RedisKv;
use crate::stats::{CacheStats, StatsSnapshot};
use crate::tenant::TenantId;
use crate::validation::{MatchKind, StoredEntry, ValidationFailure, validate};
use crate::vector::{PAYLOAD_SCHEMA, SemanticFilter, SemanticPayload, VectorIndex};
use crate::{CacheError, StoreError, unix_now};

#[derive(Debug, Clone)]
pub struct CacheEngineConfig {
    pub policy: PolicyConfig,
    pub model_version: String,
    pub semantic_enabled: bool,
    pub semantic_required: bool,
    pub semantic_threshold: f32,
    /// Candidates fetched per semantic search (validated in score order).
    pub semantic_candidates: usize,
    pub dedup_timeout: Duration,
    pub dedup_max_inflight: usize,
    pub health_timeout: Duration,
}

impl Default for CacheEngineConfig {
    fn default() -> Self {
        Self {
            policy: PolicyConfig::default(),
            model_version: "v1".into(),
            semantic_enabled: true,
            semantic_required: true,
            semantic_threshold: rift_common::config::DEFAULT_SEMANTIC_THRESHOLD,
            semantic_candidates: 5,
            dedup_timeout: Duration::from_secs(10),
            dedup_max_inflight: 1_024,
            health_timeout: Duration::from_secs(1),
        }
    }
}

impl CacheEngineConfig {
    pub fn from_app(cfg: &CacheConfig) -> Self {
        Self {
            policy: PolicyConfig {
                exact_ttl: cfg.exact_ttl,
                volatile_ttl: cfg.volatile_ttl,
                max_entry_bytes: cfg.max_entry_bytes,
                ..PolicyConfig::default()
            },
            model_version: cfg.model_version.clone(),
            semantic_enabled: cfg.semantic_enabled,
            semantic_required: cfg.semantic_required,
            semantic_threshold: cfg.semantic_threshold,
            semantic_candidates: 5,
            dedup_timeout: cfg.dedup_timeout,
            dedup_max_inflight: cfg.dedup_max_inflight,
            health_timeout: cfg.health_timeout,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CacheSource {
    Exact,
    Semantic { score: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheHit {
    pub response: ChatCompletionResponse,
    pub source: CacheSource,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MissReason {
    NotFound,
    Ineligible(SkipReason),
    /// A backend failed; the cache fails open (request continues uncached).
    Backend(String),
    Coalesce(FlightError),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LookupOutcome {
    Hit(CacheHit),
    Miss(MissReason),
}

#[derive(Debug, Clone, PartialEq)]
pub enum StoreOutcome {
    Stored {
        ttl: Duration,
        semantic_indexed: bool,
    },
    Rejected(RejectReason),
}

pub struct CacheEngine {
    kv: Arc<dyn KvStore>,
    index: Option<Arc<dyn VectorIndex>>,
    embeddings: EmbeddingService,
    policy: CachePolicy,
    cfg: CacheEngineConfig,
    stats: CacheStats,
    flights: SingleFlight<LookupOutcome>,
    collection_ready: AtomicBool,
    clock: Box<dyn Fn() -> u64 + Send + Sync>,
}

impl std::fmt::Debug for CacheEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheEngine")
            .field("kv", &self.kv)
            .field("index", &self.index)
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

/// UUID point id derived from the exact key (idempotent upserts).
fn point_id(exact_key: &str) -> String {
    uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_OID, exact_key.as_bytes()).to_string()
}

impl CacheEngine {
    pub fn new(
        kv: Arc<dyn KvStore>,
        index: Option<Arc<dyn VectorIndex>>,
        embeddings: EmbeddingService,
        cfg: CacheEngineConfig,
    ) -> Self {
        Self {
            kv,
            index,
            embeddings,
            policy: CachePolicy::new(cfg.policy.clone()),
            flights: SingleFlight::new(cfg.dedup_max_inflight),
            cfg,
            stats: CacheStats::default(),
            collection_ready: AtomicBool::new(false),
            clock: Box::new(unix_now),
        }
    }

    /// Build Redis/Valkey + Qdrant backends from application configuration.
    /// Connections are lazy: this succeeds even if the services are down.
    pub fn from_config(
        cfg: &CacheConfig,
        embeddings: EmbeddingService,
        dimension: usize,
    ) -> Result<Self, CacheError> {
        let kv = RedisKv::new(
            cfg.redis_url.expose(),
            cfg.redis_connect_timeout,
            cfg.redis_op_timeout,
        )
        .map_err(|e| CacheError::Config(e.to_string()))?;
        let index: Option<Arc<dyn VectorIndex>> = if cfg.semantic_enabled {
            Some(Arc::new(
                QdrantIndex::new(
                    &cfg.qdrant_url,
                    &cfg.qdrant_collection,
                    dimension,
                    cfg.qdrant_api_key.as_ref().map(|k| k.expose().to_owned()),
                    cfg.qdrant_timeout,
                )
                .map_err(|e| CacheError::Config(e.to_string()))?,
            ))
        } else {
            None
        };
        Ok(Self::new(
            Arc::new(kv),
            index,
            embeddings,
            CacheEngineConfig::from_app(cfg),
        ))
    }

    /// Override the wall clock (unix seconds) — tests only.
    pub fn with_clock(mut self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        self.clock = Box::new(clock);
        self
    }

    pub fn config(&self) -> &CacheEngineConfig {
        &self.cfg
    }

    pub fn stats(&self) -> StatsSnapshot {
        self.stats.snapshot()
    }

    pub fn policy(&self) -> &CachePolicy {
        &self.policy
    }

    fn semantic_active(&self) -> bool {
        self.cfg.semantic_enabled && self.index.is_some()
    }

    async fn generation(&self, ctx: &CacheContext) -> Result<u64, StoreError> {
        get_u64(self.kv.as_ref(), &ctx.generation_key()).await
    }

    async fn ensure_collection(&self, index: &dyn VectorIndex) -> Result<(), StoreError> {
        if self.collection_ready.load(Ordering::Acquire) {
            return Ok(());
        }
        index.ensure_collection().await?;
        self.collection_ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Initialize external schema (idempotent). Safe to call at startup and
    /// again later; failures are retried lazily on use.
    pub async fn initialize(&self) -> Result<(), CacheError> {
        if let Some(index) = &self.index {
            if self.cfg.semantic_enabled {
                self.ensure_collection(index.as_ref()).await?;
            }
        }
        Ok(())
    }

    fn backend_miss(&self, what: &str, err: impl std::fmt::Display) -> LookupOutcome {
        CacheStats::inc(&self.stats.backend_errors);
        CacheStats::inc(&self.stats.misses);
        tracing::warn!(component = what, error = %err, "cache backend error; failing open");
        LookupOutcome::Miss(MissReason::Backend(format!("{what}: {err}")))
    }

    fn decode(bytes: &[u8]) -> Option<StoredEntry> {
        serde_json::from_slice(bytes).ok()
    }

    fn reject(&self, kind: MatchKind, failure: ValidationFailure) {
        CacheStats::inc(&self.stats.validation_rejections);
        tracing::debug!(
            ?kind,
            ?failure,
            "cached entry rejected by context validation"
        );
    }

    /// Look up a cached response. Never returns an error: backend failures
    /// become misses (fail-open) and are counted.
    pub async fn lookup(&self, ctx: &CacheContext) -> LookupOutcome {
        CacheStats::inc(&self.stats.lookups);
        let elig = self.policy.eligibility(ctx);
        if !elig.exact && !elig.semantic {
            CacheStats::inc(&self.stats.skipped);
            CacheStats::inc(&self.stats.misses);
            return LookupOutcome::Miss(MissReason::Ineligible(
                elig.reason.unwrap_or(SkipReason::Streaming),
            ));
        }
        let generation = match self.generation(ctx).await {
            Ok(g) => g,
            Err(e) => return self.backend_miss("redis", e),
        };
        let now = (self.clock)();

        if elig.exact {
            let key = ctx.exact_key(generation);
            match self.kv.get(&key).await {
                Ok(Some(bytes)) => match Self::decode(&bytes) {
                    Some(entry) => match validate(&entry, ctx, generation, now, MatchKind::Exact) {
                        Ok(()) => {
                            CacheStats::inc(&self.stats.exact_hits);
                            return LookupOutcome::Hit(CacheHit {
                                response: entry.response,
                                source: CacheSource::Exact,
                            });
                        }
                        Err(f) => self.reject(MatchKind::Exact, f),
                    },
                    None => {
                        self.reject(MatchKind::Exact, ValidationFailure::Schema);
                        let _ = self.kv.delete(&key).await;
                    }
                },
                Ok(None) => {}
                Err(e) => return self.backend_miss("redis", e),
            }
        }

        if elig.semantic && self.semantic_active() {
            match self.semantic_lookup(ctx, generation, now).await {
                Ok(Some(hit)) => {
                    CacheStats::inc(&self.stats.semantic_hits);
                    return LookupOutcome::Hit(hit);
                }
                Ok(None) => {}
                Err(e) => return self.backend_miss("semantic", e),
            }
        }
        CacheStats::inc(&self.stats.misses);
        LookupOutcome::Miss(MissReason::NotFound)
    }

    fn semantic_filter(
        &self,
        ctx: &CacheContext,
        generation: u64,
        now: u64,
        embedding_model: String,
    ) -> SemanticFilter {
        SemanticFilter {
            tenant_id: ctx.tenant.tenant_id().as_str().to_owned(),
            generation,
            model: ctx.model.clone(),
            model_version: ctx.model_version.clone(),
            embedding_model,
            task: ctx.task.as_str().to_owned(),
            system_prompt_hash: ctx.system_prompt_hash.clone(),
            params_hash: ctx.params_hash.clone(),
            lang: ctx.lang.as_str().to_owned(),
            now,
        }
    }

    async fn semantic_lookup(
        &self,
        ctx: &CacheContext,
        generation: u64,
        now: u64,
    ) -> Result<Option<CacheHit>, CacheError> {
        let Some(index) = &self.index else {
            return Ok(None);
        };
        let embedding_model = self.embeddings.model_id().ok_or_else(|| {
            CacheError::Embedding(rift_embedding_engine::EmbeddingError::Unavailable(
                "not ready".into(),
            ))
        })?;
        let vector = self
            .embeddings
            .embed(vec![ctx.query_text.clone()])
            .await?
            .pop()
            .unwrap_or_default();
        self.ensure_collection(index.as_ref()).await?;
        let filter = self.semantic_filter(ctx, generation, now, embedding_model);
        let candidates = index
            .search(
                &vector,
                &filter,
                self.cfg.semantic_candidates,
                self.cfg.semantic_threshold,
            )
            .await?;
        for m in candidates {
            if !filter.matches(&m.payload) || m.score < self.cfg.semantic_threshold {
                self.reject(MatchKind::Semantic, ValidationFailure::Tenant);
                continue;
            }
            if let Err(veto) = crate::guard::check(&ctx.query_text, &m.payload.query_text) {
                CacheStats::inc(&self.stats.guard_vetoes);
                tracing::debug!(
                    ?veto,
                    score = m.score,
                    "semantic candidate vetoed by lexical guard"
                );
                continue;
            }
            let Some(bytes) = self.kv.get(&m.payload.exact_key).await? else {
                // Response expired/evicted from Redis: drop the stale vector.
                let _ = index.delete(&m.id).await;
                CacheStats::inc(&self.stats.stale_points_removed);
                continue;
            };
            let Some(entry) = Self::decode(&bytes) else {
                self.reject(MatchKind::Semantic, ValidationFailure::Schema);
                continue;
            };
            match validate(&entry, ctx, generation, now, MatchKind::Semantic) {
                Ok(()) => {
                    return Ok(Some(CacheHit {
                        response: entry.response,
                        source: CacheSource::Semantic { score: m.score },
                    }));
                }
                Err(f) => self.reject(MatchKind::Semantic, f),
            }
        }
        Ok(None)
    }

    /// Lookup with single-flight coalescing: concurrent identical requests of
    /// the same tenant share one lookup (and, from Batch 2, one upstream call).
    pub async fn lookup_coalesced(&self, ctx: &CacheContext) -> (LookupOutcome, FlightRole) {
        let key = ctx.flight_key();
        match self
            .flights
            .run(&key, self.cfg.dedup_timeout, || self.lookup(ctx))
            .await
        {
            Ok((outcome, role)) => {
                if role == FlightRole::Follower {
                    CacheStats::inc(&self.stats.coalesced);
                }
                (outcome, role)
            }
            Err(e) => (
                LookupOutcome::Miss(MissReason::Coalesce(e)),
                FlightRole::Follower,
            ),
        }
    }

    pub fn inflight(&self) -> usize {
        self.flights.inflight()
    }

    /// Store an upstream result if the admission policy allows it.
    pub async fn store(
        &self,
        ctx: &CacheContext,
        status: u16,
        response: &ChatCompletionResponse,
    ) -> Result<StoreOutcome, CacheError> {
        let (ttl, semantic) = match self.policy.admit(ctx, status, response) {
            Admission::Admit { ttl, semantic } => (ttl, semantic),
            Admission::Reject(reason) => {
                CacheStats::inc(&self.stats.admission_rejections);
                return Ok(StoreOutcome::Rejected(reason));
            }
        };
        let generation = self.generation(ctx).await?;
        let now = (self.clock)();
        let entry = StoredEntry::new(ctx, generation, now, ttl.as_secs(), response.clone());
        let bytes =
            serde_json::to_vec(&entry).map_err(|e| StoreError::Serialization(e.to_string()))?;
        if bytes.len() > self.policy.config().max_entry_bytes {
            CacheStats::inc(&self.stats.admission_rejections);
            return Ok(StoreOutcome::Rejected(RejectReason::TooLarge));
        }
        let key = ctx.exact_key(generation);
        self.kv.set(&key, &bytes, ttl).await?;
        CacheStats::inc(&self.stats.stores);

        let mut semantic_indexed = false;
        if semantic && self.semantic_active() {
            match self.index_semantic(ctx, generation, now, ttl, &key).await {
                Ok(()) => semantic_indexed = true,
                Err(e) => {
                    tracing::warn!(error = %e, "semantic indexing failed; entry kept in exact cache only")
                }
            }
        }
        Ok(StoreOutcome::Stored {
            ttl,
            semantic_indexed,
        })
    }

    async fn index_semantic(
        &self,
        ctx: &CacheContext,
        generation: u64,
        now: u64,
        ttl: Duration,
        key: &str,
    ) -> Result<(), CacheError> {
        let Some(index) = &self.index else {
            return Ok(());
        };
        let embedding_model = self.embeddings.model_id().ok_or_else(|| {
            CacheError::Embedding(rift_embedding_engine::EmbeddingError::Unavailable(
                "not ready".into(),
            ))
        })?;
        let vector = self
            .embeddings
            .embed(vec![ctx.query_text.clone()])
            .await?
            .pop()
            .unwrap_or_default();
        self.ensure_collection(index.as_ref()).await?;
        let payload = SemanticPayload {
            schema: PAYLOAD_SCHEMA,
            tenant_id: ctx.tenant.tenant_id().as_str().to_owned(),
            generation,
            model: ctx.model.clone(),
            model_version: ctx.model_version.clone(),
            embedding_model,
            task: ctx.task.as_str().to_owned(),
            system_prompt_hash: ctx.system_prompt_hash.clone(),
            params_hash: ctx.params_hash.clone(),
            lang: ctx.lang.as_str().to_owned(),
            exact_key: key.to_owned(),
            query_text: ctx.query_text.clone(),
            created_at: now,
            expires_at: now.saturating_add(ttl.as_secs()),
        };
        index.upsert(&point_id(key), vector, &payload).await?;
        Ok(())
    }

    /// Remove the cached entry for exactly this request.
    pub async fn invalidate(&self, ctx: &CacheContext) -> Result<bool, CacheError> {
        let generation = self.generation(ctx).await?;
        let key = ctx.exact_key(generation);
        let removed = self.kv.delete(&key).await?;
        if let Some(index) = &self.index {
            if let Err(e) = index.delete(&point_id(&key)).await {
                tracing::warn!(error = %e, "failed to delete semantic point during invalidation");
            }
        }
        Ok(removed)
    }

    /// Invalidate every entry of a tenant in O(1) by bumping its generation;
    /// old entries become unreachable and expire by TTL. Vectors of the
    /// tenant are deleted best-effort.
    pub async fn invalidate_tenant(&self, tenant: &TenantId) -> Result<u64, CacheError> {
        let generation = self.kv.incr(&generation_key(tenant.as_str())).await?;
        if let Some(index) = &self.index {
            if let Err(e) = index.delete_tenant(tenant.as_str()).await {
                tracing::warn!(error = %e, "failed to delete tenant vectors; they are unreachable by generation filter");
            }
        }
        Ok(generation)
    }

    /// Delete expired vectors (Redis expires entries by itself).
    pub async fn purge_expired(&self) -> Result<(), CacheError> {
        if let Some(index) = &self.index {
            if self.collection_ready.load(Ordering::Acquire) {
                index.purge_expired((self.clock)()).await?;
            }
        }
        Ok(())
    }

    /// Bounded, concurrent dependency checks: redis, qdrant, embedding, cache.
    pub async fn health(&self) -> Vec<DependencyCheck> {
        let timeout = self.cfg.health_timeout;
        let qdrant_check = async {
            match (&self.index, self.cfg.semantic_enabled) {
                (Some(index), true) => Some(
                    timed_check(timeout, async {
                        if index.health().await.is_ok() {
                            return Ok(());
                        }
                        // Qdrant reachable but collection missing: create it (idempotent).
                        self.collection_ready.store(false, Ordering::Release);
                        self.ensure_collection(index.as_ref()).await?;
                        index.health().await
                    })
                    .await,
                ),
                _ => None,
            }
        };
        let ((redis_status, redis_ms, redis_err), qdrant) =
            tokio::join!(timed_check(timeout, self.kv.ping()), qdrant_check);

        let mut checks = Vec::with_capacity(4);
        let mut redis = DependencyCheck::new("redis", redis_status, true).with_latency_ms(redis_ms);
        if let Some(e) = redis_err {
            redis = redis.with_detail(e);
        }
        checks.push(redis);

        let semantic_required = self.cfg.semantic_required && self.semantic_active();
        let qdrant_status = match qdrant {
            Some((status, ms, err)) => {
                let mut c =
                    DependencyCheck::new("qdrant", status, semantic_required).with_latency_ms(ms);
                if let Some(e) = err {
                    c = c.with_detail(e);
                }
                checks.push(c);
                status
            }
            None => {
                checks.push(
                    DependencyCheck::new("qdrant", DependencyStatus::Disabled, false)
                        .with_detail("semantic cache disabled"),
                );
                DependencyStatus::Disabled
            }
        };

        let emb = self.embeddings.health();
        let emb_status = if self.semantic_active() {
            emb.status
        } else {
            DependencyStatus::Disabled
        };
        checks.push(
            DependencyCheck::new(
                "embedding",
                emb_status,
                semantic_required && emb_status != DependencyStatus::Disabled,
            )
            .with_detail(emb.detail),
        );

        let semantic_ok = !self.semantic_active()
            || (qdrant_status == DependencyStatus::Healthy
                && emb_status == DependencyStatus::Healthy);
        let cache_status = match (redis_status, semantic_ok) {
            (DependencyStatus::Healthy, true) => DependencyStatus::Healthy,
            (DependencyStatus::Healthy, false) => DependencyStatus::Degraded,
            _ => DependencyStatus::Unavailable,
        };
        let s = self.stats();
        checks.push(
            DependencyCheck::new("cache", cache_status, false).with_detail(format!(
                "exact_hits={} semantic_hits={} misses={} coalesced={} rejections={} errors={} threshold={}",
                s.exact_hits,
                s.semantic_hits,
                s.misses,
                s.coalesced,
                s.validation_rejections + s.admission_rejections,
                s.backend_errors,
                self.cfg.semantic_threshold,
            )),
        );
        checks
    }
}

async fn timed_check<F>(timeout: Duration, fut: F) -> (DependencyStatus, u64, Option<String>)
where
    F: std::future::Future<Output = Result<(), StoreError>>,
{
    let start = Instant::now();
    let res = tokio::time::timeout(timeout, fut).await;
    let ms = start.elapsed().as_millis() as u64;
    match res {
        Ok(Ok(())) => (DependencyStatus::Healthy, ms, None),
        Ok(Err(e)) => (DependencyStatus::Unavailable, ms, Some(e.to_string())),
        Err(_) => (
            DependencyStatus::Unavailable,
            ms,
            Some("health check timed out".to_owned()),
        ),
    }
}
