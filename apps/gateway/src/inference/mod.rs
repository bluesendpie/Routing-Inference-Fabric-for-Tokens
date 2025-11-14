//! Hybrid inference orchestration: availability, bounded concurrency, circuit
//! breakers, fallback chain and streaming. High-level Local-vs-Cloud routing
//! decisions are made by `rift-routing-engine`; this module only executes them.

mod breaker;
mod exec;
mod gate;
pub mod sse;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use rift_common::InferenceConfig;
use rift_common::api::DependencyStatus;
use rift_inference_adapter::{BackendHealth, InferenceBackend};
use rift_routing_engine::{
    Availability, Complexity, HostProbe, Location, ModelRegistry, ResourceSnapshot, Router,
    RoutingPolicy,
};
use serde::Serialize;
use tokio::sync::Mutex;

pub use breaker::{Breaker, BreakerState};
pub use exec::{Attempt, Completed, ExecFailure, Executed, HubStream};
pub use gate::{Gate, GateError, Permit};

#[derive(Debug, Default)]
struct Stats {
    requests: AtomicU64,
    local: AtomicU64,
    cloud: AtomicU64,
    fallbacks: AtomicU64,
    failures: AtomicU64,
    cancelled: AtomicU64,
    no_route: AtomicU64,
    latency_ms_total: AtomicU64,
    completed: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatsSnapshot {
    pub requests_routed: u64,
    pub executed_local: u64,
    pub executed_cloud: u64,
    pub fallbacks_used: u64,
    pub failures: u64,
    pub cancelled_streams: u64,
    pub no_route: u64,
    pub avg_latency_ms: Option<u64>,
}

#[derive(Debug, Clone)]
struct CachedHealth {
    at: Instant,
    health: BackendHealth,
    /// `None` = runtime did not (or could not) list models: unknown.
    models: Option<Vec<String>>,
}

pub struct InferenceHub {
    router: Router,
    backends: HashMap<String, Arc<dyn InferenceBackend>>,
    breakers: HashMap<String, Arc<Breaker>>,
    local_gate: Arc<Gate>,
    cloud_gate: Arc<Gate>,
    health: Mutex<HashMap<String, CachedHealth>>,
    policy: RoutingPolicy,
    cfg: InferenceConfig,
    probe: HostProbe,
    stats: Arc<Stats>,
}

impl std::fmt::Debug for InferenceHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InferenceHub")
            .field("models", &self.router.registry().models().len())
            .field("backends", &self.backends.keys().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub provider: String,
    pub location: Location,
    pub backend: String,
    pub enabled: bool,
    pub available: bool,
    pub detail: Option<String>,
    pub circuit: Option<BreakerState>,
    pub price_configured: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HubStatus {
    pub models: Vec<ModelStatus>,
    pub resources: ResourceSnapshot,
    pub stats: StatsSnapshot,
}

fn parse_complexity(s: &str) -> Complexity {
    match s {
        "low" => Complexity::Low,
        "high" => Complexity::High,
        _ => Complexity::Medium,
    }
}

impl InferenceHub {
    pub fn new(
        cfg: &InferenceConfig,
        registry: ModelRegistry,
        backends: HashMap<String, Arc<dyn InferenceBackend>>,
    ) -> Self {
        let breakers = backends
            .keys()
            .map(|id| {
                (
                    id.clone(),
                    Arc::new(Breaker::new(
                        cfg.breaker_failure_threshold,
                        cfg.breaker_cooldown,
                    )),
                )
            })
            .collect();
        let policy = RoutingPolicy {
            cloud_allowed: cfg.tenant_cloud_allowed,
            sensitive_to_cloud: cfg.sensitive_to_cloud,
            prefer_local_up_to: parse_complexity(&cfg.prefer_local_up_to),
            max_cost_usd_per_request: cfg.max_cost_usd_per_request,
            allow_fallback: cfg.max_attempts > 1,
            max_attempts: cfg.max_attempts,
            strict_capability: cfg.strict_capability,
            local_max_queue: cfg.local_max_queue,
            local_min_free_ram_mb: cfg.local_min_free_ram_mb,
        };
        Self {
            router: Router::new(registry),
            backends,
            breakers,
            local_gate: Gate::new(
                cfg.local_max_concurrent,
                cfg.local_max_queue,
                cfg.local_queue_wait,
            ),
            cloud_gate: Gate::new(
                cfg.cloud_max_concurrent,
                cfg.cloud_max_concurrent,
                Duration::from_millis(2_000),
            ),
            health: Mutex::new(HashMap::new()),
            policy,
            cfg: cfg.clone(),
            probe: HostProbe::new(),
            stats: Arc::new(Stats::default()),
        }
    }

    pub fn router(&self) -> &Router {
        &self.router
    }

    pub fn policy(&self) -> &RoutingPolicy {
        &self.policy
    }

    pub fn backend_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.backends.keys().cloned().collect();
        ids.sort();
        ids
    }

    fn gate(&self, location: Location) -> &Arc<Gate> {
        match location {
            Location::Local => &self.local_gate,
            Location::Cloud => &self.cloud_gate,
        }
    }

    /// Health (+ model list) of one backend, reused for `health_ttl`.
    async fn backend_health(&self, id: &str) -> Option<CachedHealth> {
        let backend = self.backends.get(id)?;
        {
            let cache = self.health.lock().await;
            if let Some(c) = cache.get(id) {
                if c.at.elapsed() <= self.cfg.health_ttl {
                    return Some(c.clone());
                }
            }
        }
        let health = backend.health().await;
        let models = if health.status == DependencyStatus::Healthy {
            backend.models().await.ok()
        } else {
            None
        };
        let fresh = CachedHealth {
            at: Instant::now(),
            health,
            models,
        };
        self.health
            .lock()
            .await
            .insert(id.to_owned(), fresh.clone());
        Some(fresh)
    }

    /// Real-time availability of every registry model.
    pub async fn availability(&self) -> HashMap<String, Availability> {
        let ids: Vec<String> = {
            let mut v: Vec<String> = self
                .router
                .registry()
                .models()
                .iter()
                .map(|m| m.backend.clone())
                .collect();
            v.sort();
            v.dedup();
            v
        };
        let probed: HashMap<String, Option<CachedHealth>> = join_all(
            ids.iter()
                .map(|id| async move { (id.clone(), self.backend_health(id).await) }),
        )
        .await
        .into_iter()
        .collect();

        let mut out = HashMap::new();
        for m in self.router.registry().models() {
            let a = match (self.breakers.get(&m.backend), probed.get(&m.backend)) {
                (None, _) | (_, None | Some(None)) => Availability::down("backend not configured"),
                (Some(b), _) if !b.would_allow() => Availability::down("circuit open"),
                (_, Some(Some(h))) => match h.health.status {
                    DependencyStatus::Healthy => match &h.models {
                        Some(list) if !list.is_empty() && !list.contains(&m.upstream_model) => {
                            Availability::down("model not loaded in runtime")
                        }
                        _ => Availability::up(),
                    },
                    DependencyStatus::Degraded => {
                        Availability::down(format!("runtime busy/loading: {}", h.health.detail))
                    }
                    _ => Availability::down(h.health.detail.clone()),
                },
            };
            out.insert(m.id.clone(), a);
        }
        out
    }

    pub fn resources(&self) -> ResourceSnapshot {
        let host = self.probe.sample();
        ResourceSnapshot {
            local_inflight: self.local_gate.inflight(),
            local_queued: self.local_gate.queued(),
            local_max_concurrent: self.local_gate.max_concurrent(),
            ram_available_mb: host.ram_available_mb,
            ram_total_mb: host.ram_total_mb,
            cpu_percent: host.cpu_percent,
            vram_free_mb: None,
            gpu_percent: None,
        }
    }

    pub fn stats(&self) -> StatsSnapshot {
        let s = &self.stats;
        let done = s.completed.load(Ordering::Relaxed);
        StatsSnapshot {
            requests_routed: s.requests.load(Ordering::Relaxed),
            executed_local: s.local.load(Ordering::Relaxed),
            executed_cloud: s.cloud.load(Ordering::Relaxed),
            fallbacks_used: s.fallbacks.load(Ordering::Relaxed),
            failures: s.failures.load(Ordering::Relaxed),
            cancelled_streams: s.cancelled.load(Ordering::Relaxed),
            no_route: s.no_route.load(Ordering::Relaxed),
            avg_latency_ms: (done > 0).then(|| s.latency_ms_total.load(Ordering::Relaxed) / done),
        }
    }

    pub fn note_no_route(&self) {
        self.stats.no_route.fetch_add(1, Ordering::Relaxed);
    }

    pub async fn status(&self) -> HubStatus {
        let avail = self.availability().await;
        let models = self
            .router
            .registry()
            .models()
            .iter()
            .map(|m| {
                let a = avail.get(&m.id);
                ModelStatus {
                    id: m.id.clone(),
                    provider: m.provider.clone(),
                    location: m.location,
                    backend: m.backend.clone(),
                    enabled: m.enabled,
                    available: m.enabled && a.is_some_and(|a| a.available),
                    detail: a.and_then(|a| a.reason.clone()),
                    circuit: self.breakers.get(&m.backend).map(|b| b.state()),
                    price_configured: m.price.is_some(),
                }
            })
            .collect();
        HubStatus {
            models,
            resources: self.resources(),
            stats: self.stats(),
        }
    }

    /// Readiness checks for the configured backends (all optional).
    pub async fn readiness(&self) -> Vec<rift_common::api::DependencyCheck> {
        use rift_common::api::DependencyCheck;
        let mut out = Vec::new();
        for id in ["llama", "litellm"] {
            let used = self
                .router
                .registry()
                .models()
                .iter()
                .any(|m| m.backend == id);
            let check = match self.backend_health(id).await {
                _ if !used => DependencyCheck::new(id, DependencyStatus::Disabled, false)
                    .with_detail("no registry model uses this backend"),
                None => DependencyCheck::new(id, DependencyStatus::Disabled, false)
                    .with_detail("backend URL not configured"),
                Some(h) => {
                    DependencyCheck::new(id, h.health.status, false).with_detail(h.health.detail)
                }
            };
            out.push(check);
        }
        out
    }
}
