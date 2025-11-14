//! Application configuration loaded from environment variables.
//!
//! Every setting has a safe default so the gateway can start with zero
//! configuration in development. Invalid values fail fast at startup.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::str::FromStr;
use std::time::Duration;

pub const ENV_HOST: &str = "RIFT_HOST";
pub const ENV_PORT: &str = "RIFT_PORT";
pub const ENV_REQUEST_TIMEOUT_SECS: &str = "RIFT_REQUEST_TIMEOUT_SECS";
pub const ENV_BODY_LIMIT_BYTES: &str = "RIFT_BODY_LIMIT_BYTES";
pub const ENV_SHUTDOWN_GRACE_SECS: &str = "RIFT_SHUTDOWN_GRACE_SECS";
pub const ENV_LOG: &str = "RIFT_LOG";
pub const ENV_LOG_FORMAT: &str = "RIFT_LOG_FORMAT";

pub const ENV_CACHE_ENABLED: &str = "RIFT_CACHE_ENABLED";
pub const ENV_REDIS_URL: &str = "RIFT_REDIS_URL";
pub const ENV_REDIS_CONNECT_TIMEOUT_MS: &str = "RIFT_REDIS_CONNECT_TIMEOUT_MS";
pub const ENV_REDIS_OP_TIMEOUT_MS: &str = "RIFT_REDIS_OP_TIMEOUT_MS";
pub const ENV_CACHE_EXACT_TTL_SECS: &str = "RIFT_CACHE_EXACT_TTL_SECS";
pub const ENV_CACHE_VOLATILE_TTL_SECS: &str = "RIFT_CACHE_VOLATILE_TTL_SECS";
pub const ENV_CACHE_MAX_ENTRY_BYTES: &str = "RIFT_CACHE_MAX_ENTRY_BYTES";
pub const ENV_CACHE_MODEL_VERSION: &str = "RIFT_CACHE_MODEL_VERSION";
pub const ENV_CACHE_PURGE_INTERVAL_SECS: &str = "RIFT_CACHE_PURGE_INTERVAL_SECS";
pub const ENV_SEMANTIC_ENABLED: &str = "RIFT_SEMANTIC_CACHE_ENABLED";
pub const ENV_SEMANTIC_REQUIRED: &str = "RIFT_SEMANTIC_CACHE_REQUIRED";
pub const ENV_SEMANTIC_THRESHOLD: &str = "RIFT_SEMANTIC_THRESHOLD";
pub const ENV_QDRANT_URL: &str = "RIFT_QDRANT_URL";
pub const ENV_QDRANT_API_KEY: &str = "RIFT_QDRANT_API_KEY";
pub const ENV_QDRANT_COLLECTION: &str = "RIFT_QDRANT_COLLECTION";
pub const ENV_QDRANT_TIMEOUT_MS: &str = "RIFT_QDRANT_TIMEOUT_MS";
pub const ENV_EMBEDDING_MODEL: &str = "RIFT_EMBEDDING_MODEL";
pub const ENV_EMBEDDING_CACHE_DIR: &str = "RIFT_EMBEDDING_CACHE_DIR";
pub const ENV_EMBEDDING_THREADS: &str = "RIFT_EMBEDDING_THREADS";
pub const ENV_EMBEDDING_ALLOW_DOWNLOAD: &str = "RIFT_EMBEDDING_ALLOW_DOWNLOAD";
pub const ENV_EMBEDDING_TIMEOUT_MS: &str = "RIFT_EMBEDDING_TIMEOUT_MS";
pub const ENV_EMBEDDING_MAX_CONCURRENCY: &str = "RIFT_EMBEDDING_MAX_CONCURRENCY";
pub const ENV_HEALTH_TIMEOUT_MS: &str = "RIFT_HEALTH_TIMEOUT_MS";
pub const ENV_DEDUP_TIMEOUT_MS: &str = "RIFT_DEDUP_TIMEOUT_MS";
pub const ENV_DEDUP_MAX_INFLIGHT: &str = "RIFT_DEDUP_MAX_INFLIGHT";
pub const ENV_DEV_TENANT_ID: &str = "RIFT_DEV_TENANT_ID";

pub const ENV_INFERENCE_ENABLED: &str = "RIFT_INFERENCE_ENABLED";
pub const ENV_MODELS_FILE: &str = "RIFT_MODELS_FILE";
pub const ENV_LLAMA_URL: &str = "RIFT_LLAMA_URL";
pub const ENV_LITELLM_URL: &str = "RIFT_LITELLM_URL";
pub const ENV_LITELLM_API_KEY: &str = "RIFT_LITELLM_API_KEY";
pub const ENV_INFERENCE_TIMEOUT_MS: &str = "RIFT_INFERENCE_TIMEOUT_MS";
pub const ENV_STREAM_IDLE_TIMEOUT_MS: &str = "RIFT_STREAM_IDLE_TIMEOUT_MS";
pub const ENV_INFERENCE_CONNECT_TIMEOUT_MS: &str = "RIFT_INFERENCE_CONNECT_TIMEOUT_MS";
pub const ENV_INFERENCE_HEALTH_TIMEOUT_MS: &str = "RIFT_INFERENCE_HEALTH_TIMEOUT_MS";
pub const ENV_INFERENCE_HEALTH_TTL_MS: &str = "RIFT_INFERENCE_HEALTH_TTL_MS";
pub const ENV_LOCAL_MAX_CONCURRENT: &str = "RIFT_LOCAL_MAX_CONCURRENT";
pub const ENV_LOCAL_MAX_QUEUE: &str = "RIFT_LOCAL_MAX_QUEUE";
pub const ENV_LOCAL_QUEUE_WAIT_MS: &str = "RIFT_LOCAL_QUEUE_WAIT_MS";
pub const ENV_CLOUD_MAX_CONCURRENT: &str = "RIFT_CLOUD_MAX_CONCURRENT";
pub const ENV_MAX_ATTEMPTS: &str = "RIFT_MAX_ATTEMPTS";
pub const ENV_BREAKER_THRESHOLD: &str = "RIFT_BREAKER_FAILURE_THRESHOLD";
pub const ENV_BREAKER_COOLDOWN_MS: &str = "RIFT_BREAKER_COOLDOWN_MS";
pub const ENV_TENANT_CLOUD_ALLOWED: &str = "RIFT_TENANT_CLOUD_ALLOWED";
pub const ENV_SENSITIVE_TO_CLOUD: &str = "RIFT_SENSITIVE_TO_CLOUD";
pub const ENV_PREFER_LOCAL_UP_TO: &str = "RIFT_PREFER_LOCAL_UP_TO";
pub const ENV_MAX_COST_USD: &str = "RIFT_MAX_COST_USD_PER_REQUEST";
pub const ENV_STRICT_CAPABILITY: &str = "RIFT_STRICT_CAPABILITY";
pub const ENV_LOCAL_MIN_FREE_RAM_MB: &str = "RIFT_LOCAL_MIN_FREE_RAM_MB";

/// Default semantic similarity threshold (cosine). Chosen from the Batch 1
/// benchmark in `docs/benchmarks/semantic-cache.md`, not assumed.
pub const DEFAULT_SEMANTIC_THRESHOLD: f32 = 0.96;

/// Upper bounds that keep obviously wrong values from reaching runtime.
const MAX_REQUEST_TIMEOUT_SECS: u64 = 3_600;
const MAX_BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const MAX_SHUTDOWN_GRACE_SECS: u64 = 300;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("invalid value for {key}: {value:?} ({reason})")]
    Invalid {
        key: &'static str,
        value: String,
        reason: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Pretty,
    Json,
}

impl FromStr for LogFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pretty" | "text" => Ok(Self::Pretty),
            "json" => Ok(Self::Json),
            other => Err(format!("expected 'pretty' or 'json', got '{other}'")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub host: IpAddr,
    pub port: u16,
    /// Hard deadline for a whole request (handler + middleware).
    pub request_timeout: Duration,
    /// Maximum accepted request body size.
    pub body_limit_bytes: usize,
    /// Time allowed for in-flight requests to finish after a shutdown signal.
    pub shutdown_grace: Duration,
}

impl ServerConfig {
    pub fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.host, self.port)
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 8080,
            request_timeout: Duration::from_secs(30),
            body_limit_bytes: 1024 * 1024,
            shutdown_grace: Duration::from_secs(10),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogConfig {
    /// `tracing_subscriber::EnvFilter` directive, e.g. `info,rift_gateway=debug`.
    pub filter: String,
    pub format: LogFormat,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            filter: "info".to_owned(),
            format: LogFormat::Pretty,
        }
    }
}

/// String that never appears in `Debug` output (credentials, URLs with passwords).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret([redacted])")
    }
}

/// Cache subsystem configuration (Redis/Valkey exact cache, Qdrant semantic
/// cache, embedding engine, request coalescing).
#[derive(Debug, Clone, PartialEq)]
pub struct CacheConfig {
    pub enabled: bool,
    /// May contain a password, hence `Secret`.
    pub redis_url: Secret,
    pub redis_connect_timeout: Duration,
    pub redis_op_timeout: Duration,
    pub exact_ttl: Duration,
    /// TTL for responses to time-sensitive queries. Zero = never cache them.
    pub volatile_ttl: Duration,
    pub max_entry_bytes: usize,
    /// Part of every cache key/filter; bump to invalidate all entries after a
    /// model or prompt-template change.
    pub model_version: String,
    pub purge_interval: Duration,
    pub semantic_enabled: bool,
    /// If true, Qdrant/embedding outages make readiness `not_ready`.
    pub semantic_required: bool,
    pub semantic_threshold: f32,
    pub qdrant_url: String,
    pub qdrant_api_key: Option<Secret>,
    pub qdrant_collection: String,
    pub qdrant_timeout: Duration,
    pub embedding_model: String,
    pub embedding_cache_dir: String,
    pub embedding_threads: usize,
    pub embedding_allow_download: bool,
    pub embedding_timeout: Duration,
    pub embedding_max_concurrency: usize,
    pub health_timeout: Duration,
    pub dedup_timeout: Duration,
    pub dedup_max_inflight: usize,
    /// Internal development tenant used until authentication lands (Batch 3).
    pub dev_tenant_id: String,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            redis_url: Secret::new("redis://127.0.0.1:6379"),
            redis_connect_timeout: Duration::from_millis(1_000),
            redis_op_timeout: Duration::from_millis(500),
            exact_ttl: Duration::from_secs(3_600),
            volatile_ttl: Duration::ZERO,
            max_entry_bytes: 256 * 1024,
            model_version: "v1".to_owned(),
            purge_interval: Duration::from_secs(300),
            semantic_enabled: true,
            semantic_required: true,
            semantic_threshold: DEFAULT_SEMANTIC_THRESHOLD,
            qdrant_url: "http://127.0.0.1:6333".to_owned(),
            qdrant_api_key: None,
            qdrant_collection: "rift_semantic_cache".to_owned(),
            qdrant_timeout: Duration::from_millis(1_000),
            embedding_model: "paraphrase-multilingual-minilm-l12-v2".to_owned(),
            embedding_cache_dir: "models/fastembed".to_owned(),
            embedding_threads: 2,
            embedding_allow_download: true,
            embedding_timeout: Duration::from_millis(5_000),
            embedding_max_concurrency: 2,
            health_timeout: Duration::from_millis(1_000),
            dedup_timeout: Duration::from_millis(10_000),
            dedup_max_inflight: 1_024,
            dev_tenant_id: "dev-local".to_owned(),
        }
    }
}

/// Hybrid inference configuration (Batch 2). Disabled by default so the
/// gateway keeps its Batch 1 behaviour unless inference is switched on.
#[derive(Debug, Clone, PartialEq)]
pub struct InferenceConfig {
    pub enabled: bool,
    /// JSON model registry (see `configs/models.json`).
    pub models_file: String,
    /// llama.cpp `llama-server` base URL; `None` = local runtime not configured.
    pub llama_url: Option<String>,
    /// LiteLLM proxy base URL; `None` = cloud not configured.
    pub litellm_url: Option<String>,
    pub litellm_api_key: Option<Secret>,
    /// Deadline for one non-streaming upstream call.
    pub request_timeout: Duration,
    /// Max silence between streamed chunks (also bounds time-to-first-token).
    pub stream_idle_timeout: Duration,
    pub connect_timeout: Duration,
    pub health_timeout: Duration,
    /// How long a backend health probe result is reused.
    pub health_ttl: Duration,
    pub local_max_concurrent: usize,
    pub local_max_queue: usize,
    pub local_queue_wait: Duration,
    pub cloud_max_concurrent: usize,
    /// Primary + fallbacks (hard bound on attempts per request).
    pub max_attempts: usize,
    pub breaker_failure_threshold: u32,
    pub breaker_cooldown: Duration,
    /// Tenant policy (development tenant until Batch 3 authentication).
    pub tenant_cloud_allowed: bool,
    pub sensitive_to_cloud: bool,
    /// `low` | `medium` | `high`.
    pub prefer_local_up_to: String,
    pub max_cost_usd_per_request: Option<f64>,
    pub strict_capability: bool,
    pub local_min_free_ram_mb: Option<u64>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            models_file: "configs/models.json".to_owned(),
            llama_url: None,
            litellm_url: None,
            litellm_api_key: None,
            request_timeout: Duration::from_millis(60_000),
            stream_idle_timeout: Duration::from_millis(30_000),
            connect_timeout: Duration::from_millis(1_000),
            health_timeout: Duration::from_millis(1_500),
            health_ttl: Duration::from_millis(3_000),
            local_max_concurrent: 1,
            local_max_queue: 8,
            local_queue_wait: Duration::from_millis(10_000),
            cloud_max_concurrent: 16,
            max_attempts: 2,
            breaker_failure_threshold: 3,
            breaker_cooldown: Duration::from_millis(15_000),
            tenant_cloud_allowed: true,
            sensitive_to_cloud: false,
            prefer_local_up_to: "medium".to_owned(),
            max_cost_usd_per_request: None,
            strict_capability: false,
            local_min_free_ram_mb: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub log: LogConfig,
    pub cache: CacheConfig,
    pub inference: InferenceConfig,
}

impl AppConfig {
    /// Load configuration from the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Load configuration from an arbitrary key lookup (used by tests).
    pub fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let defaults = Self::default();
        let get = |key: &str| {
            lookup(key)
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };

        let host = parse_or(&get, ENV_HOST, defaults.server.host)?;
        let port: u16 = parse_or(&get, ENV_PORT, defaults.server.port)?;
        let timeout_secs = parse_or(
            &get,
            ENV_REQUEST_TIMEOUT_SECS,
            defaults.server.request_timeout.as_secs(),
        )?;
        let body_limit_bytes =
            parse_or(&get, ENV_BODY_LIMIT_BYTES, defaults.server.body_limit_bytes)?;
        let grace_secs = parse_or(
            &get,
            ENV_SHUTDOWN_GRACE_SECS,
            defaults.server.shutdown_grace.as_secs(),
        )?;
        let format = parse_or(&get, ENV_LOG_FORMAT, defaults.log.format)?;
        let filter = get(ENV_LOG).unwrap_or(defaults.log.filter);

        ensure_range(
            ENV_REQUEST_TIMEOUT_SECS,
            timeout_secs,
            1,
            MAX_REQUEST_TIMEOUT_SECS,
        )?;
        ensure_range(
            ENV_BODY_LIMIT_BYTES,
            body_limit_bytes,
            1,
            MAX_BODY_LIMIT_BYTES,
        )?;
        ensure_range(
            ENV_SHUTDOWN_GRACE_SECS,
            grace_secs,
            0,
            MAX_SHUTDOWN_GRACE_SECS,
        )?;

        let cache = load_cache(&get, defaults.cache)?;
        let inference = load_inference(&get, defaults.inference)?;

        Ok(Self {
            cache,
            inference,
            server: ServerConfig {
                host,
                port,
                request_timeout: Duration::from_secs(timeout_secs),
                body_limit_bytes,
                shutdown_grace: Duration::from_secs(grace_secs),
            },
            log: LogConfig { filter, format },
        })
    }
}

fn load_cache<G>(get: &G, d: CacheConfig) -> Result<CacheConfig, ConfigError>
where
    G: Fn(&str) -> Option<String>,
{
    let ms = |key: &'static str, default: Duration, min: u64, max: u64| {
        let v = parse_or(get, key, default.as_millis() as u64)?;
        ensure_range(key, v, min, max)?;
        Ok::<_, ConfigError>(Duration::from_millis(v))
    };
    let secs = |key: &'static str, default: Duration, min: u64, max: u64| {
        let v = parse_or(get, key, default.as_secs())?;
        ensure_range(key, v, min, max)?;
        Ok::<_, ConfigError>(Duration::from_secs(v))
    };
    let flag = |key: &'static str, default: bool| match get(key) {
        None => Ok(default),
        Some(raw) => parse_bool(&raw).ok_or(ConfigError::Invalid {
            key,
            value: raw,
            reason: "expected true/false".to_owned(),
        }),
    };

    let threshold: f32 = parse_or(get, ENV_SEMANTIC_THRESHOLD, d.semantic_threshold)?;
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(ConfigError::Invalid {
            key: ENV_SEMANTIC_THRESHOLD,
            value: threshold.to_string(),
            reason: "must be in (0.0, 1.0]".to_owned(),
        });
    }
    let max_entry_bytes = parse_or(get, ENV_CACHE_MAX_ENTRY_BYTES, d.max_entry_bytes)?;
    ensure_range(
        ENV_CACHE_MAX_ENTRY_BYTES,
        max_entry_bytes,
        1_024,
        16 * 1024 * 1024,
    )?;
    let threads = parse_or(get, ENV_EMBEDDING_THREADS, d.embedding_threads)?;
    ensure_range(ENV_EMBEDDING_THREADS, threads, 1, 64)?;
    let concurrency = parse_or(
        get,
        ENV_EMBEDDING_MAX_CONCURRENCY,
        d.embedding_max_concurrency,
    )?;
    ensure_range(ENV_EMBEDDING_MAX_CONCURRENCY, concurrency, 1, 64)?;
    let inflight = parse_or(get, ENV_DEDUP_MAX_INFLIGHT, d.dedup_max_inflight)?;
    ensure_range(ENV_DEDUP_MAX_INFLIGHT, inflight, 1, 1_000_000)?;

    let model_version = get(ENV_CACHE_MODEL_VERSION).unwrap_or(d.model_version);
    ensure_token(ENV_CACHE_MODEL_VERSION, &model_version)?;
    let collection = get(ENV_QDRANT_COLLECTION).unwrap_or(d.qdrant_collection);
    ensure_token(ENV_QDRANT_COLLECTION, &collection)?;

    Ok(CacheConfig {
        enabled: flag(ENV_CACHE_ENABLED, d.enabled)?,
        redis_url: get(ENV_REDIS_URL).map(Secret::new).unwrap_or(d.redis_url),
        redis_connect_timeout: ms(
            ENV_REDIS_CONNECT_TIMEOUT_MS,
            d.redis_connect_timeout,
            10,
            60_000,
        )?,
        redis_op_timeout: ms(ENV_REDIS_OP_TIMEOUT_MS, d.redis_op_timeout, 1, 60_000)?,
        exact_ttl: secs(ENV_CACHE_EXACT_TTL_SECS, d.exact_ttl, 1, 30 * 86_400)?,
        volatile_ttl: secs(ENV_CACHE_VOLATILE_TTL_SECS, d.volatile_ttl, 0, 86_400)?,
        max_entry_bytes,
        model_version,
        purge_interval: secs(ENV_CACHE_PURGE_INTERVAL_SECS, d.purge_interval, 10, 86_400)?,
        semantic_enabled: flag(ENV_SEMANTIC_ENABLED, d.semantic_enabled)?,
        semantic_required: flag(ENV_SEMANTIC_REQUIRED, d.semantic_required)?,
        semantic_threshold: threshold,
        qdrant_url: get(ENV_QDRANT_URL).unwrap_or(d.qdrant_url),
        qdrant_api_key: get(ENV_QDRANT_API_KEY).map(Secret::new),
        qdrant_collection: collection,
        qdrant_timeout: ms(ENV_QDRANT_TIMEOUT_MS, d.qdrant_timeout, 10, 60_000)?,
        embedding_model: get(ENV_EMBEDDING_MODEL).unwrap_or(d.embedding_model),
        embedding_cache_dir: get(ENV_EMBEDDING_CACHE_DIR).unwrap_or(d.embedding_cache_dir),
        embedding_threads: threads,
        embedding_allow_download: flag(ENV_EMBEDDING_ALLOW_DOWNLOAD, d.embedding_allow_download)?,
        embedding_timeout: ms(ENV_EMBEDDING_TIMEOUT_MS, d.embedding_timeout, 10, 120_000)?,
        embedding_max_concurrency: concurrency,
        health_timeout: ms(ENV_HEALTH_TIMEOUT_MS, d.health_timeout, 10, 30_000)?,
        dedup_timeout: ms(ENV_DEDUP_TIMEOUT_MS, d.dedup_timeout, 10, 600_000)?,
        dedup_max_inflight: inflight,
        dev_tenant_id: get(ENV_DEV_TENANT_ID).unwrap_or(d.dev_tenant_id),
    })
}

fn load_inference<G>(get: &G, d: InferenceConfig) -> Result<InferenceConfig, ConfigError>
where
    G: Fn(&str) -> Option<String>,
{
    let ms = |key: &'static str, default: Duration, min: u64, max: u64| {
        let v = parse_or(get, key, default.as_millis() as u64)?;
        ensure_range(key, v, min, max)?;
        Ok::<_, ConfigError>(Duration::from_millis(v))
    };
    let flag = |key: &'static str, default: bool| match get(key) {
        None => Ok(default),
        Some(raw) => parse_bool(&raw).ok_or(ConfigError::Invalid {
            key,
            value: raw,
            reason: "expected true/false".to_owned(),
        }),
    };
    let count = |key: &'static str, default: usize, min: usize, max: usize| {
        let v = parse_or(get, key, default)?;
        ensure_range(key, v, min, max)?;
        Ok::<_, ConfigError>(v)
    };

    let prefer = get(ENV_PREFER_LOCAL_UP_TO)
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or(d.prefer_local_up_to);
    if !matches!(prefer.as_str(), "low" | "medium" | "high") {
        return Err(ConfigError::Invalid {
            key: ENV_PREFER_LOCAL_UP_TO,
            value: prefer,
            reason: "expected low, medium or high".to_owned(),
        });
    }
    let max_cost = match get(ENV_MAX_COST_USD) {
        None => d.max_cost_usd_per_request,
        Some(raw) => {
            let v: f64 =
                raw.parse()
                    .map_err(|e: std::num::ParseFloatError| ConfigError::Invalid {
                        key: ENV_MAX_COST_USD,
                        value: raw.clone(),
                        reason: e.to_string(),
                    })?;
            if !v.is_finite() || v < 0.0 {
                return Err(ConfigError::Invalid {
                    key: ENV_MAX_COST_USD,
                    value: raw,
                    reason: "must be a finite number >= 0".to_owned(),
                });
            }
            Some(v)
        }
    };
    let min_ram = match get(ENV_LOCAL_MIN_FREE_RAM_MB) {
        None => d.local_min_free_ram_mb,
        Some(_) => Some(parse_or(get, ENV_LOCAL_MIN_FREE_RAM_MB, 0u64)?),
    };
    let breaker: u32 = parse_or(get, ENV_BREAKER_THRESHOLD, d.breaker_failure_threshold)?;
    ensure_range(ENV_BREAKER_THRESHOLD, breaker, 1, 1_000)?;

    Ok(InferenceConfig {
        enabled: flag(ENV_INFERENCE_ENABLED, d.enabled)?,
        models_file: get(ENV_MODELS_FILE).unwrap_or(d.models_file),
        llama_url: get(ENV_LLAMA_URL).or(d.llama_url),
        litellm_url: get(ENV_LITELLM_URL).or(d.litellm_url),
        litellm_api_key: get(ENV_LITELLM_API_KEY).map(Secret::new),
        request_timeout: ms(ENV_INFERENCE_TIMEOUT_MS, d.request_timeout, 100, 1_800_000)?,
        stream_idle_timeout: ms(
            ENV_STREAM_IDLE_TIMEOUT_MS,
            d.stream_idle_timeout,
            100,
            600_000,
        )?,
        connect_timeout: ms(
            ENV_INFERENCE_CONNECT_TIMEOUT_MS,
            d.connect_timeout,
            10,
            60_000,
        )?,
        health_timeout: ms(
            ENV_INFERENCE_HEALTH_TIMEOUT_MS,
            d.health_timeout,
            10,
            60_000,
        )?,
        health_ttl: ms(ENV_INFERENCE_HEALTH_TTL_MS, d.health_ttl, 0, 300_000)?,
        local_max_concurrent: count(ENV_LOCAL_MAX_CONCURRENT, d.local_max_concurrent, 1, 64)?,
        local_max_queue: count(ENV_LOCAL_MAX_QUEUE, d.local_max_queue, 0, 10_000)?,
        local_queue_wait: ms(ENV_LOCAL_QUEUE_WAIT_MS, d.local_queue_wait, 0, 600_000)?,
        cloud_max_concurrent: count(ENV_CLOUD_MAX_CONCURRENT, d.cloud_max_concurrent, 1, 10_000)?,
        max_attempts: count(ENV_MAX_ATTEMPTS, d.max_attempts, 1, 5)?,
        breaker_failure_threshold: breaker,
        breaker_cooldown: ms(ENV_BREAKER_COOLDOWN_MS, d.breaker_cooldown, 10, 3_600_000)?,
        tenant_cloud_allowed: flag(ENV_TENANT_CLOUD_ALLOWED, d.tenant_cloud_allowed)?,
        sensitive_to_cloud: flag(ENV_SENSITIVE_TO_CLOUD, d.sensitive_to_cloud)?,
        prefer_local_up_to: prefer,
        max_cost_usd_per_request: max_cost,
        strict_capability: flag(ENV_STRICT_CAPABILITY, d.strict_capability)?,
        local_min_free_ram_mb: min_ram,
    })
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Identifiers that end up inside cache keys / collection names.
fn ensure_token(key: &'static str, value: &str) -> Result<(), ConfigError> {
    let ok = !value.is_empty()
        && value.len() <= 64
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if ok {
        Ok(())
    } else {
        Err(ConfigError::Invalid {
            key,
            value: value.to_owned(),
            reason: "use 1-64 chars of [A-Za-z0-9._-]".to_owned(),
        })
    }
}

fn parse_or<T, G>(get: &G, key: &'static str, default: T) -> Result<T, ConfigError>
where
    T: FromStr,
    T::Err: std::fmt::Display,
    G: Fn(&str) -> Option<String>,
{
    match get(key) {
        None => Ok(default),
        Some(raw) => raw.parse::<T>().map_err(|err| ConfigError::Invalid {
            key,
            value: raw,
            reason: err.to_string(),
        }),
    }
}

fn ensure_range<T>(key: &'static str, value: T, min: T, max: T) -> Result<(), ConfigError>
where
    T: PartialOrd + std::fmt::Display + Copy,
{
    if value < min || value > max {
        return Err(ConfigError::Invalid {
            key,
            value: value.to_string(),
            reason: format!("must be between {min} and {max}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn load(pairs: &[(&str, &str)]) -> Result<AppConfig, ConfigError> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        AppConfig::from_lookup(|k| map.get(k).cloned())
    }

    #[test]
    fn empty_environment_yields_defaults() {
        assert_eq!(load(&[]).unwrap(), AppConfig::default());
    }

    #[test]
    fn overrides_are_applied() {
        let cfg = load(&[
            (ENV_HOST, "0.0.0.0"),
            (ENV_PORT, "9000"),
            (ENV_REQUEST_TIMEOUT_SECS, "5"),
            (ENV_BODY_LIMIT_BYTES, "2048"),
            (ENV_SHUTDOWN_GRACE_SECS, "0"),
            (ENV_LOG, "debug"),
            (ENV_LOG_FORMAT, "JSON"),
        ])
        .unwrap();

        assert_eq!(cfg.server.socket_addr().to_string(), "0.0.0.0:9000");
        assert_eq!(cfg.server.request_timeout, Duration::from_secs(5));
        assert_eq!(cfg.server.body_limit_bytes, 2048);
        assert_eq!(cfg.server.shutdown_grace, Duration::ZERO);
        assert_eq!(cfg.log.filter, "debug");
        assert_eq!(cfg.log.format, LogFormat::Json);
    }

    #[test]
    fn blank_values_fall_back_to_defaults() {
        let cfg = load(&[(ENV_PORT, "  "), (ENV_LOG, "")]).unwrap();
        assert_eq!(cfg, AppConfig::default());
    }

    #[test]
    fn invalid_port_is_rejected() {
        let err = load(&[(ENV_PORT, "70000")]).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid { key: ENV_PORT, .. }));
    }

    #[test]
    fn invalid_host_is_rejected() {
        assert!(load(&[(ENV_HOST, "not-an-ip")]).is_err());
    }

    #[test]
    fn zero_timeout_is_rejected() {
        let err = load(&[(ENV_REQUEST_TIMEOUT_SECS, "0")]).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::Invalid {
                key: ENV_REQUEST_TIMEOUT_SECS,
                ..
            }
        ));
    }

    #[test]
    fn oversized_body_limit_is_rejected() {
        assert!(load(&[(ENV_BODY_LIMIT_BYTES, "999999999999")]).is_err());
    }

    #[test]
    fn cache_overrides_and_validation() {
        let cfg = load(&[
            (ENV_CACHE_ENABLED, "false"),
            (ENV_SEMANTIC_THRESHOLD, "0.9"),
            (ENV_REDIS_URL, "redis://:pw@valkey:6379"),
            (ENV_QDRANT_API_KEY, "secret-key"),
            (ENV_CACHE_EXACT_TTL_SECS, "60"),
        ])
        .unwrap();
        assert!(!cfg.cache.enabled);
        assert!((cfg.cache.semantic_threshold - 0.9).abs() < f32::EPSILON);
        assert_eq!(cfg.cache.exact_ttl, Duration::from_secs(60));
        // Secrets never leak through Debug.
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("pw@") && !dbg.contains("secret-key"));

        assert!(load(&[(ENV_SEMANTIC_THRESHOLD, "1.5")]).is_err());
        assert!(load(&[(ENV_SEMANTIC_THRESHOLD, "0")]).is_err());
        assert!(load(&[(ENV_CACHE_ENABLED, "maybe")]).is_err());
        assert!(load(&[(ENV_QDRANT_COLLECTION, "bad name!")]).is_err());
        assert!(load(&[(ENV_CACHE_MODEL_VERSION, "a:b")]).is_err());
    }

    #[test]
    fn unknown_log_format_is_rejected() {
        assert!(load(&[(ENV_LOG_FORMAT, "xml")]).is_err());
    }

    #[test]
    fn inference_defaults_off_and_overrides_validate() {
        let d = load(&[]).unwrap();
        assert!(!d.inference.enabled && d.inference.litellm_api_key.is_none());
        let c = load(&[
            (ENV_INFERENCE_ENABLED, "true"),
            (ENV_LLAMA_URL, "http://llama:8080"),
            (ENV_LITELLM_API_KEY, "sk-secret"),
            (ENV_MAX_COST_USD, "0.01"),
            (ENV_PREFER_LOCAL_UP_TO, "HIGH"),
        ])
        .unwrap();
        assert!(c.inference.enabled);
        assert_eq!(c.inference.max_cost_usd_per_request, Some(0.01));
        assert_eq!(c.inference.prefer_local_up_to, "high");
        assert!(
            !format!("{:?}", c.inference).contains("sk-secret"),
            "secret must be redacted"
        );
        assert!(load(&[(ENV_PREFER_LOCAL_UP_TO, "extreme")]).is_err());
        assert!(load(&[(ENV_MAX_COST_USD, "-1")]).is_err());
        assert!(load(&[(ENV_MAX_ATTEMPTS, "0")]).is_err());
    }
}
