//! Construction of the cache subsystem from configuration.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rift_cache_engine::CacheEngine;
use rift_common::{AppConfig, InferenceConfig, Secret};
use rift_embedding_engine::{
    Embedder, EmbeddingModelKind, EmbeddingService, EmbeddingServiceConfig, FastEmbedConfig,
    FastEmbedder,
};

use rift_inference_adapter::{BackendKind, InferenceBackend, OpenAiBackend, OpenAiConfig};
use rift_routing_engine::ModelRegistry;

use crate::app::AppState;
use crate::inference::InferenceHub;

/// Build application state. Must run inside a Tokio runtime (spawns the
/// embedding loader and cache maintenance tasks). Connections to Redis and
/// Qdrant are lazy, so startup does not fail when they are down: readiness
/// reports it and the cache fails open.
pub fn build_state(config: AppConfig) -> Result<AppState, String> {
    let hub = if config.inference.enabled {
        Some(build_hub(&config.inference)?)
    } else {
        tracing::warn!(
            "inference disabled (RIFT_INFERENCE_ENABLED=false): cache misses return 501"
        );
        None
    };
    let state = build_cache_state(config)?;
    Ok(match hub {
        Some(hub) => state.with_hub(hub),
        None => state,
    })
}

/// Registry + backend clients. Connections are lazy: unreachable runtimes
/// show up in readiness/availability instead of failing startup.
fn build_hub(cfg: &InferenceConfig) -> Result<Arc<InferenceHub>, String> {
    let text = std::fs::read_to_string(&cfg.models_file)
        .map_err(|e| format!("cannot read model registry `{}`: {e}", cfg.models_file))?;
    let registry = ModelRegistry::from_json(&text).map_err(|e| e.to_string())?;
    let mk = |id: &str, url: &str, kind: BackendKind, key: Option<Secret>| {
        OpenAiBackend::new(OpenAiConfig {
            id: id.to_owned(),
            base_url: url.to_owned(),
            api_key: key,
            kind,
            timeout: cfg.request_timeout,
            stream_idle_timeout: cfg.stream_idle_timeout,
            connect_timeout: cfg.connect_timeout,
            health_timeout: cfg.health_timeout,
        })
        .map(|b| Arc::new(b) as Arc<dyn InferenceBackend>)
        .map_err(|e| e.to_string())
    };
    let mut backends: HashMap<String, Arc<dyn InferenceBackend>> = HashMap::new();
    if let Some(url) = &cfg.llama_url {
        backends.insert(
            "llama".into(),
            mk("llama", url, BackendKind::LlamaCpp, None)?,
        );
    }
    if let Some(url) = &cfg.litellm_url {
        backends.insert(
            "litellm".into(),
            mk(
                "litellm",
                url,
                BackendKind::LiteLlm,
                cfg.litellm_api_key.clone(),
            )?,
        );
    }
    tracing::info!(
        models = registry.models().len(),
        backends = ?backends.keys().collect::<Vec<_>>(),
        "inference hub configured"
    );
    Ok(Arc::new(InferenceHub::new(cfg, registry, backends)))
}

fn build_cache_state(config: AppConfig) -> Result<AppState, String> {
    if !config.cache.enabled {
        tracing::warn!("cache subsystem disabled by configuration");
        return Ok(AppState::new(config));
    }
    let cc = &config.cache;
    let model: EmbeddingModelKind = cc.embedding_model.parse()?;

    let embeddings = if cc.semantic_enabled {
        let fe = FastEmbedConfig {
            allow_download: cc.embedding_allow_download,
            intra_threads: cc.embedding_threads,
            ..FastEmbedConfig::new(model, PathBuf::from(&cc.embedding_cache_dir))
        };
        EmbeddingService::load_in_background(
            EmbeddingServiceConfig {
                timeout: cc.embedding_timeout,
                max_concurrency: cc.embedding_max_concurrency,
                ..EmbeddingServiceConfig::default()
            },
            move || FastEmbedder::load(&fe).map(|e| Arc::new(e) as Arc<dyn Embedder>),
        )
    } else {
        EmbeddingService::disabled()
    };

    let cache = Arc::new(
        CacheEngine::from_config(cc, embeddings, model.dimension()).map_err(|e| e.to_string())?,
    );
    spawn_maintenance(Arc::clone(&cache), cc.purge_interval);
    Ok(AppState::with_cache(config, cache))
}

/// Idempotent schema initialization (retried until it succeeds) and periodic
/// removal of expired vectors.
fn spawn_maintenance(cache: Arc<CacheEngine>, purge_interval: Duration) {
    tokio::spawn(async move {
        let mut delay = Duration::from_secs(1);
        loop {
            match cache.initialize().await {
                Ok(()) => break,
                Err(err) => {
                    tracing::warn!(error = %err, retry_in = ?delay, "cache initialization pending");
                    tokio::time::sleep(delay).await;
                    delay = (delay * 2).min(Duration::from_secs(30));
                }
            }
        }
        let mut tick = tokio::time::interval(purge_interval);
        loop {
            tick.tick().await;
            if let Err(err) = cache.purge_expired().await {
                tracing::warn!(error = %err, "expired cache purge failed");
            }
        }
    });
}
