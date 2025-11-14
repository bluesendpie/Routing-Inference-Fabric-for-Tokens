//! Async façade over a blocking [`Embedder`].

use std::sync::{Arc, RwLock};
use std::time::Duration;

use rift_common::api::DependencyStatus;
use tokio::sync::Semaphore;

use crate::{Embedder, EmbeddingError};

#[derive(Debug, Clone)]
pub struct EmbeddingServiceConfig {
    /// Deadline for one `embed` call, including the wait for a permit.
    pub timeout: Duration,
    /// Maximum concurrent inference calls on the blocking pool.
    pub max_concurrency: usize,
    /// Maximum texts per call.
    pub max_batch: usize,
}

impl Default for EmbeddingServiceConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(5),
            max_concurrency: 2,
            max_batch: 64,
        }
    }
}

#[derive(Debug)]
enum State {
    Disabled,
    Loading,
    Ready(Arc<dyn Embedder>),
    Failed(String),
}

#[derive(Debug)]
struct Inner {
    state: RwLock<State>,
    permits: Arc<Semaphore>,
    cfg: EmbeddingServiceConfig,
}

/// Cheap to clone; all clones share the loaded model.
#[derive(Debug, Clone)]
pub struct EmbeddingService {
    inner: Arc<Inner>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingHealth {
    pub status: DependencyStatus,
    pub detail: String,
    pub model_id: Option<String>,
    pub dimension: Option<usize>,
}

impl EmbeddingService {
    fn with_state(state: State, cfg: EmbeddingServiceConfig) -> Self {
        let permits = Arc::new(Semaphore::new(cfg.max_concurrency.max(1)));
        Self {
            inner: Arc::new(Inner {
                state: RwLock::new(state),
                permits,
                cfg,
            }),
        }
    }

    pub fn disabled() -> Self {
        Self::with_state(State::Disabled, EmbeddingServiceConfig::default())
    }

    pub fn ready(embedder: Arc<dyn Embedder>, cfg: EmbeddingServiceConfig) -> Self {
        Self::with_state(State::Ready(embedder), cfg)
    }

    /// Start loading on the blocking pool; the service reports `unavailable`
    /// (detail `loading`) until the loader finishes. Must be called inside a
    /// Tokio runtime.
    pub fn load_in_background<F>(cfg: EmbeddingServiceConfig, loader: F) -> Self
    where
        F: FnOnce() -> Result<Arc<dyn Embedder>, EmbeddingError> + Send + 'static,
    {
        let service = Self::with_state(State::Loading, cfg);
        let handle = service.clone();
        tokio::task::spawn_blocking(move || {
            let next = match loader() {
                Ok(embedder) => {
                    tracing::info!(
                        model = embedder.model_id(),
                        dimension = embedder.dimension(),
                        "embedding model loaded"
                    );
                    State::Ready(embedder)
                }
                Err(err) => {
                    tracing::error!(error = %err, "embedding model failed to load");
                    State::Failed(err.to_string())
                }
            };
            *handle
                .inner
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner()) = next;
        });
        service
    }

    fn current(&self) -> Result<Arc<dyn Embedder>, EmbeddingError> {
        match &*self.inner.state.read().unwrap_or_else(|e| e.into_inner()) {
            State::Ready(e) => Ok(Arc::clone(e)),
            State::Loading => Err(EmbeddingError::Unavailable("model is loading".into())),
            State::Disabled => Err(EmbeddingError::Unavailable("embedding is disabled".into())),
            State::Failed(msg) => Err(EmbeddingError::Unavailable(msg.clone())),
        }
    }

    pub fn dimension(&self) -> Option<usize> {
        self.current().ok().map(|e| e.dimension())
    }

    pub fn model_id(&self) -> Option<String> {
        self.current().ok().map(|e| e.model_id().to_owned())
    }

    /// Embed texts without blocking Tokio worker threads.
    pub async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() > self.inner.cfg.max_batch {
            return Err(EmbeddingError::InvalidInput(format!(
                "batch of {} exceeds limit {}",
                texts.len(),
                self.inner.cfg.max_batch
            )));
        }
        let embedder = self.current()?;
        let expected_len = texts.len();
        let dim = embedder.dimension();
        let permits = Arc::clone(&self.inner.permits);

        let work = async move {
            let permit = permits
                .acquire_owned()
                .await
                .map_err(|_| EmbeddingError::Unavailable("embedding service closed".into()))?;
            tokio::task::spawn_blocking(move || {
                // Permit is held until the blocking work really ends, even if
                // the caller timed out, so concurrency stays bounded.
                let _permit = permit;
                embedder.embed(&texts)
            })
            .await
            .map_err(|e| EmbeddingError::Inference(format!("embedding task failed: {e}")))?
        };
        let vectors = tokio::time::timeout(self.inner.cfg.timeout, work)
            .await
            .map_err(|_| EmbeddingError::Timeout)??;

        if vectors.len() != expected_len {
            return Err(EmbeddingError::Inference(format!(
                "expected {expected_len} vectors, got {}",
                vectors.len()
            )));
        }
        if let Some(bad) = vectors.iter().find(|v| v.len() != dim) {
            return Err(EmbeddingError::Dimension {
                expected: dim,
                actual: bad.len(),
            });
        }
        Ok(vectors)
    }

    pub fn health(&self) -> EmbeddingHealth {
        match &*self.inner.state.read().unwrap_or_else(|e| e.into_inner()) {
            State::Ready(e) => EmbeddingHealth {
                status: DependencyStatus::Healthy,
                detail: format!("{} ({} dims)", e.model_id(), e.dimension()),
                model_id: Some(e.model_id().to_owned()),
                dimension: Some(e.dimension()),
            },
            State::Loading => EmbeddingHealth {
                status: DependencyStatus::Unavailable,
                detail: "model is loading".into(),
                model_id: None,
                dimension: None,
            },
            State::Disabled => EmbeddingHealth {
                status: DependencyStatus::Disabled,
                detail: "semantic cache disabled".into(),
                model_id: None,
                dimension: None,
            },
            State::Failed(msg) => EmbeddingHealth {
                status: DependencyStatus::Unavailable,
                detail: msg.clone(),
                model_id: None,
                dimension: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Fake {
        dim: usize,
        delay: Duration,
        active: AtomicUsize,
        max_seen: AtomicUsize,
        wrong_dim: bool,
    }

    impl Fake {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                delay: Duration::ZERO,
                active: AtomicUsize::new(0),
                max_seen: AtomicUsize::new(0),
                wrong_dim: false,
            }
        }
    }

    impl Embedder for Fake {
        fn model_id(&self) -> &str {
            "fake"
        }
        fn dimension(&self) -> usize {
            self.dim
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_seen.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            self.active.fetch_sub(1, Ordering::SeqCst);
            let d = if self.wrong_dim {
                self.dim + 1
            } else {
                self.dim
            };
            Ok(texts.iter().map(|_| vec![1.0; d]).collect())
        }
    }

    #[tokio::test]
    async fn disabled_service_is_not_healthy() {
        let s = EmbeddingService::disabled();
        assert_eq!(s.health().status, DependencyStatus::Disabled);
        assert!(matches!(
            s.embed(vec!["x".into()]).await,
            Err(EmbeddingError::Unavailable(_))
        ));
    }

    #[tokio::test]
    async fn background_load_transitions_to_ready_or_failed() {
        let ok = EmbeddingService::load_in_background(Default::default(), || {
            Ok(Arc::new(Fake::new(4)) as Arc<dyn Embedder>)
        });
        let failed = EmbeddingService::load_in_background(Default::default(), || {
            Err(EmbeddingError::Load("missing file".into()))
        });
        for _ in 0..200 {
            if ok.health().status == DependencyStatus::Healthy
                && failed.health().detail.contains("missing")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(ok.health().status, DependencyStatus::Healthy);
        assert_eq!(ok.dimension(), Some(4));
        assert_eq!(failed.health().status, DependencyStatus::Unavailable);
        assert_eq!(
            ok.embed(vec!["a".into(), "b".into()]).await.unwrap().len(),
            2
        );
    }

    #[tokio::test]
    async fn dimension_mismatch_is_detected() {
        let mut fake = Fake::new(4);
        fake.wrong_dim = true;
        let s = EmbeddingService::ready(Arc::new(fake), Default::default());
        assert!(matches!(
            s.embed(vec!["x".into()]).await,
            Err(EmbeddingError::Dimension {
                expected: 4,
                actual: 5
            })
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrency_is_bounded_and_timeouts_fire() {
        let mut fake = Fake::new(2);
        fake.delay = Duration::from_millis(30);
        let fake = Arc::new(fake);
        let cfg = EmbeddingServiceConfig {
            timeout: Duration::from_secs(5),
            max_concurrency: 1,
            max_batch: 4,
        };
        let s = EmbeddingService::ready(fake.clone(), cfg);
        let tasks: Vec<_> = (0..4)
            .map(|_| {
                let s = s.clone();
                tokio::spawn(async move { s.embed(vec!["x".into()]).await })
            })
            .collect();
        for t in tasks {
            t.await.unwrap().unwrap();
        }
        assert_eq!(fake.max_seen.load(Ordering::SeqCst), 1);

        let slow = EmbeddingService::ready(
            fake,
            EmbeddingServiceConfig {
                timeout: Duration::from_millis(5),
                max_concurrency: 1,
                max_batch: 4,
            },
        );
        assert_eq!(
            slow.embed(vec!["x".into()]).await,
            Err(EmbeddingError::Timeout)
        );
        assert!(matches!(
            slow.embed(vec!["x".into(); 5]).await,
            Err(EmbeddingError::InvalidInput(_))
        ));
    }
}
