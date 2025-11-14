//! Single-flight request coalescing.
//!
//! Concurrent callers with the same key share one execution: the first
//! becomes the leader, the rest wait for its result. In-process only: RIFT
//! runs one gateway instance today. The keyed `run` interface is what a
//! distributed (Redis-lock based) implementation would also expose.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::broadcast;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FlightError {
    #[error("timed out waiting for the shared request")]
    Timeout,
    /// The leader was cancelled or timed out before producing a result.
    #[error("shared request was abandoned")]
    Abandoned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightRole {
    Leader,
    Follower,
    /// Too many keys in flight: executed without coalescing.
    Bypass,
}

#[derive(Debug)]
pub struct SingleFlight<V: Clone> {
    inflight: Mutex<HashMap<String, broadcast::Sender<V>>>,
    max_inflight: usize,
}

/// Removes the leader's entry if it never completed (cancel/timeout/panic),
/// which closes the channel and wakes followers with `Abandoned`.
struct LeaderGuard<'a, V: Clone> {
    map: &'a Mutex<HashMap<String, broadcast::Sender<V>>>,
    key: Option<String>,
}

impl<V: Clone> LeaderGuard<'_, V> {
    fn complete(mut self) -> Option<broadcast::Sender<V>> {
        let key = self.key.take()?;
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key)
    }
}

impl<V: Clone> Drop for LeaderGuard<'_, V> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            self.map
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
        }
    }
}

enum Join<V> {
    Lead,
    Follow(broadcast::Receiver<V>),
    Bypass,
}

impl<V: Clone> SingleFlight<V> {
    pub fn new(max_inflight: usize) -> Self {
        Self {
            inflight: Mutex::new(HashMap::new()),
            max_inflight: max_inflight.max(1),
        }
    }

    /// Keys currently in flight (0 after all calls finish: no leaks).
    pub fn inflight(&self) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Run `work` once per key among concurrent callers. Errors are part of
    /// `V` (e.g. `Result<T, E>`) and are propagated to every waiter.
    pub async fn run<F, Fut>(
        &self,
        key: &str,
        timeout: Duration,
        work: F,
    ) -> Result<(V, FlightRole), FlightError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = V>,
    {
        let join = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tx) = map.get(key) {
                Join::Follow(tx.subscribe())
            } else if map.len() >= self.max_inflight {
                Join::Bypass
            } else {
                let (tx, _) = broadcast::channel(1);
                map.insert(key.to_owned(), tx);
                Join::Lead
            }
        };
        match join {
            Join::Lead => {
                let guard = LeaderGuard {
                    map: &self.inflight,
                    key: Some(key.to_owned()),
                };
                let value = tokio::time::timeout(timeout, work())
                    .await
                    .map_err(|_| FlightError::Timeout)?;
                if let Some(tx) = guard.complete() {
                    // No receivers is fine (nobody joined).
                    let _ = tx.send(value.clone());
                }
                Ok((value, FlightRole::Leader))
            }
            Join::Follow(mut rx) => match tokio::time::timeout(timeout, rx.recv()).await {
                Ok(Ok(v)) => Ok((v, FlightRole::Follower)),
                Ok(Err(_)) => Err(FlightError::Abandoned),
                Err(_) => Err(FlightError::Timeout),
            },
            Join::Bypass => tokio::time::timeout(timeout, work())
                .await
                .map(|v| (v, FlightRole::Bypass))
                .map_err(|_| FlightError::Timeout),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_callers_share_one_execution() {
        let sf = Arc::new(SingleFlight::<Result<u32, String>>::new(16));
        let runs = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<_> = (0..20)
            .map(|_| {
                let (sf, runs) = (sf.clone(), runs.clone());
                tokio::spawn(async move {
                    sf.run("k", Duration::from_secs(5), || async {
                        runs.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        Ok(7)
                    })
                    .await
                })
            })
            .collect();
        let mut leaders = 0;
        for t in tasks {
            let (v, role) = t.await.unwrap().unwrap();
            assert_eq!(v, Ok(7));
            leaders += usize::from(role == FlightRole::Leader);
        }
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!(leaders, 1);
        assert_eq!(sf.inflight(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn errors_propagate_and_distinct_keys_do_not_coalesce() {
        let sf = Arc::new(SingleFlight::<Result<u32, String>>::new(16));
        let runs = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<_> = (0..6)
            .map(|i| {
                let (sf, runs) = (sf.clone(), runs.clone());
                tokio::spawn(async move {
                    let key = format!("tenant{}:same-request", i % 2);
                    sf.run(&key, Duration::from_secs(5), || async {
                        runs.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        Err::<u32, _>("upstream failed".to_owned())
                    })
                    .await
                })
            })
            .collect();
        for t in tasks {
            let (v, _) = t.await.unwrap().unwrap();
            assert_eq!(v, Err("upstream failed".to_owned()));
        }
        assert_eq!(
            runs.load(Ordering::SeqCst),
            2,
            "one execution per tenant key"
        );
        assert_eq!(sf.inflight(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn leader_timeout_abandons_followers_and_cleans_up() {
        let sf = Arc::new(SingleFlight::<u32>::new(16));
        let leader = {
            let sf = sf.clone();
            tokio::spawn(async move {
                sf.run("k", Duration::from_millis(50), || async {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    1
                })
                .await
            })
        };
        tokio::time::sleep(Duration::from_millis(10)).await;
        let follower = sf.run("k", Duration::from_secs(5), || async { 2 }).await;
        assert_eq!(leader.await.unwrap(), Err(FlightError::Timeout));
        assert_eq!(follower, Err(FlightError::Abandoned));
        assert_eq!(sf.inflight(), 0);
        // Key is reusable afterwards.
        let (v, role) = sf
            .run("k", Duration::from_secs(1), || async { 3 })
            .await
            .unwrap();
        assert_eq!((v, role), (3, FlightRole::Leader));
    }

    #[tokio::test]
    async fn bounded_inflight_falls_back_to_bypass() {
        let sf = Arc::new(SingleFlight::<u32>::new(1));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let holder = {
            let sf = sf.clone();
            tokio::spawn(async move {
                sf.run("a", Duration::from_secs(5), || async {
                    let _ = rx.await;
                    1
                })
                .await
            })
        };
        tokio::task::yield_now().await;
        while sf.inflight() == 0 {
            tokio::task::yield_now().await;
        }
        let (v, role) = sf
            .run("b", Duration::from_secs(1), || async { 2 })
            .await
            .unwrap();
        assert_eq!((v, role), (2, FlightRole::Bypass));
        tx.send(()).unwrap();
        assert_eq!(holder.await.unwrap().unwrap().0, 1);
    }
}
