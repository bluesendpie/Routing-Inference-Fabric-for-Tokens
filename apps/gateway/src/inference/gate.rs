//! Bounded concurrency with a bounded wait queue. Prevents overloading a
//! runtime: at most `max_concurrent` run, at most `max_queue` wait, each for
//! at most `wait`; anything beyond is rejected immediately.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[derive(Debug)]
pub struct Gate {
    sem: Arc<Semaphore>,
    inflight: AtomicUsize,
    waiting: AtomicUsize,
    max_concurrent: usize,
    max_queue: usize,
    wait: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateError {
    QueueFull,
    WaitTimeout,
}

#[derive(Debug)]
pub struct Permit {
    _permit: OwnedSemaphorePermit,
    gate: Arc<Gate>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.gate.inflight.fetch_sub(1, Ordering::SeqCst);
    }
}

struct WaitGuard<'a>(&'a AtomicUsize);
impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Gate {
    pub fn new(max_concurrent: usize, max_queue: usize, wait: Duration) -> Arc<Self> {
        Arc::new(Self {
            sem: Arc::new(Semaphore::new(max_concurrent.max(1))),
            inflight: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            max_concurrent: max_concurrent.max(1),
            max_queue,
            wait,
        })
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::SeqCst)
    }

    pub fn queued(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }

    pub fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    pub async fn acquire(self: &Arc<Self>) -> Result<Permit, GateError> {
        if let Ok(p) = Arc::clone(&self.sem).try_acquire_owned() {
            self.inflight.fetch_add(1, Ordering::SeqCst);
            return Ok(Permit {
                _permit: p,
                gate: Arc::clone(self),
            });
        }
        // Reserve a queue slot atomically.
        let prev = self.waiting.fetch_add(1, Ordering::SeqCst);
        let _guard = WaitGuard(&self.waiting);
        if prev >= self.max_queue {
            return Err(GateError::QueueFull);
        }
        match tokio::time::timeout(self.wait, Arc::clone(&self.sem).acquire_owned()).await {
            Ok(Ok(p)) => {
                self.inflight.fetch_add(1, Ordering::SeqCst);
                Ok(Permit {
                    _permit: p,
                    gate: Arc::clone(self),
                })
            }
            _ => Err(GateError::WaitTimeout),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn limits_concurrency_and_queue() {
        let g = Gate::new(1, 1, Duration::from_millis(80));
        let p1 = g.acquire().await.unwrap();
        assert_eq!(g.inflight(), 1);

        let g2 = Arc::clone(&g);
        let waiter = tokio::spawn(async move { g2.acquire().await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(g.queued(), 1);
        // Queue (size 1) is occupied: next caller is rejected immediately.
        assert_eq!(g.acquire().await.unwrap_err(), GateError::QueueFull);

        drop(p1);
        assert!(waiter.await.unwrap().is_ok());
        assert_eq!(g.queued(), 0);
    }

    #[tokio::test]
    async fn queued_caller_times_out() {
        let g = Gate::new(1, 4, Duration::from_millis(30));
        let _p = g.acquire().await.unwrap();
        assert_eq!(g.acquire().await.unwrap_err(), GateError::WaitTimeout);
        assert_eq!(g.queued(), 0);
    }

    #[tokio::test]
    async fn permit_drop_releases_slot() {
        let g = Gate::new(1, 0, Duration::from_millis(10));
        drop(g.acquire().await.unwrap());
        assert_eq!(g.inflight(), 0);
        assert!(g.acquire().await.is_ok());
    }
}
