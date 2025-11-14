//! Per-backend circuit breaker: `closed` → (N consecutive failures) → `open`
//! → (cooldown) → `half_open` (one probe) → `closed` on success / `open` on failure.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug)]
struct Inner {
    failures: u32,
    open_until: Option<Instant>,
    probe_in_flight: bool,
}

#[derive(Debug)]
pub struct Breaker {
    threshold: u32,
    cooldown: Duration,
    inner: Mutex<Inner>,
}

impl Breaker {
    pub fn new(threshold: u32, cooldown: Duration) -> Self {
        Self {
            threshold: threshold.max(1),
            cooldown,
            inner: Mutex::new(Inner {
                failures: 0,
                open_until: None,
                probe_in_flight: false,
            }),
        }
    }

    pub fn state_at(&self, now: Instant) -> BreakerState {
        let g = self.inner.lock().expect("breaker lock");
        match g.open_until {
            None => BreakerState::Closed,
            Some(t) if now < t => BreakerState::Open,
            Some(_) => BreakerState::HalfOpen,
        }
    }

    pub fn state(&self) -> BreakerState {
        self.state_at(Instant::now())
    }

    /// Whether a request may be attempted now. In half-open state only a
    /// single probe is admitted.
    pub fn allow_at(&self, now: Instant) -> bool {
        let mut g = self.inner.lock().expect("breaker lock");
        match g.open_until {
            None => true,
            Some(t) if now < t => false,
            Some(_) => {
                if g.probe_in_flight {
                    false
                } else {
                    g.probe_in_flight = true;
                    true
                }
            }
        }
    }

    pub fn allow(&self) -> bool {
        self.allow_at(Instant::now())
    }

    /// Read-only check used for routing (does not consume the half-open probe).
    pub fn would_allow_at(&self, now: Instant) -> bool {
        let g = self.inner.lock().expect("breaker lock");
        match g.open_until {
            None => true,
            Some(t) if now < t => false,
            Some(_) => !g.probe_in_flight,
        }
    }

    pub fn would_allow(&self) -> bool {
        self.would_allow_at(Instant::now())
    }

    pub fn record_success(&self) {
        let mut g = self.inner.lock().expect("breaker lock");
        g.failures = 0;
        g.open_until = None;
        g.probe_in_flight = false;
    }

    pub fn record_failure_at(&self, now: Instant) {
        let mut g = self.inner.lock().expect("breaker lock");
        g.failures = g.failures.saturating_add(1);
        let was_probe = g.probe_in_flight;
        g.probe_in_flight = false;
        if was_probe || g.failures >= self.threshold {
            g.open_until = Some(now + self.cooldown);
        }
    }

    pub fn record_failure(&self) {
        self.record_failure_at(Instant::now());
    }

    /// Release an admitted probe that ended without a verdict (e.g. cancelled).
    pub fn release_probe(&self) {
        self.inner.lock().expect("breaker lock").probe_in_flight = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_after_threshold_and_recovers_via_single_probe() {
        let b = Breaker::new(2, Duration::from_secs(10));
        let t0 = Instant::now();
        assert!(b.allow_at(t0));
        b.record_failure_at(t0);
        assert_eq!(b.state_at(t0), BreakerState::Closed);
        b.record_failure_at(t0);
        assert_eq!(b.state_at(t0), BreakerState::Open);
        assert!(!b.allow_at(t0 + Duration::from_secs(1)));
        assert!(!b.would_allow_at(t0 + Duration::from_secs(1)));

        let later = t0 + Duration::from_secs(11);
        assert_eq!(b.state_at(later), BreakerState::HalfOpen);
        assert!(b.would_allow_at(later));
        assert!(b.allow_at(later), "one probe admitted");
        assert!(!b.allow_at(later), "second concurrent probe denied");
        b.record_success();
        assert_eq!(b.state_at(later), BreakerState::Closed);
        assert!(b.allow_at(later));
    }

    #[test]
    fn failed_probe_reopens() {
        let b = Breaker::new(1, Duration::from_secs(5));
        let t0 = Instant::now();
        b.record_failure_at(t0);
        let later = t0 + Duration::from_secs(6);
        assert!(b.allow_at(later));
        b.record_failure_at(later);
        assert_eq!(b.state_at(later), BreakerState::Open);
    }

    #[test]
    fn success_resets_failure_count() {
        let b = Breaker::new(3, Duration::from_secs(5));
        let t0 = Instant::now();
        b.record_failure_at(t0);
        b.record_failure_at(t0);
        b.record_success();
        b.record_failure_at(t0);
        assert_eq!(b.state_at(t0), BreakerState::Closed);
    }
}
