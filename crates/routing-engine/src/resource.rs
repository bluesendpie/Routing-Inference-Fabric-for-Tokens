//! Resource snapshot and a real (Linux `/proc`) host probe. Anything that
//! cannot be measured is `None` — never simulated.

use std::sync::Mutex;

use serde::Serialize;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ResourceSnapshot {
    pub local_inflight: usize,
    pub local_queued: usize,
    pub local_max_concurrent: usize,
    pub ram_available_mb: Option<u64>,
    pub ram_total_mb: Option<u64>,
    pub cpu_percent: Option<f32>,
    /// GPU figures need NVML/nvidia-smi, which the gateway container does not
    /// have; they stay `None` unless a future collector provides them.
    pub vram_free_mb: Option<u64>,
    pub gpu_percent: Option<f32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HostSample {
    pub ram_available_mb: Option<u64>,
    pub ram_total_mb: Option<u64>,
    pub cpu_percent: Option<f32>,
}

#[derive(Debug, Default)]
pub struct HostProbe {
    prev_cpu: Mutex<Option<(u64, u64)>>, // (busy, total)
}

impl HostProbe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads `/proc/meminfo` and `/proc/stat`; all `None` off Linux.
    pub fn sample(&self) -> HostSample {
        let mem = std::fs::read_to_string("/proc/meminfo").ok();
        let (avail, total) = mem.as_deref().map_or((None, None), parse_meminfo);
        let cpu = std::fs::read_to_string("/proc/stat")
            .ok()
            .and_then(|s| parse_cpu_line(&s))
            .and_then(|now| {
                let mut prev = self.prev_cpu.lock().ok()?;
                let out = prev.and_then(|p| cpu_percent(p, now));
                *prev = Some(now);
                out
            });
        HostSample {
            ram_available_mb: avail,
            ram_total_mb: total,
            cpu_percent: cpu,
        }
    }
}

/// Returns `(MemAvailable MB, MemTotal MB)`.
pub fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let kb = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|n| n.parse::<u64>().ok())
            .map(|k| k / 1024)
    };
    (kb("MemAvailable:"), kb("MemTotal:"))
}

/// Aggregate `cpu` line → `(busy, total)` jiffies.
pub fn parse_cpu_line(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().next()?;
    let mut it = line.split_whitespace();
    if it.next()? != "cpu" {
        return None;
    }
    let v: Vec<u64> = it.filter_map(|x| x.parse().ok()).collect();
    if v.len() < 4 {
        return None;
    }
    let total: u64 = v.iter().take(8).sum();
    let idle = v[3] + v.get(4).copied().unwrap_or(0);
    Some((total.saturating_sub(idle), total))
}

fn cpu_percent(prev: (u64, u64), now: (u64, u64)) -> Option<f32> {
    let dt = now.1.checked_sub(prev.1)?;
    if dt == 0 {
        return None;
    }
    let db = now.0.saturating_sub(prev.0);
    Some((db as f32 / dt as f32 * 100.0).clamp(0.0, 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_meminfo() {
        let t = "MemTotal:       16384000 kB\nMemFree: 1 kB\nMemAvailable:    8192000 kB\n";
        assert_eq!(parse_meminfo(t), (Some(8000), Some(16000)));
        assert_eq!(parse_meminfo("garbage"), (None, None));
    }

    #[test]
    fn computes_cpu_percent_from_two_samples() {
        let a = parse_cpu_line("cpu  100 0 100 800 0 0 0 0\n").unwrap();
        let b = parse_cpu_line("cpu  150 0 150 900 0 0 0 0\n").unwrap();
        // delta total = 200, delta idle = 100 -> 50% busy
        assert!((cpu_percent(a, b).unwrap() - 50.0).abs() < 1e-3);
        assert!(parse_cpu_line("intr 1 2 3").is_none());
        assert!(cpu_percent(b, b).is_none());
    }
}
