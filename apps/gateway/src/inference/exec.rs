//! Execution of a routing decision: bounded concurrency, circuit breakers,
//! bounded fallback chain, timeouts, streaming with pre-first-token fallback.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures_util::{Stream, StreamExt};
use rift_common::api::ChatCompletionRequest;
use rift_inference_adapter::{
    EventStream, InferenceError, InferenceOutput, InferenceRequest, StreamEvent, estimate_tokens,
};
use rift_routing_engine::{
    CostEstimate, CostRecord, Location, ModelSpec, ReasonCode, RouteChoice, RoutingDecision,
    TokenSource, actual_cost,
};
use serde::Serialize;

use super::{Breaker, InferenceHub, Permit, Stats};

/// One attempt in the fallback chain (for transparency/telemetry).
#[derive(Debug, Clone, Serialize)]
pub struct Attempt {
    pub model: String,
    /// `ok` or a stable reason/error code (`inference_timeout`, `circuit_open`, ...).
    pub outcome: String,
    pub ms: u64,
}

#[derive(Debug, Clone)]
pub struct Executed {
    pub model_id: String,
    pub provider: String,
    pub location: Location,
    pub upstream_model: String,
    pub reason: ReasonCode,
    pub fallback_used: bool,
    pub attempts: Vec<Attempt>,
    pub estimate: CostEstimate,
}

#[derive(Debug)]
pub struct Completed {
    pub meta: Executed,
    pub output: InferenceOutput,
    pub latency_ms: u64,
    pub cost: CostRecord,
}

#[derive(Debug)]
pub struct ExecFailure {
    pub attempts: Vec<Attempt>,
    pub error: InferenceError,
}

/// Streaming result handle. Dropping it before completion cancels the
/// upstream request and releases the concurrency slot.
pub struct HubStream {
    first: Option<Result<StreamEvent, InferenceError>>,
    inner: EventStream,
    _permit: Permit,
    breaker: Arc<Breaker>,
    stats: Arc<Stats>,
    finished: bool,
}

impl std::fmt::Debug for HubStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubStream")
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl Stream for HubStream {
    type Item = Result<StreamEvent, InferenceError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        let item = match self.first.take() {
            Some(first) => Poll::Ready(Some(first)),
            None => self.inner.poll_next_unpin(cx),
        };
        if let Poll::Ready(ev) = &item {
            match ev {
                Some(Ok(StreamEvent::Done { .. })) => {
                    self.finished = true;
                    self.breaker.record_success();
                }
                Some(Err(e)) => {
                    self.finished = true;
                    if e.counts_against_backend() {
                        self.breaker.record_failure();
                    } else {
                        self.breaker.release_probe();
                    }
                    self.stats.failures.fetch_add(1, Ordering::Relaxed);
                }
                None => {
                    self.finished = true;
                    self.breaker.release_probe();
                }
                _ => {}
            }
        }
        item
    }
}

impl Drop for HubStream {
    fn drop(&mut self) {
        if !self.finished {
            // Client went away mid-stream: upstream connection closes with `inner`.
            self.breaker.release_probe();
            self.stats.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Debug)]
pub struct StartedStream {
    pub meta: Executed,
    pub ttft_ms: u64,
    pub stream: HubStream,
}

impl InferenceHub {
    fn chain<'a>(&self, d: &'a RoutingDecision) -> impl Iterator<Item = &'a RouteChoice> + use<'a> {
        let n = self.cfg.max_attempts.max(1);
        std::iter::once(&d.primary)
            .chain(d.fallbacks.iter())
            .take(n)
    }

    fn upstream_request(spec: &ModelSpec, req: &ChatCompletionRequest) -> InferenceRequest {
        InferenceRequest {
            model: spec.upstream_model.clone(),
            messages: req.messages.clone(),
            max_tokens: Some(
                req.max_tokens
                    .unwrap_or(spec.max_output_tokens)
                    .min(spec.max_output_tokens),
            ),
            temperature: req.temperature,
            top_p: req.top_p,
        }
    }

    fn remaining(started: Instant, deadline: Option<Duration>) -> Result<Option<Duration>, ()> {
        match deadline {
            None => Ok(None),
            Some(d) => {
                let rem = d.saturating_sub(started.elapsed());
                if rem < Duration::from_millis(50) {
                    Err(())
                } else {
                    Ok(Some(rem))
                }
            }
        }
    }

    fn meta(
        &self,
        d: &RoutingDecision,
        spec: &ModelSpec,
        choice: &RouteChoice,
        attempts: Vec<Attempt>,
        idx: usize,
    ) -> Executed {
        Executed {
            model_id: spec.id.clone(),
            provider: spec.provider.clone(),
            location: spec.location,
            upstream_model: spec.upstream_model.clone(),
            reason: d.reason,
            fallback_used: idx > 0,
            attempts,
            estimate: choice.estimate.clone(),
        }
    }

    /// Non-streaming execution with fallback.
    pub async fn complete(
        &self,
        decision: &RoutingDecision,
        req: &ChatCompletionRequest,
        deadline: Option<Duration>,
    ) -> Result<Completed, ExecFailure> {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let mut attempts: Vec<Attempt> = Vec::new();
        let mut last: Option<InferenceError> = None;

        for (idx, choice) in self.chain(decision).enumerate() {
            let Some(spec) = self.router.registry().get(&choice.model_id) else {
                continue;
            };
            let skip = |attempts: &mut Vec<Attempt>, why: &str| {
                attempts.push(Attempt {
                    model: spec.id.clone(),
                    outcome: why.to_owned(),
                    ms: 0,
                });
            };
            let (Some(backend), Some(breaker)) = (
                self.backends.get(&spec.backend),
                self.breakers.get(&spec.backend),
            ) else {
                skip(&mut attempts, "backend_not_configured");
                last = Some(InferenceError::Unavailable("backend not configured".into()));
                continue;
            };
            if !breaker.allow() {
                skip(&mut attempts, "circuit_open");
                last = Some(InferenceError::Unavailable("circuit open".into()));
                continue;
            }
            let permit = match self.gate(spec.location).acquire().await {
                Ok(p) => p,
                Err(_) => {
                    breaker.release_probe();
                    skip(&mut attempts, "overloaded");
                    last = Some(InferenceError::Unavailable("runtime overloaded".into()));
                    continue;
                }
            };
            let Ok(rem) = Self::remaining(started, deadline) else {
                breaker.release_probe();
                last = Some(InferenceError::Timeout);
                skip(&mut attempts, "deadline_exceeded");
                break;
            };
            let ireq = Self::upstream_request(spec, req);
            let t = Instant::now();
            let res = match rem {
                Some(r) => tokio::time::timeout(r, backend.chat(&ireq))
                    .await
                    .unwrap_or(Err(InferenceError::Timeout)),
                None => backend.chat(&ireq).await,
            };
            let ms = t.elapsed().as_millis() as u64;
            drop(permit);

            let res = res.and_then(|o| {
                if o.response
                    .choices
                    .first()
                    .is_none_or(|c| c.message.content.trim().is_empty())
                {
                    Err(InferenceError::InvalidResponse("empty completion".into()))
                } else {
                    Ok(o)
                }
            });
            match res {
                Ok(output) => {
                    breaker.record_success();
                    attempts.push(Attempt {
                        model: spec.id.clone(),
                        outcome: "ok".into(),
                        ms,
                    });
                    let u = output.response.usage;
                    let (inp, out, src) = if u.total_tokens > 0 {
                        (
                            u.prompt_tokens,
                            u.completion_tokens,
                            TokenSource::ProviderReported,
                        )
                    } else {
                        let text = &output.response.choices[0].message.content;
                        (
                            choice.estimate.input_tokens,
                            estimate_tokens(text),
                            TokenSource::Estimated,
                        )
                    };
                    let cost = actual_cost(spec, inp, out, src, output.reported_cost_usd, ms);
                    self.note_success(spec.location, idx, started);
                    return Ok(Completed {
                        meta: self.meta(decision, spec, choice, attempts, idx),
                        output,
                        latency_ms: started.elapsed().as_millis() as u64,
                        cost,
                    });
                }
                Err(e) => {
                    if e.counts_against_backend() {
                        breaker.record_failure()
                    } else {
                        breaker.release_probe()
                    }
                    attempts.push(Attempt {
                        model: spec.id.clone(),
                        outcome: e.code().to_owned(),
                        ms,
                    });
                    tracing::warn!(model = %spec.id, error = %e, "inference attempt failed");
                    let stop =
                        matches!(e, InferenceError::BadRequest(_) | InferenceError::Cancelled);
                    last = Some(e);
                    if stop {
                        break;
                    }
                }
            }
        }
        self.stats.failures.fetch_add(1, Ordering::Relaxed);
        Err(ExecFailure {
            attempts,
            error: last
                .unwrap_or_else(|| InferenceError::Unavailable("no executable route".into())),
        })
    }

    fn note_success(&self, location: Location, idx: usize, started: Instant) {
        let s = &self.stats;
        match location {
            Location::Local => s.local.fetch_add(1, Ordering::Relaxed),
            Location::Cloud => s.cloud.fetch_add(1, Ordering::Relaxed),
        };
        if idx > 0 {
            s.fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        s.completed.fetch_add(1, Ordering::Relaxed);
        s.latency_ms_total
            .fetch_add(started.elapsed().as_millis() as u64, Ordering::Relaxed);
    }

    /// Streaming execution. Fallback is possible only until the first event
    /// arrives; after that the chosen backend is committed.
    pub async fn start_stream(
        &self,
        decision: &RoutingDecision,
        req: &ChatCompletionRequest,
        deadline: Option<Duration>,
    ) -> Result<StartedStream, ExecFailure> {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let mut attempts: Vec<Attempt> = Vec::new();
        let mut last: Option<InferenceError> = None;

        for (idx, choice) in self.chain(decision).enumerate() {
            let Some(spec) = self.router.registry().get(&choice.model_id) else {
                continue;
            };
            let skip = |attempts: &mut Vec<Attempt>, why: &str| {
                attempts.push(Attempt {
                    model: spec.id.clone(),
                    outcome: why.to_owned(),
                    ms: 0,
                });
            };
            let (Some(backend), Some(breaker)) = (
                self.backends.get(&spec.backend),
                self.breakers.get(&spec.backend),
            ) else {
                skip(&mut attempts, "backend_not_configured");
                last = Some(InferenceError::Unavailable("backend not configured".into()));
                continue;
            };
            if !breaker.allow() {
                skip(&mut attempts, "circuit_open");
                last = Some(InferenceError::Unavailable("circuit open".into()));
                continue;
            }
            let permit = match self.gate(spec.location).acquire().await {
                Ok(p) => p,
                Err(_) => {
                    breaker.release_probe();
                    skip(&mut attempts, "overloaded");
                    last = Some(InferenceError::Unavailable("runtime overloaded".into()));
                    continue;
                }
            };
            let Ok(rem) = Self::remaining(started, deadline) else {
                breaker.release_probe();
                last = Some(InferenceError::Timeout);
                skip(&mut attempts, "deadline_exceeded");
                break;
            };
            let ireq = Self::upstream_request(spec, req);
            let t = Instant::now();
            let opened = {
                let fut = async {
                    let mut stream = backend.chat_stream(&ireq).await?;
                    // Pull the first event so failures before any output can still fall back.
                    match stream.next().await {
                        Some(Ok(ev)) => Ok((stream, Ok(ev))),
                        Some(Err(e)) => Err(e),
                        None => Err(InferenceError::InvalidResponse("empty stream".into())),
                    }
                };
                match rem {
                    Some(r) => tokio::time::timeout(r, fut)
                        .await
                        .unwrap_or(Err(InferenceError::Timeout)),
                    None => fut.await,
                }
            };
            let ms = t.elapsed().as_millis() as u64;
            match opened {
                Ok((inner, first)) => {
                    attempts.push(Attempt {
                        model: spec.id.clone(),
                        outcome: "ok".into(),
                        ms,
                    });
                    self.note_success(spec.location, idx, started);
                    return Ok(StartedStream {
                        meta: self.meta(decision, spec, choice, attempts, idx),
                        ttft_ms: ms,
                        stream: HubStream {
                            first: Some(first),
                            inner,
                            _permit: permit,
                            breaker: Arc::clone(breaker),
                            stats: Arc::clone(&self.stats),
                            finished: false,
                        },
                    });
                }
                Err(e) => {
                    drop(permit);
                    if e.counts_against_backend() {
                        breaker.record_failure()
                    } else {
                        breaker.release_probe()
                    }
                    attempts.push(Attempt {
                        model: spec.id.clone(),
                        outcome: e.code().to_owned(),
                        ms,
                    });
                    tracing::warn!(model = %spec.id, error = %e, "stream start failed");
                    let stop =
                        matches!(e, InferenceError::BadRequest(_) | InferenceError::Cancelled);
                    last = Some(e);
                    if stop {
                        break;
                    }
                }
            }
        }
        self.stats.failures.fetch_add(1, Ordering::Relaxed);
        Err(ExecFailure {
            attempts,
            error: last
                .unwrap_or_else(|| InferenceError::Unavailable("no executable route".into())),
        })
    }
}
