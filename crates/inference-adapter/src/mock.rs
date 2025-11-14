//! Deterministic in-process backend for tests (no network, no cost).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use rift_common::api::{
    ChatChoice, ChatCompletionResponse, ChatMessage, DependencyStatus, Role, Usage,
};

use crate::{
    BackendHealth, EventStream, InferenceBackend, InferenceError, InferenceOutput,
    InferenceRequest, StreamEvent, estimate_tokens,
};

#[derive(Debug, Clone)]
pub enum MockBehavior {
    /// Answer with this text.
    Reply(String),
    /// Always fail with this error.
    Fail(InferenceError),
    /// Sleep this long, then reply (for timeout/cancel tests).
    Slow(Duration, String),
    /// Stream these chunks, then fail mid-stream.
    StreamThenFail(Vec<String>, InferenceError),
    /// Stream these chunks, then stall forever (client-disconnect tests).
    StreamThenHang(Vec<String>),
}

#[derive(Debug)]
pub struct MockBackend {
    id: String,
    behavior: Mutex<MockBehavior>,
    health: Mutex<DependencyStatus>,
    models: Vec<String>,
    reported_cost: Option<f64>,
    calls: AtomicUsize,
}

impl MockBackend {
    pub fn new(id: &str, behavior: MockBehavior) -> Self {
        Self {
            id: id.to_owned(),
            behavior: Mutex::new(behavior),
            health: Mutex::new(DependencyStatus::Healthy),
            models: vec![format!("{id}-model")],
            reported_cost: None,
            calls: AtomicUsize::new(0),
        }
    }

    pub fn with_reported_cost(mut self, usd: f64) -> Self {
        self.reported_cost = Some(usd);
        self
    }

    pub fn with_models(mut self, models: &[&str]) -> Self {
        self.models = models.iter().map(|m| (*m).to_owned()).collect();
        self
    }

    pub fn set_behavior(&self, b: MockBehavior) {
        *self.behavior.lock().expect("mock lock") = b;
    }

    pub fn set_health(&self, s: DependencyStatus) {
        *self.health.lock().expect("mock lock") = s;
    }

    /// Number of `chat`/`chat_stream` calls received.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn behavior(&self) -> MockBehavior {
        self.behavior.lock().expect("mock lock").clone()
    }

    fn usage(req: &InferenceRequest, reply: &str) -> Usage {
        let p: u32 = req
            .messages
            .iter()
            .map(|m| estimate_tokens(&m.content))
            .sum();
        let c = estimate_tokens(reply);
        Usage {
            prompt_tokens: p,
            completion_tokens: c,
            total_tokens: p + c,
        }
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn id(&self) -> &str {
        &self.id
    }

    async fn health(&self) -> BackendHealth {
        let status = *self.health.lock().expect("mock lock");
        BackendHealth {
            status,
            detail: "mock".into(),
        }
    }

    async fn models(&self) -> Result<Vec<String>, InferenceError> {
        Ok(self.models.clone())
    }

    async fn chat(&self, req: &InferenceRequest) -> Result<InferenceOutput, InferenceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let reply = match self.behavior() {
            MockBehavior::Reply(t) => t,
            MockBehavior::Fail(e) | MockBehavior::StreamThenFail(_, e) => return Err(e),
            MockBehavior::StreamThenHang(_) => {
                std::future::pending::<()>().await;
                unreachable!()
            }
            MockBehavior::Slow(d, t) => {
                tokio::time::sleep(d).await;
                t
            }
        };
        Ok(InferenceOutput {
            response: ChatCompletionResponse {
                id: format!("mock-{}", self.calls()),
                object: "chat.completion".into(),
                created: 0,
                model: req.model.clone(),
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessage {
                        role: Role::Assistant,
                        content: reply.clone(),
                    },
                    finish_reason: Some("stop".into()),
                }],
                usage: Self::usage(req, &reply),
            },
            reported_cost_usd: self.reported_cost,
        })
    }

    async fn chat_stream(&self, req: &InferenceRequest) -> Result<EventStream, InferenceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut events: Vec<Result<StreamEvent, InferenceError>> = Vec::new();
        match self.behavior() {
            MockBehavior::Reply(t) => {
                for w in t.split_inclusive(' ') {
                    events.push(Ok(StreamEvent::Delta(w.to_owned())));
                }
                events.push(Ok(StreamEvent::Done {
                    finish_reason: Some("stop".into()),
                    usage: Some(Self::usage(req, &t)),
                }));
            }
            MockBehavior::Fail(e) => return Err(e),
            MockBehavior::Slow(d, t) => {
                tokio::time::sleep(d).await;
                events.push(Ok(StreamEvent::Delta(t.clone())));
                events.push(Ok(StreamEvent::Done {
                    finish_reason: Some("stop".into()),
                    usage: Some(Self::usage(req, &t)),
                }));
            }
            MockBehavior::StreamThenHang(chunks) => {
                let first = chunks.into_iter().map(|c| Ok(StreamEvent::Delta(c)));
                return Ok(Box::pin(stream::iter(first).chain(stream::pending())));
            }
            MockBehavior::StreamThenFail(chunks, e) => {
                events.extend(chunks.into_iter().map(|c| Ok(StreamEvent::Delta(c))));
                events.push(Err(e));
            }
        }
        Ok(Box::pin(stream::iter(events)))
    }
}
