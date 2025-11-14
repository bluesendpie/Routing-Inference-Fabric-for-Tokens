//! HTTP backend for OpenAI-compatible servers (llama.cpp `llama-server`, LiteLLM proxy).

use std::collections::VecDeque;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt, stream};
use reqwest::StatusCode;
use rift_common::Secret;
use rift_common::api::{ChatCompletionResponse, DependencyStatus, Usage};
use serde_json::{Value, json};

use crate::{
    BackendHealth, EventStream, InferenceBackend, InferenceError, InferenceOutput,
    InferenceRequest, StreamEvent,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    LlamaCpp,
    LiteLlm,
    Generic,
}

#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    pub id: String,
    pub base_url: String,
    pub api_key: Option<Secret>,
    pub kind: BackendKind,
    /// Deadline for a whole non-streaming call.
    pub timeout: Duration,
    /// Max silence between stream chunks (also bounds time to first token).
    pub stream_idle_timeout: Duration,
    pub connect_timeout: Duration,
    pub health_timeout: Duration,
}

#[derive(Debug)]
pub struct OpenAiBackend {
    cfg: OpenAiConfig,
    http: reqwest::Client,
}

impl OpenAiBackend {
    pub fn new(cfg: OpenAiConfig) -> Result<Self, InferenceError> {
        let http = reqwest::Client::builder()
            .connect_timeout(cfg.connect_timeout)
            .build()
            .map_err(|e| InferenceError::Unavailable(e.to_string()))?;
        Ok(Self { cfg, http })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.cfg.base_url.trim_end_matches('/'))
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let mut r = self.http.request(method, self.url(path));
        if let Some(key) = &self.cfg.api_key {
            r = r.bearer_auth(key.expose());
        }
        r
    }

    fn body(req: &InferenceRequest, stream: bool) -> Value {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": stream,
        });
        let obj = body.as_object_mut().expect("json object");
        if let Some(v) = req.max_tokens {
            obj.insert("max_tokens".into(), json!(v));
        }
        if let Some(v) = req.temperature {
            obj.insert("temperature".into(), json!(v));
        }
        if let Some(v) = req.top_p {
            obj.insert("top_p".into(), json!(v));
        }
        if stream {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        body
    }
}

fn map_transport(err: reqwest::Error) -> InferenceError {
    if err.is_timeout() {
        InferenceError::Timeout
    } else if err.is_connect() || err.is_request() {
        InferenceError::Unavailable(err.without_url().to_string())
    } else {
        InferenceError::InvalidResponse(err.without_url().to_string())
    }
}

fn map_status(status: StatusCode, body: &str) -> InferenceError {
    match status.as_u16() {
        401 | 403 => InferenceError::Auth,
        429 => InferenceError::RateLimited,
        408 | 504 => InferenceError::Timeout,
        503 => InferenceError::Unavailable(format!("status 503: {}", snippet(body))),
        400 | 404 | 413 | 422 => InferenceError::BadRequest(snippet(body)),
        code => InferenceError::Upstream(code),
    }
}

/// Short, single-line excerpt of an upstream error body (never echoes secrets we sent).
fn snippet(body: &str) -> String {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let msg = v["error"]["message"]
        .as_str()
        .or_else(|| v["error"].as_str())
        .unwrap_or(body);
    msg.chars().take(160).collect::<String>().replace('\n', " ")
}

#[async_trait]
impl InferenceBackend for OpenAiBackend {
    fn id(&self) -> &str {
        &self.cfg.id
    }

    async fn health(&self) -> BackendHealth {
        let path = match self.cfg.kind {
            BackendKind::LlamaCpp => "/health",
            BackendKind::LiteLlm => "/health/liveliness",
            BackendKind::Generic => "/v1/models",
        };
        let call = self.request(reqwest::Method::GET, path).send();
        let res = tokio::time::timeout(self.cfg.health_timeout, call).await;
        let (status, detail) = match res {
            Err(_) => (
                DependencyStatus::Unavailable,
                "health check timed out".to_owned(),
            ),
            Ok(Err(e)) => (DependencyStatus::Unavailable, map_transport(e).to_string()),
            Ok(Ok(r)) if r.status().is_success() => (DependencyStatus::Healthy, "ok".to_owned()),
            // llama-server answers 503 while the model is still loading.
            Ok(Ok(r)) if r.status() == StatusCode::SERVICE_UNAVAILABLE => (
                DependencyStatus::Degraded,
                "model loading or runtime busy (503)".to_owned(),
            ),
            Ok(Ok(r)) => (
                DependencyStatus::Unavailable,
                format!("health status {}", r.status()),
            ),
        };
        BackendHealth { status, detail }
    }

    async fn models(&self) -> Result<Vec<String>, InferenceError> {
        let resp = tokio::time::timeout(
            self.cfg.health_timeout,
            self.request(reqwest::Method::GET, "/v1/models").send(),
        )
        .await
        .map_err(|_| InferenceError::Timeout)?
        .map_err(map_transport)?;
        let status = resp.status();
        let text = resp.text().await.map_err(map_transport)?;
        if !status.is_success() {
            return Err(map_status(status, &text));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| InferenceError::InvalidResponse(e.to_string()))?;
        Ok(v["data"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|m| m["id"].as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn chat(&self, req: &InferenceRequest) -> Result<InferenceOutput, InferenceError> {
        let call = self
            .request(reqwest::Method::POST, "/v1/chat/completions")
            .json(&Self::body(req, false))
            .send();
        let resp = tokio::time::timeout(self.cfg.timeout, call)
            .await
            .map_err(|_| InferenceError::Timeout)?
            .map_err(map_transport)?;
        let status = resp.status();
        let cost = resp
            .headers()
            .get("x-litellm-response-cost")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|c| c.is_finite() && *c >= 0.0);
        let text = tokio::time::timeout(self.cfg.timeout, resp.text())
            .await
            .map_err(|_| InferenceError::Timeout)?
            .map_err(map_transport)?;
        if !status.is_success() {
            return Err(map_status(status, &text));
        }
        let response: ChatCompletionResponse = serde_json::from_str(&text)
            .map_err(|e| InferenceError::InvalidResponse(format!("unexpected body: {e}")))?;
        Ok(InferenceOutput {
            response,
            reported_cost_usd: cost,
        })
    }

    async fn chat_stream(&self, req: &InferenceRequest) -> Result<EventStream, InferenceError> {
        let call = self
            .request(reqwest::Method::POST, "/v1/chat/completions")
            .json(&Self::body(req, true))
            .send();
        let resp = tokio::time::timeout(self.cfg.stream_idle_timeout, call)
            .await
            .map_err(|_| InferenceError::Timeout)?
            .map_err(map_transport)?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(map_status(status, &text));
        }
        Ok(sse_events(
            Box::pin(resp.bytes_stream()),
            self.cfg.stream_idle_timeout,
        ))
    }
}

struct SseState<S> {
    bytes: S,
    buf: Vec<u8>,
    queue: VecDeque<Result<StreamEvent, InferenceError>>,
    finish: Option<String>,
    usage: Option<Usage>,
    done: bool,
    idle: Duration,
}

/// Parse an SSE byte stream of OpenAI chunks into [`StreamEvent`]s.
/// Dropping the result drops the underlying connection (upstream cancel).
pub(crate) fn sse_events<S, B, E>(bytes: S, idle: Duration) -> EventStream
where
    S: Stream<Item = Result<B, E>> + Send + Unpin + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    let state = SseState {
        bytes,
        buf: Vec::new(),
        queue: VecDeque::new(),
        finish: None,
        usage: None,
        done: false,
        idle,
    };
    Box::pin(stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.queue.pop_front() {
                return Some((ev, st));
            }
            if st.done {
                return None;
            }
            match tokio::time::timeout(st.idle, st.bytes.next()).await {
                Err(_) => {
                    st.done = true;
                    st.queue.push_back(Err(InferenceError::Timeout));
                }
                Ok(Some(Ok(chunk))) => {
                    st.buf.extend_from_slice(chunk.as_ref());
                    while let Some(pos) = st.buf.iter().position(|b| *b == b'\n') {
                        let line: Vec<u8> = st.buf.drain(..=pos).collect();
                        handle_line(&mut st, &line);
                    }
                }
                Ok(Some(Err(e))) => {
                    st.done = true;
                    st.queue.push_back(Err(InferenceError::Unavailable(format!(
                        "stream broke: {e}"
                    ))));
                }
                Ok(None) => {
                    st.done = true;
                    if st.finish.is_some() {
                        let ev = StreamEvent::Done {
                            finish_reason: st.finish.take(),
                            usage: st.usage.take(),
                        };
                        st.queue.push_back(Ok(ev));
                    } else {
                        st.queue.push_back(Err(InferenceError::InvalidResponse(
                            "stream ended before completion".into(),
                        )));
                    }
                }
            }
        }
    }))
}

fn handle_line<S>(st: &mut SseState<S>, raw: &[u8]) {
    let line = String::from_utf8_lossy(raw);
    let line = line.trim();
    let Some(data) = line.strip_prefix("data:") else {
        return; // comments, `event:` lines, blanks
    };
    let data = data.trim();
    if data == "[DONE]" {
        st.done = true;
        let ev = if st.finish.is_some() || st.usage.is_some() {
            Ok(StreamEvent::Done {
                finish_reason: st.finish.take(),
                usage: st.usage.take(),
            })
        } else {
            Err(InferenceError::InvalidResponse(
                "stream ended before completion".into(),
            ))
        };
        st.queue.push_back(ev);
        return;
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        st.done = true;
        st.queue.push_back(Err(InferenceError::InvalidResponse(
            "malformed stream chunk".into(),
        )));
        return;
    };
    if let Some(err) = v.get("error") {
        st.done = true;
        let msg = err["message"]
            .as_str()
            .unwrap_or("upstream error")
            .to_owned();
        st.queue.push_back(Err(InferenceError::Unavailable(msg)));
        return;
    }
    if let Some(text) = v["choices"][0]["delta"]["content"].as_str() {
        if !text.is_empty() {
            st.queue.push_back(Ok(StreamEvent::Delta(text.to_owned())));
        }
    }
    if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
        st.finish = Some(f.to_owned());
    }
    if let Ok(u) = serde_json::from_value::<Usage>(v["usage"].clone()) {
        st.usage = Some(u);
    }
}
