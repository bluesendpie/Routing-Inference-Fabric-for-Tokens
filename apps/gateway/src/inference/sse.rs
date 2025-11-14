//! OpenAI-compatible Server-Sent Events for streamed chat completions.
//!
//! Wire format: a role chunk, content deltas, a final chunk with
//! `finish_reason`, an optional usage chunk, then `data: [DONE]`. If the
//! upstream fails mid-stream an `{"error":{...}}` event is sent and the stream
//! ends *without* `[DONE]`, so clients can tell the output is incomplete.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::response::sse::{Event, Sse};
use futures_util::{Stream, StreamExt, stream};
use rift_common::api::Usage;
use rift_inference_adapter::{InferenceError, StreamEvent};
use serde_json::{Value, json};

use super::HubStream;

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn completion_id() -> String {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("chatcmpl-rift-{n:x}")
}

fn chunk(id: &str, created: u64, model: &str, delta: Value, finish: Option<&str>) -> Event {
    Event::default().data(
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
        .to_string(),
    )
}

fn usage_chunk(id: &str, created: u64, model: &str, u: &Usage) -> Event {
    Event::default().data(
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [], "usage": u,
        })
        .to_string(),
    )
}

fn done() -> Event {
    Event::default().data("[DONE]")
}

struct State {
    stream: HubStream,
    id: String,
    created: u64,
    model: String,
    pending: VecDeque<Event>,
    finished: bool,
}

/// Convert a live upstream stream into an SSE response.
pub fn from_hub_stream(
    stream: HubStream,
    model: String,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let id = completion_id();
    let created = now_secs();
    let mut pending = VecDeque::new();
    pending.push_back(chunk(
        &id,
        created,
        &model,
        json!({"role": "assistant"}),
        None,
    ));
    let state = State {
        stream,
        id,
        created,
        model,
        pending,
        finished: false,
    };

    let events = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            match st.stream.next().await {
                Some(Ok(StreamEvent::Delta(text))) => {
                    let ev = chunk(
                        &st.id,
                        st.created,
                        &st.model,
                        json!({"content": text}),
                        None,
                    );
                    st.pending.push_back(ev);
                }
                Some(Ok(StreamEvent::Done {
                    finish_reason,
                    usage,
                })) => {
                    st.finished = true;
                    let reason = finish_reason.clone().unwrap_or_else(|| "stop".into());
                    st.pending.push_back(chunk(
                        &st.id,
                        st.created,
                        &st.model,
                        json!({}),
                        Some(&reason),
                    ));
                    if let Some(u) = &usage {
                        st.pending
                            .push_back(usage_chunk(&st.id, st.created, &st.model, u));
                    }
                    st.pending.push_back(done());
                }
                Some(Err(err)) => {
                    st.finished = true;
                    st.pending.push_back(error_event(&err));
                }
                None => {
                    st.finished = true;
                    st.pending
                        .push_back(error_event(&InferenceError::InvalidResponse(
                            "stream ended".into(),
                        )));
                }
            }
        }
    });
    Sse::new(events)
}

fn error_event(err: &InferenceError) -> Event {
    Event::default().data(
        json!({"error": {"code": err.code(), "message": "inference stream failed"}}).to_string(),
    )
}
