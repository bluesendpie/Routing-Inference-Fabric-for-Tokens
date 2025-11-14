//! Tests the real HTTP backend against a tiny in-process fake server.

use std::time::Duration;

use futures_util::StreamExt;
use rift_common::Secret;
use rift_common::api::{ChatMessage, DependencyStatus, Role};
use rift_inference_adapter::{
    BackendKind, InferenceBackend, InferenceError, InferenceRequest, OpenAiBackend, OpenAiConfig,
    StreamEvent,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Serves each connection with `handler(request_text) -> raw HTTP response`.
async fn serve<F>(handler: F) -> String
where
    F: Fn(String) -> (String, Duration) + Send + Sync + Clone + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let h = handler.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let (resp, delay) = h(req);
                tokio::time::sleep(delay).await;
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://{addr}")
}

fn http(status: &str, ctype: &str, body: &str, extra: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn backend(base: String, kind: BackendKind, key: Option<&str>) -> OpenAiBackend {
    OpenAiBackend::new(OpenAiConfig {
        id: "t".into(),
        base_url: base,
        api_key: key.map(|k| Secret::new(k.to_owned())),
        kind,
        timeout: Duration::from_millis(400),
        stream_idle_timeout: Duration::from_millis(400),
        connect_timeout: Duration::from_millis(300),
        health_timeout: Duration::from_millis(300),
    })
    .unwrap()
}

fn req() -> InferenceRequest {
    InferenceRequest {
        model: "m".into(),
        messages: vec![ChatMessage {
            role: Role::User,
            content: "halo".into(),
        }],
        max_tokens: Some(16),
        temperature: None,
        top_p: None,
    }
}

const OK_BODY: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hai"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4},"timings":{"x":1}}"#;

#[tokio::test]
async fn chat_normalizes_response_cost_and_sends_bearer() {
    let base = serve(|req| {
        assert!(req.to_lowercase().contains("authorization: bearer sk-test"));
        (
            http(
                "200 OK",
                "application/json",
                OK_BODY,
                "x-litellm-response-cost: 0.00042\r\n",
            ),
            Duration::ZERO,
        )
    })
    .await;
    let out = backend(base, BackendKind::LiteLlm, Some("sk-test"))
        .chat(&req())
        .await
        .unwrap();
    assert_eq!(out.response.choices[0].message.content, "hai");
    assert_eq!(out.response.usage.total_tokens, 4);
    assert_eq!(out.reported_cost_usd, Some(0.00042));
}

#[tokio::test]
async fn status_codes_map_to_standard_errors() {
    for (status, expect) in [
        ("401 Unauthorized", InferenceError::Auth),
        ("429 Too Many Requests", InferenceError::RateLimited),
        ("500 Internal Server Error", InferenceError::Upstream(500)),
    ] {
        let st = status.to_owned();
        let base = serve(move |_| {
            (
                http(&st, "application/json", r#"{"error":{"message":"x"}}"#, ""),
                Duration::ZERO,
            )
        })
        .await;
        let err = backend(base, BackendKind::Generic, None)
            .chat(&req())
            .await
            .unwrap_err();
        assert_eq!(err, expect, "status {status}");
    }
}

#[tokio::test]
async fn timeout_and_unreachable_are_distinguished() {
    let base = serve(|_| {
        (
            http("200 OK", "application/json", OK_BODY, ""),
            Duration::from_secs(3),
        )
    })
    .await;
    let err = backend(base, BackendKind::Generic, None)
        .chat(&req())
        .await
        .unwrap_err();
    assert_eq!(err, InferenceError::Timeout);

    let err = backend("http://127.0.0.1:1".into(), BackendKind::Generic, None)
        .chat(&req())
        .await
        .unwrap_err();
    assert!(matches!(err, InferenceError::Unavailable(_)), "{err:?}");
}

#[tokio::test]
async fn invalid_body_is_reported_not_panicked() {
    let base = serve(|_| {
        (
            http("200 OK", "application/json", "not json", ""),
            Duration::ZERO,
        )
    })
    .await;
    let err = backend(base, BackendKind::Generic, None)
        .chat(&req())
        .await
        .unwrap_err();
    assert!(matches!(err, InferenceError::InvalidResponse(_)));
}

#[tokio::test]
async fn health_reports_loading_as_degraded() {
    let base = serve(|_| {
        (
            http("503 Service Unavailable", "application/json", "{}", ""),
            Duration::ZERO,
        )
    })
    .await;
    let h = backend(base, BackendKind::LlamaCpp, None).health().await;
    assert_eq!(h.status, DependencyStatus::Degraded);
    let h = backend("http://127.0.0.1:1".into(), BackendKind::LlamaCpp, None)
        .health()
        .await;
    assert_eq!(h.status, DependencyStatus::Unavailable);
}

#[tokio::test]
async fn models_lists_ids() {
    let base = serve(|_| {
        (
            http(
                "200 OK",
                "application/json",
                r#"{"data":[{"id":"a"},{"id":"b"}]}"#,
                "",
            ),
            Duration::ZERO,
        )
    })
    .await;
    assert_eq!(
        backend(base, BackendKind::Generic, None)
            .models()
            .await
            .unwrap(),
        vec!["a", "b"]
    );
}

fn sse(chunks: &[&str]) -> String {
    let body: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
    http("200 OK", "text/event-stream", &body, "")
}

#[tokio::test]
async fn stream_parses_deltas_usage_and_done() {
    let raw = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
        r#"{"choices":[{"delta":{"content":"ha"}}]}"#,
        r#"{"choices":[{"delta":{"content":"i"},"finish_reason":"stop"}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
        "[DONE]",
    ]);
    let base = serve(move |_| (raw.clone(), Duration::ZERO)).await;
    let events: Vec<_> = backend(base, BackendKind::Generic, None)
        .chat_stream(&req())
        .await
        .unwrap()
        .collect()
        .await;
    let events: Vec<StreamEvent> = events.into_iter().map(Result::unwrap).collect();
    assert_eq!(events[0], StreamEvent::Delta("ha".into()));
    assert_eq!(events[1], StreamEvent::Delta("i".into()));
    match &events[2] {
        StreamEvent::Done {
            finish_reason,
            usage,
        } => {
            assert_eq!(finish_reason.as_deref(), Some("stop"));
            assert_eq!(usage.unwrap().total_tokens, 5);
        }
        e => panic!("unexpected {e:?}"),
    }
    assert_eq!(events.len(), 3);
}

#[tokio::test]
async fn stream_truncated_is_an_error_not_success() {
    let raw = sse(&[r#"{"choices":[{"delta":{"content":"ha"}}]}"#]);
    let base = serve(move |_| (raw.clone(), Duration::ZERO)).await;
    let events: Vec<_> = backend(base, BackendKind::Generic, None)
        .chat_stream(&req())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last().unwrap(),
        Err(InferenceError::InvalidResponse(_))
    ));
}

#[tokio::test]
async fn stream_rejects_on_http_error_before_streaming() {
    let base = serve(|_| {
        (
            http("401 Unauthorized", "application/json", "{}", ""),
            Duration::ZERO,
        )
    })
    .await;
    let err = backend(base, BackendKind::Generic, None)
        .chat_stream(&req())
        .await
        .err()
        .unwrap();
    assert_eq!(err, InferenceError::Auth);
}
