//! Cache engine behaviour over in-memory backends (no external services).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rift_cache_engine::memory::{MemoryIndex, MemoryKv};
use rift_cache_engine::testing::HashEmbedder;
use rift_cache_engine::{
    CacheContext, CacheEngine, CacheEngineConfig, CacheSource, LookupOutcome, MissReason,
    PolicyConfig, RejectReason, SkipReason, StoreOutcome, TaskCategory, TenantContext, TenantId,
};
use rift_common::api::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, DependencyStatus, Role,
    Usage,
};
use rift_embedding_engine::EmbeddingService;

const DIM: usize = 64;

struct Harness {
    engine: Arc<CacheEngine>,
    kv: Arc<MemoryKv>,
    index: Arc<MemoryIndex>,
    clock: Arc<AtomicU64>,
}

fn harness_with(cfg: CacheEngineConfig) -> Harness {
    let kv = Arc::new(MemoryKv::new());
    let index = Arc::new(MemoryIndex::new(DIM));
    let embeddings = EmbeddingService::ready(Arc::new(HashEmbedder::new(DIM)), Default::default());
    let clock = Arc::new(AtomicU64::new(1_000));
    let c = clock.clone();
    let engine = CacheEngine::new(kv.clone(), Some(index.clone()), embeddings, cfg)
        .with_clock(move || c.load(Ordering::SeqCst));
    Harness {
        engine: Arc::new(engine),
        kv,
        index,
        clock,
    }
}

fn cfg() -> CacheEngineConfig {
    CacheEngineConfig {
        semantic_threshold: 0.75,
        ..CacheEngineConfig::default()
    }
}

fn harness() -> Harness {
    harness_with(cfg())
}

fn ctx(tenant: &str, system: Option<&str>, user: &str, temperature: Option<f32>) -> CacheContext {
    let mut messages = Vec::new();
    if let Some(s) = system {
        messages.push(ChatMessage {
            role: Role::System,
            content: s.into(),
        });
    }
    messages.push(ChatMessage {
        role: Role::User,
        content: user.into(),
    });
    let req = ChatCompletionRequest {
        model: Some("m1".into()),
        messages,
        max_tokens: None,
        temperature,
        top_p: None,
        stream: false,
    };
    CacheContext::from_request(
        TenantContext::development(TenantId::parse(tenant).unwrap()),
        &req,
        "v1",
        TaskCategory::General,
    )
}

fn resp(text: &str) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: "cmpl-1".into(),
        object: "chat.completion".into(),
        created: 1,
        model: "m1".into(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content: text.into(),
            },
            finish_reason: Some("stop".into()),
        }],
        usage: Usage {
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        },
    }
}

fn hit_text(outcome: &LookupOutcome) -> Option<(&str, CacheSource)> {
    match outcome {
        LookupOutcome::Hit(h) => Some((h.response.choices[0].message.content.as_str(), h.source)),
        LookupOutcome::Miss(_) => None,
    }
}

#[tokio::test]
async fn exact_cache_roundtrip_and_context_sensitivity() {
    let h = harness();
    let c = ctx(
        "t1",
        Some("Anda asisten"),
        "Apa itu ownership di Rust?",
        Some(0.2),
    );
    assert!(matches!(
        h.engine.lookup(&c).await,
        LookupOutcome::Miss(MissReason::NotFound)
    ));
    let out = h
        .engine
        .store(&c, 200, &resp("Ownership adalah ..."))
        .await
        .unwrap();
    assert!(matches!(
        out,
        StoreOutcome::Stored {
            semantic_indexed: true,
            ..
        }
    ));
    let hit = h.engine.lookup(&c).await;
    assert_eq!(
        hit_text(&hit),
        Some(("Ownership adalah ...", CacheSource::Exact))
    );

    // Different system prompt / temperature must not hit the exact entry.
    let other_sys = ctx(
        "t1",
        Some("Anda bajak laut"),
        "Apa itu ownership di Rust?",
        Some(0.2),
    );
    let other_temp = ctx(
        "t1",
        Some("Anda asisten"),
        "Apa itu ownership di Rust?",
        Some(0.9),
    );
    for other in [other_sys, other_temp] {
        assert!(hit_text(&h.engine.lookup(&other).await).is_none());
    }
}

#[tokio::test]
async fn ttl_expiry_removes_exact_and_semantic_hits() {
    let mut c = cfg();
    c.policy = PolicyConfig {
        exact_ttl: Duration::from_secs(2),
        ..PolicyConfig::default()
    };
    let h = harness_with(c);
    let q = ctx("t1", None, "Apa itu borrow checker di Rust?", None);
    h.engine.store(&q, 200, &resp("jawaban")).await.unwrap();
    assert!(hit_text(&h.engine.lookup(&q).await).is_some());
    assert!(h.kv.keys().iter().any(|k| k.contains(":exact:")));

    // Advance both clocks: wall clock (validation) and tokio time (KV TTL).
    h.clock.fetch_add(3, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(2_100)).await;
    assert!(hit_text(&h.engine.lookup(&q).await).is_none());
    let similar = ctx("t1", None, "Jelaskan apa itu borrow checker di Rust", None);
    assert!(hit_text(&h.engine.lookup(&similar).await).is_none());

    h.engine.purge_expired().await.unwrap();
    assert!(h.index.is_empty(), "expired vectors purged");
}

#[tokio::test]
async fn semantic_hit_for_paraphrase_but_not_for_different_question() {
    let h = harness();
    let stored = ctx("t1", None, "Apa itu ownership di Rust?", None);
    h.engine
        .store(&stored, 200, &resp("Ownership adalah ..."))
        .await
        .unwrap();

    let paraphrase = ctx("t1", None, "Jelaskan apa itu ownership di Rust", None);
    let out = h.engine.lookup(&paraphrase).await;
    match hit_text(&out) {
        Some((text, CacheSource::Semantic { score })) => {
            assert_eq!(text, "Ownership adalah ...");
            assert!(score >= 0.75);
        }
        other => panic!("expected semantic hit, got {other:?}"),
    }
    let different = ctx("t1", None, "Bagaimana cara membuat container Docker?", None);
    assert!(hit_text(&h.engine.lookup(&different).await).is_none());

    // Semantic hits require identical generation parameters and system prompt.
    let other_params = ctx("t1", None, "Jelaskan apa itu ownership di Rust", Some(0.9));
    let other_system = ctx(
        "t1",
        Some("sistem lain"),
        "Jelaskan apa itu ownership di Rust",
        None,
    );
    assert!(hit_text(&h.engine.lookup(&other_params).await).is_none());
    assert!(hit_text(&h.engine.lookup(&other_system).await).is_none());
    // Language filter: an English query never gets an Indonesian answer.
    let english = ctx("t1", None, "What is the ownership in Rust", None);
    assert!(hit_text(&h.engine.lookup(&english).await).is_none());
}

#[tokio::test]
async fn tenants_are_fully_isolated() {
    let h = harness();
    let a = ctx("tenant-a", None, "Apa itu ownership di Rust?", None);
    let b = ctx("tenant-b", None, "Apa itu ownership di Rust?", None);
    h.engine
        .store(&a, 200, &resp("rahasia tenant A"))
        .await
        .unwrap();

    assert!(hit_text(&h.engine.lookup(&b).await).is_none(), "exact leak");
    let paraphrase_b = ctx("tenant-b", None, "Jelaskan apa itu ownership di Rust", None);
    assert!(
        hit_text(&h.engine.lookup(&paraphrase_b).await).is_none(),
        "semantic leak"
    );
    assert!(hit_text(&h.engine.lookup(&a).await).is_some());

    h.engine
        .store(&b, 200, &resp("jawaban tenant B"))
        .await
        .unwrap();
    assert_eq!(
        hit_text(&h.engine.lookup(&a).await).unwrap().0,
        "rahasia tenant A"
    );
    assert_eq!(
        hit_text(&h.engine.lookup(&b).await).unwrap().0,
        "jawaban tenant B"
    );
    for key in h.kv.keys().iter().filter(|k| k.contains(":exact:")) {
        assert!(key.starts_with("rift:v1:tenant-a:") || key.starts_with("rift:v1:tenant-b:"));
    }

    // Invalidating one tenant leaves the other untouched.
    h.engine
        .invalidate_tenant(&TenantId::parse("tenant-a").unwrap())
        .await
        .unwrap();
    assert!(hit_text(&h.engine.lookup(&a).await).is_none());
    assert_eq!(
        hit_text(&h.engine.lookup(&b).await).unwrap().0,
        "jawaban tenant B"
    );
}

#[tokio::test]
async fn invalidation_removes_entry() {
    let h = harness();
    let c = ctx("t1", None, "Apa itu ownership di Rust?", None);
    h.engine.store(&c, 200, &resp("x lama")).await.unwrap();
    assert!(h.engine.invalidate(&c).await.unwrap());
    assert!(hit_text(&h.engine.lookup(&c).await).is_none());
    assert!(!h.engine.invalidate(&c).await.unwrap());
    let similar = ctx("t1", None, "Jelaskan apa itu ownership di Rust", None);
    assert!(hit_text(&h.engine.lookup(&similar).await).is_none());
}

#[tokio::test]
async fn admission_rejects_bad_responses_and_never_stores_them() {
    let h = harness();
    let c = ctx("t1", None, "Apa itu ownership di Rust?", None);
    for status in [401, 429, 500, 501] {
        assert_eq!(
            h.engine.store(&c, status, &resp("x")).await.unwrap(),
            StoreOutcome::Rejected(RejectReason::NotSuccessful(status))
        );
    }
    assert_eq!(
        h.engine.store(&c, 200, &resp("   ")).await.unwrap(),
        StoreOutcome::Rejected(RejectReason::EmptyContent)
    );
    assert_eq!(
        h.engine
            .store(&c, 200, &resp("hubungi budi@mail.com"))
            .await
            .unwrap(),
        StoreOutcome::Rejected(RejectReason::SensitiveOutput)
    );
    let mut huge = cfg();
    huge.policy.max_entry_bytes = 1_024;
    let small = harness_with(huge);
    assert_eq!(
        small
            .engine
            .store(&c, 200, &resp(&"x".repeat(5_000)))
            .await
            .unwrap(),
        StoreOutcome::Rejected(RejectReason::TooLarge)
    );
    assert!(h.kv.keys().iter().all(|k| !k.contains(":exact:")));
    assert!(h.index.is_empty());
    assert!(h.engine.stats().admission_rejections >= 5);
}

#[tokio::test]
async fn ineligible_requests_skip_cache() {
    let h = harness();
    let volatile = ctx("t1", None, "Berapa kurs dollar hari ini?", None);
    assert!(matches!(
        h.engine.lookup(&volatile).await,
        LookupOutcome::Miss(MissReason::Ineligible(SkipReason::VolatileQuery))
    ));
    let sensitive = ctx("t1", None, "password: hunter2 tolong simpan", None);
    assert!(matches!(
        h.engine.lookup(&sensitive).await,
        LookupOutcome::Miss(MissReason::Ineligible(SkipReason::SensitiveInput))
    ));
}

#[tokio::test]
async fn multi_turn_requests_use_exact_cache_only() {
    let h = harness();
    let make = |hist: &str| {
        let req = ChatCompletionRequest {
            model: Some("m1".into()),
            messages: vec![
                ChatMessage {
                    role: Role::User,
                    content: hist.into(),
                },
                ChatMessage {
                    role: Role::Assistant,
                    content: "ok".into(),
                },
                ChatMessage {
                    role: Role::User,
                    content: "Apa itu ownership di Rust?".into(),
                },
            ],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stream: false,
        };
        CacheContext::from_request(
            TenantContext::development(TenantId::parse("t1").unwrap()),
            &req,
            "v1",
            TaskCategory::General,
        )
    };
    let c1 = make("Kita bahas Rust");
    let out = h.engine.store(&c1, 200, &resp("jawab 1")).await.unwrap();
    assert!(matches!(
        out,
        StoreOutcome::Stored {
            semantic_indexed: false,
            ..
        }
    ));
    assert!(hit_text(&h.engine.lookup(&c1).await).is_some());
    // Same final question, different history: must not reuse.
    assert!(hit_text(&h.engine.lookup(&make("Kita bahas Go")).await).is_none());
    assert!(h.index.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_identical_lookups_coalesce_into_one_backend_read() {
    let h = harness();
    h.kv.set_delay(Duration::from_millis(80));
    let c = ctx("t1", None, "Apa itu ownership di Rust?", None);
    let tasks: Vec<_> = (0..12)
        .map(|_| {
            let (engine, c) = (h.engine.clone(), c.clone());
            tokio::spawn(async move { engine.lookup_coalesced(&c).await })
        })
        .collect();
    for t in tasks {
        let (outcome, _) = t.await.unwrap();
        assert!(matches!(outcome, LookupOutcome::Miss(MissReason::NotFound)));
    }
    // generation read + exact read happen once, not 12 times.
    assert_eq!(h.kv.get_calls(), 2);
    assert_eq!(h.engine.stats().coalesced, 11);
    assert_eq!(h.engine.inflight(), 0);

    // Different tenants with the same text never coalesce.
    let other = ctx("t2", None, "Apa itu ownership di Rust?", None);
    assert_ne!(c.flight_key(), other.flight_key());
}

#[tokio::test]
async fn backend_failures_fail_open_and_are_reported() {
    let h = harness();
    let c = ctx("t1", None, "Apa itu ownership di Rust?", None);
    h.engine.store(&c, 200, &resp("x")).await.unwrap();

    h.kv.set_available(false);
    match h.engine.lookup(&c).await {
        LookupOutcome::Miss(MissReason::Backend(msg)) => assert!(msg.contains("redis")),
        other => panic!("expected backend miss, got {other:?}"),
    }
    assert!(h.engine.store(&c, 200, &resp("y")).await.is_err());
    let checks = h.engine.health().await;
    let redis = checks.iter().find(|c| c.name == "redis").unwrap();
    assert_eq!(redis.status, DependencyStatus::Unavailable);
    assert!(redis.required);
    assert_eq!(
        checks.iter().find(|c| c.name == "cache").unwrap().status,
        DependencyStatus::Unavailable
    );
    h.kv.set_available(true);

    h.index.set_available(false);
    let similar = ctx("t1", None, "Jelaskan apa itu ownership di Rust", None);
    assert!(matches!(
        h.engine.lookup(&similar).await,
        LookupOutcome::Miss(MissReason::Backend(_))
    ));
    // Exact hits keep working while the vector DB is down.
    assert!(hit_text(&h.engine.lookup(&c).await).is_some());
    let checks = h.engine.health().await;
    assert_eq!(
        checks.iter().find(|c| c.name == "qdrant").unwrap().status,
        DependencyStatus::Unavailable
    );
    assert_eq!(
        checks.iter().find(|c| c.name == "cache").unwrap().status,
        DependencyStatus::Degraded
    );
    h.index.set_available(true);

    // Slow Redis is bounded by the health timeout.
    h.kv.set_delay(Duration::from_millis(1_500));
    let checks = h.engine.health().await;
    assert_eq!(
        checks.iter().find(|c| c.name == "redis").unwrap().status,
        DependencyStatus::Unavailable
    );
}

#[tokio::test]
async fn health_reports_disabled_semantic_cache_honestly() {
    let kv = Arc::new(MemoryKv::new());
    let engine = CacheEngine::new(
        kv,
        None,
        EmbeddingService::disabled(),
        CacheEngineConfig {
            semantic_enabled: false,
            ..CacheEngineConfig::default()
        },
    );
    let checks = engine.health().await;
    let get = |n: &str| checks.iter().find(|c| c.name == n).unwrap().clone();
    assert_eq!(get("redis").status, DependencyStatus::Healthy);
    assert_eq!(get("qdrant").status, DependencyStatus::Disabled);
    assert!(!get("qdrant").healthy);
    assert_eq!(get("embedding").status, DependencyStatus::Disabled);
    assert_eq!(get("cache").status, DependencyStatus::Healthy);
}

#[tokio::test]
async fn initialize_is_idempotent() {
    let h = harness();
    h.engine.initialize().await.unwrap();
    h.engine.initialize().await.unwrap();
    let c = ctx("t1", None, "Apa itu ownership di Rust?", None);
    h.engine.store(&c, 200, &resp("x")).await.unwrap();
    h.engine.initialize().await.unwrap();
    assert!(
        hit_text(&h.engine.lookup(&c).await).is_some(),
        "re-init must not drop data"
    );
}
