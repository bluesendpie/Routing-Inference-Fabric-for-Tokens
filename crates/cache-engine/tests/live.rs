//! Tests against real Valkey/Redis and Qdrant. They run only when
//! `RIFT_TEST_REDIS_URL` / `RIFT_TEST_QDRANT_URL` are set (otherwise they pass
//! trivially and print a notice), so `cargo test` works without services.

use std::sync::Arc;
use std::time::Duration;

use rift_cache_engine::kv::KvStore;
use rift_cache_engine::qdrant::QdrantIndex;
use rift_cache_engine::redis_kv::RedisKv;
use rift_cache_engine::testing::HashEmbedder;
use rift_cache_engine::vector::{PAYLOAD_SCHEMA, SemanticFilter, SemanticPayload, VectorIndex};
use rift_cache_engine::{
    CacheContext, CacheEngine, CacheEngineConfig, CacheSource, LookupOutcome, StoreError,
    StoreOutcome, TaskCategory, TenantContext, TenantId, unix_now,
};
use rift_common::api::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, DependencyStatus, Role,
    Usage,
};
use rift_embedding_engine::EmbeddingService;

fn redis_url() -> Option<String> {
    let v = std::env::var("RIFT_TEST_REDIS_URL").ok();
    if v.is_none() {
        println!("SKIP: RIFT_TEST_REDIS_URL not set");
    }
    v
}

fn qdrant_url() -> Option<String> {
    let v = std::env::var("RIFT_TEST_QDRANT_URL").ok();
    if v.is_none() {
        println!("SKIP: RIFT_TEST_QDRANT_URL not set");
    }
    v
}

fn unique(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    format!("{prefix}_{}_{nanos}", unix_now())
}

async fn drop_collection(base: &str, name: &str) {
    // Test cleanup of a collection this test created itself.
    let _ = reqwest::Client::new()
        .delete(format!("{base}/collections/{name}"))
        .send()
        .await;
}

fn payload(tenant: &str, exact_key: &str, expires_at: u64) -> SemanticPayload {
    SemanticPayload {
        schema: PAYLOAD_SCHEMA,
        tenant_id: tenant.into(),
        generation: 0,
        model: "m".into(),
        model_version: "v1".into(),
        embedding_model: "e".into(),
        task: "general".into(),
        system_prompt_hash: "s".into(),
        params_hash: "p".into(),
        lang: "id".into(),
        exact_key: exact_key.into(),
        query_text: String::new(),
        created_at: 1,
        expires_at,
    }
}

fn filter(tenant: &str, now: u64) -> SemanticFilter {
    SemanticFilter {
        tenant_id: tenant.into(),
        generation: 0,
        model: "m".into(),
        model_version: "v1".into(),
        embedding_model: "e".into(),
        task: "general".into(),
        system_prompt_hash: "s".into(),
        params_hash: "p".into(),
        lang: "id".into(),
        now,
    }
}

#[tokio::test]
async fn redis_roundtrip_ttl_incr_and_ping() {
    let Some(url) = redis_url() else { return };
    let kv = RedisKv::new(&url, Duration::from_secs(2), Duration::from_secs(1)).unwrap();
    kv.ping().await.unwrap();
    let key = unique("rift:test:kv");
    assert_eq!(kv.get(&key).await.unwrap(), None);
    kv.set(&key, b"nilai", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(kv.get(&key).await.unwrap(), Some(b"nilai".to_vec()));
    let ttl = kv.ttl(&key).await.unwrap().unwrap();
    assert!(ttl <= Duration::from_secs(30) && ttl > Duration::from_secs(20));
    assert!(kv.delete(&key).await.unwrap());
    assert!(!kv.delete(&key).await.unwrap());

    let short = unique("rift:test:short");
    kv.set(&short, b"x", Duration::from_millis(150))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(kv.get(&short).await.unwrap(), None, "real TTL expiry");

    let counter = unique("rift:test:ctr");
    assert_eq!(kv.incr(&counter).await.unwrap(), 1);
    assert_eq!(kv.incr(&counter).await.unwrap(), 2);
    kv.delete(&counter).await.unwrap();
}

#[tokio::test]
async fn redis_unreachable_fails_fast_with_typed_error() {
    // Port 1 on localhost: connection refused.
    let kv = RedisKv::new(
        "redis://127.0.0.1:1",
        Duration::from_millis(300),
        Duration::from_millis(300),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let err = kv.ping().await.unwrap_err();
    assert!(
        matches!(err, StoreError::Unavailable(_) | StoreError::Timeout),
        "{err:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(
        !format!("{kv:?}").contains("127.0.0.1"),
        "url must not be in Debug output"
    );
    assert!(RedisKv::new("not a url", Duration::from_secs(1), Duration::from_secs(1)).is_err());
}

#[tokio::test]
async fn qdrant_init_is_idempotent_validates_dimension_and_never_recreates() {
    let Some(base) = qdrant_url() else { return };
    let name = unique("rift_test_init");
    let idx = QdrantIndex::new(&base, &name, 4, None, Duration::from_secs(5)).unwrap();
    assert!(idx.health().await.is_err(), "missing collection reported");
    idx.ensure_collection().await.unwrap();
    idx.ensure_collection().await.unwrap();
    idx.health().await.unwrap();

    idx.upsert(
        &uuid_for(1),
        vec![1.0, 0.0, 0.0, 0.0],
        &payload("t1", "k1", unix_now() + 100),
    )
    .await
    .unwrap();
    // Re-init keeps data.
    idx.ensure_collection().await.unwrap();
    let hits = idx
        .search(&[1.0, 0.0, 0.0, 0.0], &filter("t1", unix_now()), 5, 0.9)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);

    // Wrong-dimension index over the same collection: refused, data untouched.
    let wrong = QdrantIndex::new(&base, &name, 8, None, Duration::from_secs(5)).unwrap();
    assert!(matches!(
        wrong.ensure_collection().await,
        Err(StoreError::Schema(_))
    ));
    assert!(matches!(
        idx.upsert(&uuid_for(2), vec![1.0, 0.0], &payload("t1", "k", 0))
            .await,
        Err(StoreError::Schema(_))
    ));
    let hits = idx
        .search(&[1.0, 0.0, 0.0, 0.0], &filter("t1", unix_now()), 5, 0.9)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1, "existing collection must not be recreated");
    drop_collection(&base, &name).await;
}

fn uuid_for(n: u128) -> String {
    uuid::Uuid::from_u128(n).to_string()
}

#[tokio::test]
async fn qdrant_filters_isolate_tenants_and_expiry() {
    let Some(base) = qdrant_url() else { return };
    let name = unique("rift_test_filter");
    let idx = QdrantIndex::new(&base, &name, 4, None, Duration::from_secs(5)).unwrap();
    idx.ensure_collection().await.unwrap();
    let now = unix_now();
    let v = vec![0.0, 1.0, 0.0, 0.0];
    idx.upsert(
        &uuid_for(1),
        v.clone(),
        &payload("tenant-a", "ka", now + 100),
    )
    .await
    .unwrap();
    idx.upsert(
        &uuid_for(2),
        v.clone(),
        &payload("tenant-b", "kb", now + 100),
    )
    .await
    .unwrap();
    idx.upsert(
        &uuid_for(3),
        v.clone(),
        &payload("tenant-a", "kexp", now.saturating_sub(10)),
    )
    .await
    .unwrap();

    let a = idx
        .search(&v, &filter("tenant-a", now), 10, 0.5)
        .await
        .unwrap();
    assert_eq!(a.len(), 1, "other tenant + expired excluded: {a:?}");
    assert_eq!(a[0].payload.exact_key, "ka");
    assert!(a[0].score > 0.99);
    let b = idx
        .search(&v, &filter("tenant-b", now), 10, 0.5)
        .await
        .unwrap();
    assert_eq!(
        b.iter()
            .map(|m| m.payload.exact_key.as_str())
            .collect::<Vec<_>>(),
        ["kb"]
    );
    assert!(
        idx.search(&v, &filter("tenant-z", now), 10, 0.0)
            .await
            .unwrap()
            .is_empty()
    );
    // Score threshold and payload filters (language) apply.
    assert!(
        idx.search(&[1.0, 0.0, 0.0, 0.0], &filter("tenant-a", now), 10, 0.5)
            .await
            .unwrap()
            .is_empty()
    );
    let mut other_lang = filter("tenant-a", now);
    other_lang.lang = "en".into();
    assert!(
        idx.search(&v, &other_lang, 10, 0.5)
            .await
            .unwrap()
            .is_empty()
    );

    idx.purge_expired(now).await.unwrap();
    idx.delete_tenant("tenant-b").await.unwrap();
    assert!(
        idx.search(&v, &filter("tenant-b", now), 10, 0.0)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        idx.search(&v, &filter("tenant-a", now), 10, 0.0)
            .await
            .unwrap()
            .len(),
        1
    );
    drop_collection(&base, &name).await;
}

fn req(user: &str) -> ChatCompletionRequest {
    serde_json::from_value(
        serde_json::json!({"model":"m1","messages":[{"role":"user","content":user}]}),
    )
    .unwrap()
}

fn resp(text: &str) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: "c1".into(),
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

#[tokio::test]
async fn full_engine_against_real_services() {
    let (Some(rurl), Some(qurl)) = (redis_url(), qdrant_url()) else {
        return;
    };
    let collection = unique("rift_test_engine");
    let version = unique("v");
    let kv = RedisKv::new(&rurl, Duration::from_secs(2), Duration::from_secs(1)).unwrap();
    let idx = QdrantIndex::new(&qurl, &collection, 64, None, Duration::from_secs(5)).unwrap();
    let embeddings = EmbeddingService::ready(Arc::new(HashEmbedder::new(64)), Default::default());
    let engine = CacheEngine::new(
        Arc::new(kv),
        Some(Arc::new(idx)),
        embeddings,
        CacheEngineConfig {
            semantic_threshold: 0.75,
            model_version: version.clone(),
            ..CacheEngineConfig::default()
        },
    );
    engine.initialize().await.unwrap();
    let ctx = |tenant: &str, q: &str| {
        CacheContext::from_request(
            TenantContext::development(TenantId::parse(tenant).unwrap()),
            &req(q),
            &version,
            TaskCategory::General,
        )
    };
    let (ta, tb) = (
        unique("ta").replace('_', "-"),
        unique("tb").replace('_', "-"),
    );

    let out = engine
        .store(
            &ctx(&ta, "Apa itu ownership di Rust?"),
            200,
            &resp("rahasia A"),
        )
        .await
        .unwrap();
    assert!(matches!(
        out,
        StoreOutcome::Stored {
            semantic_indexed: true,
            ..
        }
    ));

    match engine.lookup(&ctx(&ta, "Apa itu ownership di Rust?")).await {
        LookupOutcome::Hit(h) => assert_eq!(h.source, CacheSource::Exact),
        other => panic!("{other:?}"),
    }
    match engine
        .lookup(&ctx(&ta, "Jelaskan apa itu ownership di Rust"))
        .await
    {
        LookupOutcome::Hit(h) => {
            assert!(matches!(h.source, CacheSource::Semantic { .. }));
            assert_eq!(h.response.choices[0].message.content, "rahasia A");
        }
        other => panic!("{other:?}"),
    }
    // Cross-tenant: neither exact nor semantic.
    assert!(matches!(
        engine.lookup(&ctx(&tb, "Apa itu ownership di Rust?")).await,
        LookupOutcome::Miss(_)
    ));
    assert!(matches!(
        engine
            .lookup(&ctx(&tb, "Jelaskan apa itu ownership di Rust"))
            .await,
        LookupOutcome::Miss(_)
    ));

    let checks = engine.health().await;
    for name in ["redis", "qdrant", "embedding", "cache"] {
        assert_eq!(
            checks.iter().find(|c| c.name == name).unwrap().status,
            DependencyStatus::Healthy,
            "{name}: {checks:?}"
        );
    }
    // Invalidation removes both tiers.
    engine
        .invalidate_tenant(&TenantId::parse(&ta).unwrap())
        .await
        .unwrap();
    assert!(matches!(
        engine.lookup(&ctx(&ta, "Apa itu ownership di Rust?")).await,
        LookupOutcome::Miss(_)
    ));
    assert!(matches!(
        engine
            .lookup(&ctx(&ta, "Jelaskan apa itu ownership di Rust"))
            .await,
        LookupOutcome::Miss(_)
    ));
    drop_collection(&qurl, &collection).await;
}
