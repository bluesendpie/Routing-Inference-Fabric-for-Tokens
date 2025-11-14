//! Tests with the real ONNX models. Run only when `RIFT_TEST_MODEL_DIR` points
//! at a populated model cache (no download is attempted).

use rift_embedding_engine::{
    Embedder, EmbeddingModelKind, EmbeddingService, FastEmbedConfig, FastEmbedder, cosine,
};
use std::sync::Arc;

fn model_dir() -> Option<String> {
    let v = std::env::var("RIFT_TEST_MODEL_DIR").ok();
    if v.is_none() {
        println!("SKIP: RIFT_TEST_MODEL_DIR not set");
    }
    v
}

fn load(kind: EmbeddingModelKind, dir: &str) -> FastEmbedder {
    let mut cfg = FastEmbedConfig::new(kind, dir);
    cfg.allow_download = false;
    FastEmbedder::load(&cfg).expect("model loads from local cache")
}

#[test]
fn real_models_have_expected_dimension_and_are_normalized() {
    let Some(dir) = model_dir() else { return };
    for kind in EmbeddingModelKind::ALL {
        let m = load(kind, &dir);
        let v = m
            .embed(&["Apa itu Rust?".into(), "What is Rust?".into()])
            .unwrap();
        assert_eq!(v.len(), 2);
        for e in &v {
            assert_eq!(e.len(), kind.dimension(), "{}", kind.id());
            let norm = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "{} norm {norm}", kind.id());
        }
        // Batch result equals single result (batching must not change vectors).
        let single = m.embed(&["Apa itu Rust?".into()]).unwrap();
        assert!(cosine(&single[0], &v[0]) > 0.999);
    }
}

#[test]
fn real_model_separates_related_from_unrelated_in_both_languages() {
    let Some(dir) = model_dir() else { return };
    let m = load(EmbeddingModelKind::ParaphraseMultilingualMiniLmL12V2, &dir);
    let v = m
        .embed(&[
            "Bagaimana cara membuat container Docker?".into(),
            "Cara membuat sebuah container Docker bagaimana ya?".into(),
            "Resep nasi goreng yang enak".into(),
            "How do I create a Docker container?".into(),
            "What is a good fried rice recipe?".into(),
        ])
        .unwrap();
    assert!(cosine(&v[0], &v[1]) > 0.9, "id paraphrase");
    assert!(cosine(&v[0], &v[2]) < 0.5, "id unrelated");
    assert!(cosine(&v[3], &v[4]) < 0.5, "en unrelated");
    assert!(cosine(&v[0], &v[3]) > 0.8, "cross-lingual same meaning");
}

#[test]
fn missing_model_with_downloads_disabled_fails_cleanly() {
    let dir = std::env::temp_dir().join("rift-empty-model-cache");
    let mut cfg = FastEmbedConfig::new(EmbeddingModelKind::MultilingualE5Small, &dir);
    cfg.allow_download = false;
    let err = FastEmbedder::load(&cfg).unwrap_err();
    assert!(err.to_string().contains("downloads are disabled"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn service_embeds_real_batches_without_blocking_runtime() {
    let Some(dir) = model_dir() else { return };
    let m = Arc::new(load(
        EmbeddingModelKind::ParaphraseMultilingualMiniLmL12V2,
        &dir,
    ));
    let svc = EmbeddingService::ready(m, Default::default());
    let texts: Vec<String> = (0..16).map(|i| format!("kalimat uji nomor {i}")).collect();
    let vectors = svc.embed(texts).await.unwrap();
    assert_eq!(vectors.len(), 16);
    assert!(vectors.iter().all(|v| v.len() == 384));
}
