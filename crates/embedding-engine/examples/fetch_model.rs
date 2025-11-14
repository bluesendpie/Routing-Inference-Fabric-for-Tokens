//! Unduh dan verifikasi model embedding ke cache lokal (sekali jalan).
//! Pemakaian: `cargo run --release -p rift-embedding-engine --example fetch_model -- <model-id> <cache-dir>`

use rift_embedding_engine::{Embedder, EmbeddingModelKind, FastEmbedConfig, FastEmbedder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model: EmbeddingModelKind = args
        .next()
        .unwrap_or_else(|| "multilingual-e5-small".into())
        .parse()?;
    let dir = args.next().unwrap_or_else(|| "models/fastembed".into());
    println!(
        "model={} repo={} license={} cache={dir}",
        model.id(),
        model.hf_repo(),
        model.license()
    );
    let started = std::time::Instant::now();
    let embedder = FastEmbedder::load(&FastEmbedConfig::new(model, dir))?;
    let v = embedder.embed(&["Apa itu Rust?".to_owned(), "What is Rust?".to_owned()])?;
    println!(
        "ok: dim={} (expected {}) load+probe={:?} cosine(id,en)={:.3}",
        v[0].len(),
        model.dimension(),
        started.elapsed(),
        rift_embedding_engine::cosine(&v[0], &v[1])
    );
    Ok(())
}
