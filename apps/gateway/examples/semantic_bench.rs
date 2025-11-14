//! Benchmark semantic cache: pair-level threshold sweep (cosine, with/without
//! lexical guard) + end-to-end lookup against real Valkey/Qdrant. Markdown on stdout.
//!
//! Usage: semantic_bench <model-id> <cache-dir> <dataset.json> [redis-url qdrant-url threshold]

use std::sync::Arc;
use std::time::{Duration, Instant};

use rift_cache_engine::qdrant::QdrantIndex;
use rift_cache_engine::redis_kv::RedisKv;
use rift_cache_engine::{
    CacheContext, CacheEngine, CacheEngineConfig, LookupOutcome, MissReason, TaskCategory,
    TenantContext, TenantId,
};
use rift_common::api::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Role, Usage,
};
use rift_embedding_engine::{
    Embedder, EmbeddingModelKind, EmbeddingService, FastEmbedConfig, FastEmbedder, cosine,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Dataset {
    pairs: Vec<Pair>,
}

#[derive(Deserialize, Clone)]
struct Pair {
    category: String,
    lang: String,
    a: String,
    b: String,
    equivalent: bool,
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

fn request(user: &str, history: bool) -> ChatCompletionRequest {
    let mut messages = Vec::new();
    if history {
        messages.push(ChatMessage {
            role: Role::User,
            content: "Konteks sebelumnya".into(),
        });
        messages.push(ChatMessage {
            role: Role::Assistant,
            content: "Baik".into(),
        });
    }
    messages.push(ChatMessage {
        role: Role::User,
        content: user.into(),
    });
    ChatCompletionRequest {
        model: Some("bench".into()),
        messages,
        max_tokens: None,
        temperature: None,
        top_p: None,
        stream: false,
    }
}

fn response(text: &str) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: "bench".into(),
        object: "chat.completion".into(),
        created: 1,
        model: "bench".into(),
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model: EmbeddingModelKind = args.first().ok_or("model id")?.parse()?;
    let cache_dir = args.get(1).ok_or("cache dir")?.clone();
    let dataset: Dataset = serde_json::from_slice(&std::fs::read(args.get(2).ok_or("dataset")?)?)?;
    let pairs = dataset.pairs;

    let t0 = Instant::now();
    let mut cfg = FastEmbedConfig::new(model, &cache_dir);
    cfg.allow_download = false;
    let embedder = Arc::new(FastEmbedder::load(&cfg)?);
    println!(
        "## Model `{}` ({}, {} dim)\n",
        model.id(),
        model.license(),
        model.dimension()
    );
    println!(
        "Muat model + probe: {:.1} dtk. Dataset: {} pasangan ({} ekuivalen, {} berbeda).\n",
        t0.elapsed().as_secs_f64(),
        pairs.len(),
        pairs.iter().filter(|p| p.equivalent).count(),
        pairs.iter().filter(|p| !p.equivalent).count()
    );

    // --- Embedding latency (single query, as in a request) ---
    let mut single = Vec::new();
    let mut scores = Vec::new();
    for p in &pairs {
        let t = Instant::now();
        let va = embedder.embed(std::slice::from_ref(&p.a))?.remove(0);
        single.push(t.elapsed().as_secs_f64() * 1000.0);
        let vb = embedder.embed(std::slice::from_ref(&p.b))?.remove(0);
        scores.push(cosine(&va, &vb));
    }
    single.sort_by(f64::total_cmp);
    let texts: Vec<String> = pairs
        .iter()
        .flat_map(|p| [p.a.clone(), p.b.clone()])
        .collect();
    let t = Instant::now();
    let _ = embedder.embed(&texts)?;
    let batch_per_text = t.elapsed().as_secs_f64() * 1000.0 / texts.len() as f64;
    println!(
        "Latensi embedding (CPU, query tunggal): P50 {:.1} ms, P95 {:.1} ms, max {:.1} ms; batch: {:.1} ms/teks.\n",
        pct(&single, 0.5),
        pct(&single, 0.95),
        single.last().copied().unwrap_or(0.0),
        batch_per_text
    );

    // --- Score distributions ---
    let stats = |eq: bool| {
        let mut v: Vec<f32> = pairs
            .iter()
            .zip(&scores)
            .filter(|(p, _)| p.equivalent == eq)
            .map(|(_, s)| *s)
            .collect();
        v.sort_by(f32::total_cmp);
        v
    };
    let (pos, neg) = (stats(true), stats(false));
    println!(
        "Skor kosinus — ekuivalen: min {:.3}, median {:.3}, maks {:.3}; berbeda: min {:.3}, median {:.3}, **maks {:.3}**.\n",
        pos[0],
        pos[pos.len() / 2],
        pos[pos.len() - 1],
        neg[0],
        neg[neg.len() / 2],
        neg[neg.len() - 1]
    );

    // --- Threshold sweep ---
    println!(
        "| Threshold | TP | FP | FN | Precision | Recall | False-hit rate | +guard TP | FP | Precision | Recall | False-hit rate |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let guard_ok: Vec<bool> = pairs
        .iter()
        .map(|p| rift_cache_engine::guard::check(&p.a, &p.b).is_ok())
        .collect();
    let g_scores = |eq: bool| -> Vec<f32> {
        pairs
            .iter()
            .zip(&scores)
            .zip(&guard_ok)
            .filter(|((p, _), ok)| p.equivalent == eq && **ok)
            .map(|((_, s), _)| *s)
            .collect()
    };
    let (gpos, gneg) = (g_scores(true), g_scores(false));
    let n_pos = pos.len() as f64;
    let n_neg = neg.len() as f64;
    let prec = |tp: usize, fp: usize| {
        if tp + fp == 0 {
            f64::NAN
        } else {
            tp as f64 / (tp + fp) as f64
        }
    };
    let mut t = 0.80f32;
    while t < 0.9951 {
        let tp = pos.iter().filter(|s| **s >= t).count();
        let fp = neg.iter().filter(|s| **s >= t).count();
        let gtp = gpos.iter().filter(|s| **s >= t).count();
        let gfp = gneg.iter().filter(|s| **s >= t).count();
        println!(
            "| {:.2} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {} | {} | {:.3} | {:.3} | {:.3} |",
            t,
            tp,
            fp,
            pos.len() - tp,
            prec(tp, fp),
            tp as f64 / n_pos,
            fp as f64 / n_neg,
            gtp,
            gfp,
            prec(gtp, gfp),
            gtp as f64 / n_pos,
            gfp as f64 / n_neg
        );
        t += 0.01;
    }
    println!();
    println!(
        "Guard leksikal: menolak {} dari {} pasangan berbeda dan {} dari {} pasangan ekuivalen (terlepas dari skor).\n",
        neg.len() - gneg.len(),
        neg.len(),
        pos.len() - gpos.len(),
        pos.len()
    );
    let mut fps: Vec<(f32, &Pair)> = pairs
        .iter()
        .zip(&scores)
        .zip(&guard_ok)
        .filter(|((p, s), ok)| !p.equivalent && **s >= 0.90 && **ok)
        .map(|((p, s), _)| (*s, p))
        .collect();
    fps.sort_by(|x, y| y.0.total_cmp(&x.0));
    println!(
        "Pasangan berbeda yang LOLOS guard dengan skor >= 0.90 (false hit tersisa pada threshold rendah):\n"
    );
    for (s, p) in fps.iter().take(15) {
        println!(
            "- {:.3} [{}/{}] «{}» ≈ «{}»",
            s, p.category, p.lang, p.a, p.b
        );
    }
    println!();
    let mut low: Vec<(f32, &Pair)> = pairs
        .iter()
        .zip(&scores)
        .filter(|(p, _)| p.equivalent)
        .map(|(p, s)| (*s, p))
        .collect();
    low.sort_by(|x, y| x.0.total_cmp(&y.0));
    println!("5 paraphrase dengan skor terendah:\n");
    for (s, p) in low.iter().take(5) {
        println!("- {:.3} [{}] «{}» ≈ «{}»", s, p.lang, p.a, p.b);
    }
    println!();

    // --- End-to-end against real Valkey + Qdrant ---
    let (Some(redis_url), Some(qdrant_url), Some(threshold)) =
        (args.get(3), args.get(4), args.get(5))
    else {
        return Ok(());
    };
    let threshold: f32 = threshold.parse()?;
    let stamp = rift_cache_engine::unix_now();
    let collection = format!("rift_bench_{stamp}");
    let kv = RedisKv::new(redis_url, Duration::from_secs(2), Duration::from_secs(2))?;
    let index = QdrantIndex::new(
        qdrant_url,
        &collection,
        model.dimension(),
        None,
        Duration::from_secs(5),
    )?;
    let svc = EmbeddingService::ready(embedder.clone(), Default::default());
    let engine = CacheEngine::new(
        Arc::new(kv),
        Some(Arc::new(index)),
        svc,
        CacheEngineConfig {
            semantic_threshold: threshold,
            model_version: format!("bench-{stamp}"),
            ..CacheEngineConfig::default()
        },
    );
    engine.initialize().await?;
    let tenant = TenantContext::development(TenantId::parse("bench")?);
    let ctx = |user: &str, history: bool| {
        CacheContext::from_request(
            tenant.clone(),
            &request(user, history),
            &engine.config().model_version,
            TaskCategory::General,
        )
    };

    // Index every distinct query "a" with an answer that identifies it.
    let mut seen = std::collections::HashSet::new();
    for p in &pairs {
        if seen.insert(p.a.clone()) {
            engine
                .store(
                    &ctx(&p.a, false),
                    200,
                    &response(&format!("JAWABAN::{}", p.a)),
                )
                .await?;
        }
    }
    let (mut tp, mut fp, mut fnn, mut tn, mut other_entry) = (0, 0, 0, 0, 0);
    let mut lat = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for p in &pairs {
        let t = Instant::now();
        let out = engine.lookup(&ctx(&p.b, false)).await;
        lat.push(t.elapsed().as_secs_f64() * 1000.0);
        let got = match &out {
            LookupOutcome::Hit(h) => Some(h.response.choices[0].message.content.clone()),
            LookupOutcome::Miss(MissReason::Backend(e)) => {
                return Err(format!("backend error: {e}").into());
            }
            LookupOutcome::Miss(_) => None,
        };
        match (p.equivalent, got) {
            (true, Some(g)) if g == format!("JAWABAN::{}", p.a) => tp += 1,
            (true, Some(g)) => {
                other_entry += 1;
                notes.push(format!(
                    "hit ke entri dari pasangan lain (periksa manual; mungkin ekuivalen): «{}» → «{}»",
                    p.b,
                    g.trim_start_matches("JAWABAN::")
                ));
            }
            (true, None) => fnn += 1,
            (false, Some(g)) => {
                fp += 1;
                notes.push(format!(
                    "FALSE HIT: «{}» → «{}»",
                    p.b,
                    g.trim_start_matches("JAWABAN::")
                ));
            }
            (false, None) => tn += 1,
        }
    }
    lat.sort_by(f64::total_cmp);
    let mut exact_lat = Vec::new();
    for p in pairs.iter().take(40) {
        let t = Instant::now();
        let _ = engine.lookup(&ctx(&p.a, false)).await;
        exact_lat.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    exact_lat.sort_by(f64::total_cmp);
    // Same final question after prior turns must never be served semantically.
    let mut ctx_hits = 0;
    for p in pairs.iter().filter(|p| p.equivalent) {
        if matches!(engine.lookup(&ctx(&p.b, true)).await, LookupOutcome::Hit(_)) {
            ctx_hits += 1;
        }
    }
    // English paraphrase of an Indonesian entry must miss (language filter).
    let id_en = [
        ("Apa itu machine learning?", "What is machine learning?"),
        ("Apa itu API gateway?", "What is an API gateway?"),
    ];
    let mut xl_hits = 0;
    for (id, en) in id_en {
        if matches!(engine.lookup(&ctx(en, false)).await, LookupOutcome::Hit(h) if h.response.choices[0].message.content.contains(id))
        {
            xl_hits += 1;
        }
    }
    println!("### End-to-end (Valkey + Qdrant nyata, threshold {threshold})\n");
    println!(
        "TP {tp}, FP {fp} (hit pada pasangan berbeda), FN {fnn}, TN {tn}; hit ke entri lain pada pasangan ekuivalen: {other_entry}. \
         Precision {:.3}, recall {:.3}, false-hit rate {:.3}.\n",
        prec(tp, fp),
        tp as f64 / n_pos,
        fp as f64 / n_neg
    );
    println!(
        "Latensi lookup semantik end-to-end (embedding + Qdrant + Valkey): P50 {:.1} ms, P95 {:.1} ms, maks {:.1} ms (n={}).",
        pct(&lat, 0.5),
        pct(&lat, 0.95),
        lat.last().copied().unwrap_or(0.0),
        lat.len()
    );
    println!(
        "Latensi exact hit (Valkey saja): P50 {:.2} ms, P95 {:.2} ms (n={}).\n",
        pct(&exact_lat, 0.5),
        pct(&exact_lat, 0.95),
        exact_lat.len()
    );
    println!(
        "Request multi-turn (context-dependent) yang di-hit semantik: {ctx_hits} dari {} (harus 0).",
        pos.len()
    );
    println!(
        "Hit lintas-bahasa: {xl_hits} dari {} (harus 0).\n",
        id_en.len()
    );
    for n in notes {
        println!("- {n}");
    }
    // Remove only the collection this benchmark created.
    let _ = http_delete(&format!(
        "{}/collections/{}",
        qdrant_url.trim_end_matches('/'),
        collection
    ))
    .await;
    Ok(())
}

async fn http_delete(url: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Minimal HTTP DELETE; avoids adding an HTTP client dependency to the gateway.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let rest = url.strip_prefix("http://").ok_or("http only")?;
    let (host, path) = rest.split_once('/').ok_or("path")?;
    let mut stream = tokio::net::TcpStream::connect(host).await?;
    stream
        .write_all(
            format!("DELETE /{path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .await?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await?;
    Ok(())
}
