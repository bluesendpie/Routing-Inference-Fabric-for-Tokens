# RIFT — Routing & Inference Fabric for Tokens

Infrastruktur inferensi AI hibrida (Local + Cloud) berbasis Rust dan Docker. Tujuan: mengurangi inferensi yang tidak perlu (exact + semantic cache), memilih model secara adaptif, serta mengoptimalkan latensi, biaya cloud, dan pemakaian hardware tanpa mengorbankan kualitas.

> **Status: Batch 2 (Intelligence & Hybrid Inference).** Gateway Axum, cache (Valkey + Qdrant/FastEmbed), router adaptif Rust, registry model, adapter inferensi terpadu, jalur lokal (llama.cpp) dan cloud (LiteLLM), streaming SSE, fallback, breaker, dan estimasi biaya sudah ada dan diuji dengan mock serta layanan nyata. **Belum terverifikasi:** GPU (driver host terlalu lama), model kerja GGUF (menunggu persetujuan), OpenRouter nyata (tanpa kredensial). Akurasi router belum dibenchmark. Lihat [docs/STATUS.md](docs/STATUS.md) dan [docs/inference.md](docs/inference.md).

## Menjalankan
Prasyarat: Docker Desktop. Host tidak perlu Rust.
```
# 1. Unduh model embedding sekali (±470 MB, disimpan di ./models/fastembed, di luar Git)
docker compose --profile tools run --rm model-fetch

# 2. Infrastruktur cache saja
docker compose up -d valkey qdrant

# 3. Seluruh stack (gateway menunggu valkey & qdrant sehat)
docker compose up -d --build

curl http://127.0.0.1:8080/health/live
curl http://127.0.0.1:8080/health/ready
```
Model ±6 dtk dimuat setelah start; selama itu readiness `not_ready` (embedding `unavailable`). Konfigurasi opsional: salin `.env.example` ke `.env`.

### Inferensi hibrida (opsional, nonaktif secara default)
```
# Lokal (CPU): letakkan model GGUF di ./models/gguf (di luar Git), set RIFT_LLAMA_MODEL_FILE / RIFT_LLAMA_CTX
docker compose --profile local-cpu up -d llama-cpu
# Cloud: isi OPENROUTER_API_KEY, LITELLM_MASTER_KEY, RIFT_OPENROUTER_MODEL di .env (jangan di-commit)
docker compose --profile cloud up -d litellm      # uji tanpa kredensial: RIFT_LITELLM_CONFIG=config.mock.yaml
RIFT_INFERENCE_ENABLED=true docker compose up -d gateway
```
Profil `local-gpu` tersedia tetapi **belum berfungsi** pada driver NVIDIA 531.97 (lihat docs/inference.md). Gateway tetap hidup tanpa layanan inferensi (readiness `degraded`).

Build & tes (tanpa Rust di host):
```
docker build -t rift-rust-dev:1.100.1 -f deployment/docker/rust-dev.Dockerfile deployment/docker
docker run --rm --network rift_rift-internal -e RIFT_TEST_REDIS_URL=redis://valkey:6379 -e RIFT_TEST_QDRANT_URL=http://qdrant:6333 -e RIFT_TEST_MODEL_DIR=/src/models/fastembed -v "<repo>:/src" -v rift-cargo-registry:/usr/local/cargo/registry -v rift-target:/target -e CARGO_TARGET_DIR=/target -w /src rift-rust-dev:1.100.1 cargo test --workspace
```

## Endpoint
| Endpoint | Keterangan |
|---|---|
| `GET /health/live` | Liveness (tidak memeriksa dependensi) |
| `GET /health/ready` | Readiness: gateway, redis, qdrant, embedding, cache; status `healthy/degraded/unavailable/disabled`; 503 bila dependensi wajib mati |
| `POST /v1/chat/completions` | Kompatibel OpenAI (JSON atau `stream:true` SSE). Hit cache → 200; miss → dirutekan ke lokal/cloud (header `x-rift-route|model|provider|reason|...`); inferensi nonaktif → `501 not_implemented` |
| `GET /v1/rift/status` | Keadaan nyata routing/runtime: model, ketersediaan, circuit, resource, counter (tanpa konten prompt; belum terautentikasi) |

## Cache
- **Exact**: Valkey (protokol Redis), kunci SHA-256 atas tenant+model+versi+system prompt+parameter+pesan, TTL.
- **Semantic**: Qdrant, model `paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 384 dim, Indonesia+Inggris), threshold **0,96** hasil benchmark ([docs/benchmarks/semantic-cache.md](docs/benchmarks/semantic-cache.md)). Konservatif: recall rendah, 0 false hit pada dataset evaluasi (kecil).
- Tenant: tenant dev internal (`RIFT_DEV_TENANT_ID`); header klien tidak dipercaya sampai ada autentikasi (Batch 3).

## Konfigurasi (env `RIFT_*`)
| Variabel | Default | Keterangan |
|---|---|---|
| `RIFT_CACHE_ENABLED` | `true` | Matikan seluruh subsistem cache |
| `RIFT_REDIS_URL` | `redis://127.0.0.1:6379` | Rahasia; tidak dicetak di log |
| `RIFT_REDIS_CONNECT_TIMEOUT_MS` / `RIFT_REDIS_OP_TIMEOUT_MS` | 1000 / 500 | |
| `RIFT_CACHE_EXACT_TTL_SECS` | 3600 | TTL entri |
| `RIFT_CACHE_VOLATILE_TTL_SECS` | 0 | Query volatil ("hari ini", "terbaru"); 0 = tidak di-cache |
| `RIFT_CACHE_MAX_ENTRY_BYTES` | 262144 | Entri lebih besar ditolak |
| `RIFT_CACHE_MODEL_VERSION` | `v1` | Ubah untuk membatalkan seluruh cache lama |
| `RIFT_CACHE_PURGE_INTERVAL_SECS` | 300 | Pembersihan vektor kedaluwarsa |
| `RIFT_SEMANTIC_CACHE_ENABLED` / `RIFT_SEMANTIC_CACHE_REQUIRED` | `true` / `true` | Required: Qdrant/embedding mati → `not_ready` |
| `RIFT_SEMANTIC_THRESHOLD` | `0.96` | Cosine minimum |
| `RIFT_QDRANT_URL` / `RIFT_QDRANT_API_KEY` / `RIFT_QDRANT_COLLECTION` / `RIFT_QDRANT_TIMEOUT_MS` | `http://127.0.0.1:6333` / – / `rift_semantic_cache` / 1000 | |
| `RIFT_EMBEDDING_MODEL` | `paraphrase-multilingual-minilm-l12-v2` | atau `multilingual-e5-small` |
| `RIFT_EMBEDDING_CACHE_DIR` | `models/fastembed` | Lokasi model (persisten, di luar Git) |
| `RIFT_EMBEDDING_THREADS` / `RIFT_EMBEDDING_MAX_CONCURRENCY` / `RIFT_EMBEDDING_TIMEOUT_MS` | 2 / 2 / 5000 | CPU konservatif |
| `RIFT_EMBEDDING_ALLOW_DOWNLOAD` | `true` (compose: `false`) | |
| `RIFT_HEALTH_TIMEOUT_MS` | 1000 | Batas tiap pengecekan readiness |
| `RIFT_DEDUP_TIMEOUT_MS` / `RIFT_DEDUP_MAX_INFLIGHT` | 10000 / 1024 | Single-flight |
| `RIFT_DEV_TENANT_ID` | `dev-local` | Tenant tepercaya sementara |
| `RIFT_INFERENCE_ENABLED` | `false` | Aktifkan routing + inferensi (selain itu miss → 501) |
| `RIFT_MODELS_FILE` | `configs/models.json` | Registry model (harga opsional; tak ada harga = tidak tersedia) |
| `RIFT_LLAMA_URL` / `RIFT_LITELLM_URL` / `RIFT_LITELLM_API_KEY` | – / – / – | Backend; kunci adalah rahasia |
| `RIFT_TENANT_CLOUD_ALLOWED` / `RIFT_SENSITIVE_TO_CLOUD` | `true` / `false` | Kebijakan tenant; konten sensitif tidak ke cloud |
| `RIFT_PREFER_LOCAL_UP_TO` | `medium` | Kompleksitas tertinggi yang diutamakan lokal |
| `RIFT_MAX_ATTEMPTS` / `RIFT_MAX_COST_USD_PER_REQUEST` / `RIFT_STRICT_CAPABILITY` | 2 / – / `false` | Fallback berbatas, batas biaya estimasi cloud |
| `RIFT_LOCAL_MAX_CONCURRENT` / `RIFT_LOCAL_MAX_QUEUE` / `RIFT_INFERENCE_TIMEOUT_MS` | 1 / 8 / 60000 | Konkurensi dan timeout (daftar lengkap: docs/inference.md) |

## Struktur
`apps/gateway` (Axum + hub inferensi) · `crates/common` · `crates/embedding-engine` · `crates/cache-engine` · `crates/routing-engine` · `crates/inference-adapter` · `configs/` · `benchmarks/` · `deployment/` (docker, litellm) · `docs/`

Dokumentasi: [Status](docs/STATUS.md) · [Arsitektur](docs/architecture/overview.md) · [Keputusan](docs/architecture/decisions.md) · [Rencana](docs/IMPLEMENTATION_PLAN.md) · [Inferensi](docs/inference.md) · [Benchmark cache](docs/benchmarks/semantic-cache.md) · [Benchmark overhead](docs/benchmarks/inference-overhead.md)
