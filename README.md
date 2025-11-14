# RIFT — Routing & Inference Fabric for Tokens

Infrastruktur inferensi AI hibrida yang dibangun di atas Rust dan Docker. RIFT memilih model secara adaptif antara inferensi lokal dan cloud, menekan biaya lewat cache berlapis (exact + semantic), dan mengoptimalkan latensi tanpa mengorbankan kualitas respons.

> **Status saat ini: Batch 2 — Intelligence & Hybrid Inference**
> Gateway, cache, router adaptif, dan jalur inferensi lokal/cloud sudah berjalan dan diuji.
> Lihat [docs/STATUS.md](docs/STATUS.md) untuk detail lengkap.

---

## Cara Menjalankan

**Prasyarat:** Docker Desktop saja. Rust tidak perlu diinstal di host.

```bash
# 1. Unduh model embedding (±470 MB, hanya sekali, disimpan di luar Git)
docker compose --profile tools run --rm model-fetch

# 2. Jalankan infrastruktur cache saja
docker compose up -d valkey qdrant

# 3. Jalankan seluruh stack
docker compose up -d --build

# Cek status
curl http://127.0.0.1:8080/health/live
curl http://127.0.0.1:8080/health/ready
```

> Model embedding butuh sekitar 6 detik untuk dimuat setelah start. Selama itu, endpoint `/health/ready` akan mengembalikan `not_ready`. Setelah siap, gateway langsung menerima request.

Konfigurasi tambahan: salin `.env.example` ke `.env` dan sesuaikan nilainya.

---

## Inferensi Hibrida (Opsional)

Inferensi nonaktif secara default. Aktifkan sesuai kebutuhan:

```bash
# Lokal via CPU — letakkan file GGUF di ./models/gguf, lalu:
docker compose --profile local-cpu up -d llama-cpu

# Cloud via OpenRouter — isi kredensial di .env, lalu:
docker compose --profile cloud up -d litellm

# Aktifkan routing di gateway
RIFT_INFERENCE_ENABLED=true docker compose up -d gateway
```

> Profil `local-gpu` tersedia tetapi belum berfungsi pada driver NVIDIA 531.97. Lihat [docs/inference.md](docs/inference.md).
> Tanpa layanan inferensi aktif, gateway tetap hidup dengan status `degraded` dan melayani hit cache seperti biasa.

---

## Endpoint

| Endpoint | Fungsi |
|---|---|
| `GET /health/live` | Liveness — gateway hidup atau tidak |
| `GET /health/ready` | Readiness — cek semua dependensi; `503` jika ada yang kritis mati |
| `POST /v1/chat/completions` | Kompatibel OpenAI. Cache hit → respons langsung; miss → diarahkan ke lokal atau cloud |
| `GET /v1/rift/status` | Status runtime: model, ketersediaan, circuit breaker, counter — tanpa isi prompt |

Request ke `/v1/chat/completions` mendukung JSON biasa maupun streaming SSE (`"stream": true`). Header respons menyertakan informasi routing: `x-rift-route`, `x-rift-model`, `x-rift-provider`, dan lainnya.

---

## Cara Kerja Cache

RIFT menggunakan dua lapis cache sebelum meneruskan request ke model:

**Exact Cache** menggunakan Valkey (kompatibel Redis). Key dibuat dari kombinasi tenant, model, versi, system prompt, parameter, dan isi pesan — di-hash SHA-256. Cocok untuk request yang identik persis.

**Semantic Cache** menggunakan Qdrant dengan model embedding `paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 384 dimensi, mendukung Bahasa Indonesia dan Inggris). Threshold cosine 0,96 — cukup konservatif untuk memastikan nol false hit pada dataset evaluasi. Detail benchmark ada di [docs/benchmarks/semantic-cache.md](docs/benchmarks/semantic-cache.md).

---

## Konfigurasi

Semua variabel konfigurasi diawali `RIFT_`. Salin `.env.example` ke `.env` untuk mulai. Nilai sensitif (API key, URL backend) tidak boleh di-commit.

### Server

| Variabel | Default | Keterangan |
|---|---|---|
| `RIFT_HOST` | `127.0.0.1` | Alamat bind gateway |
| `RIFT_PORT` | `8080` | Port gateway |
| `RIFT_LOG` | `info` | Level log |
| `RIFT_LOG_FORMAT` | `pretty` | Format log (`pretty` atau `json`) |

### Cache

| Variabel | Default | Keterangan |
|---|---|---|
| `RIFT_CACHE_ENABLED` | `true` | Nonaktifkan seluruh cache sekaligus |
| `RIFT_REDIS_URL` | `redis://127.0.0.1:6379` | URL Valkey/Redis |
| `RIFT_CACHE_EXACT_TTL_SECS` | `3600` | TTL entri exact cache |
| `RIFT_CACHE_VOLATILE_TTL_SECS` | `0` | TTL untuk query volatil ("hari ini", "terbaru"); `0` = tidak di-cache |
| `RIFT_CACHE_MAX_ENTRY_BYTES` | `262144` | Entri lebih besar dari ini ditolak |
| `RIFT_CACHE_MODEL_VERSION` | `v1` | Ubah untuk invalidasi seluruh cache lama |
| `RIFT_SEMANTIC_CACHE_ENABLED` | `true` | Aktif/nonaktif semantic cache |
| `RIFT_SEMANTIC_THRESHOLD` | `0.96` | Minimum cosine similarity |
| `RIFT_QDRANT_URL` | `http://127.0.0.1:6333` | URL Qdrant |
| `RIFT_EMBEDDING_MODEL` | `paraphrase-multilingual-minilm-l12-v2` | Model embedding |
| `RIFT_EMBEDDING_CACHE_DIR` | `models/fastembed` | Lokasi model di disk |

### Inferensi & Routing

| Variabel | Default | Keterangan |
|---|---|---|
| `RIFT_INFERENCE_ENABLED` | `false` | Aktifkan routing + inferensi |
| `RIFT_MODELS_FILE` | `configs/models.json` | Registry model dan harga |
| `RIFT_PREFER_LOCAL_UP_TO` | `medium` | Kompleksitas tertinggi yang diutamakan ke lokal |
| `RIFT_TENANT_CLOUD_ALLOWED` | `true` | Izinkan routing ke cloud |
| `RIFT_SENSITIVE_TO_CLOUD` | `false` | Blokir konten sensitif ke cloud |
| `RIFT_MAX_ATTEMPTS` | `2` | Maksimal percobaan fallback |
| `RIFT_MAX_COST_USD_PER_REQUEST` | — | Batas estimasi biaya cloud per request |
| `RIFT_LOCAL_MAX_CONCURRENT` | `1` | Konkurensi inferensi lokal |
| `RIFT_INFERENCE_TIMEOUT_MS` | `60000` | Timeout inferensi |
| `RIFT_LLAMA_URL` | — | URL llama.cpp server |
| `RIFT_LITELLM_URL` | — | URL LiteLLM proxy |

---

## Build & Test

Semua berjalan di dalam container — tidak perlu toolchain Rust di host:

```bash
# Build image dev
docker build -t rift-rust-dev:1.100.1 -f deployment/docker/rust-dev.Dockerfile deployment/docker

# Jalankan seluruh test suite
docker run --rm \
  --network rift_rift-internal \
  -e RIFT_TEST_REDIS_URL=redis://valkey:6379 \
  -e RIFT_TEST_QDRANT_URL=http://qdrant:6333 \
  -e RIFT_TEST_MODEL_DIR=/src/models/fastembed \
  -v "<path-repo>:/src" \
  -v rift-cargo-registry:/usr/local/cargo/registry \
  -v rift-target:/target \
  -e CARGO_TARGET_DIR=/target \
  -w /src \
  rift-rust-dev:1.100.1 \
  cargo test --workspace
```

---

## Struktur Proyek

```
apps/gateway          — HTTP gateway (Axum) + hub inferensi
crates/
  common              — Tipe dan utilitas bersama
  embedding-engine    — FastEmbed, pooling, cache model
  cache-engine        — Exact (Valkey) + semantic (Qdrant)
  routing-engine      — Router adaptif, classifier, circuit breaker
  inference-adapter   — Abstraksi llama.cpp + LiteLLM
configs/              — Model registry, LiteLLM config
benchmarks/           — Script benchmark
deployment/           — Dockerfile, compose, litellm config
docs/                 — Dokumentasi detail
```

---

## Dokumentasi

- [Status & Keterbatasan](docs/STATUS.md)
- [Arsitektur](docs/architecture/overview.md)
- [Keputusan Desain](docs/architecture/decisions.md)
- [Rencana Implementasi](docs/IMPLEMENTATION_PLAN.md)
- [Inferensi Hibrida](docs/inference.md)
- [Benchmark Semantic Cache](docs/benchmarks/semantic-cache.md)
- [Benchmark Inference Overhead](docs/benchmarks/inference-overhead.md)
