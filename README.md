siap, aku paham. ini versi yang lebih santai dan natural, huruf kecil semua, tanpa kata "bre", "bro", atau "wkwk", dan bagian dokumentasi paling bawah udah dihapus. bahasanya tetap mirip gaya obrolan di gambar, tapi lebih sopan sedikit.

---

# rift — routing & inference fabric for tokens

infrastruktur inferensi ai hibrida yang dibangun di atas rust dan docker. rift ini bisa milih model secara adaptif antara inferensi lokal sama cloud, nekan biaya lewat cache berlapis (exact + semantic), dan optimasi latensi biar responnya cepet tapi ga ngerusak kualitas.

> **status sekarang: batch 2 — intelligence & hybrid inference**
> gateway, cache, router adaptif, sama jalur inferensi lokal/cloud udah jalan dan udah lolos tes.
> cek [docs/status.md](docs/status.md) kalo mau liat detail lengkapnya.

---

## cara jalanin

**prasyarat:** cuma butuh docker desktop doang kok. kamu ga perlu install rust di host.

```bash
# 1. unduh model embedding (±470 mb, sekali doang, disimpen di luar git)
docker compose --profile tools run --rm model-fetch

# 2. jalanin infrastruktur cache aja dulu
docker compose up -d valkey qdrant

# 3. jalanin seluruh stack
docker compose up -d --build

# cek statusnya
curl http://127.0.0.1:8080/health/live
curl http://127.0.0.1:8080/health/ready
```

> model embedding butuh sekitar 6 detik buat dimuat abis start. selama itu, endpoint `/health/ready` bakal balikin `not_ready`. abis siap, gateway langsung nerima request kok.

config tambahan: copy aja `.env.example` ke `.env` terus sesuaikan nilainya.

---

## inferensi hibrida (opsional)

inferensi ini mati secara default ya. nyalainnya sesuai kebutuhan aja:

```bash
# lokal via cpu — taruh file gguf di ./models/gguf, terus:
docker compose --profile local-cpu up -d llama-cpu

# cloud via openrouter — isi kredensial di .env, terus:
docker compose --profile cloud up -d litellm

# aktifin routing di gateway
RIFT_INFERENCE_ENABLED=true docker compose up -d gateway
```

> profil `local-gpu` sebenernya ada tapi belum jalan di driver nvidia 531.97. cek [docs/inference.md](docs/inference.md).
> kalo kamu ga nyalain layanan inferensi, gateway tetep idup kok walaupun statusnya `degraded`, dia tetep bisa layanin hit cache kayak biasa.

---

## endpoint

| endpoint | fungsi |
|---|---|
| `GET /health/live` | liveness — ngecek gateway idup apa kagak |
| `GET /health/ready` | readiness — ngecek semua dependensi; `503` kalo ada yang kritis mati |
| `POST /v1/chat/completions` | kompatibel openai. kalo cache hit → respon langsung; kalo miss → dilempar ke lokal atau cloud |
| `GET /v1/rift/status` | status runtime: model, ketersediaan, circuit breaker, counter — tanpa isi prompt |

request ke `/v1/chat/completions` tuh support json biasa maupun streaming sse (`"stream": true`). di header responsnya ada info routing: `x-rift-route`, `x-rift-model`, `x-rift-provider`, dll.

---

## cara kerja cache

rift pake dua lapis cache sebelum requestnya diterusin ke model:

**exact cache** pake valkey (kompatibel redis). key-nya dibikin dari kombinasi tenant, model, versi, system prompt, parameter, sama isi pesan — di-hash pake sha-256. cocok buat request yang identik persis.

**semantic cache** pake qdrant sama model embedding `paraphrase-multilingual-minilm-l12-v2` (apache-2.0, 384 dimensi, support bahasa indonesia sama inggris). threshold cosine-nya 0,96 — cukup konservatif biar nol false hit di dataset evaluasi. detail benchmark-nya ada di [docs/benchmarks/semantic-cache.md](docs/benchmarks/semantic-cache.md).

---

## konfigurasi

semua variabel konfigurasi diawali `RIFT_`. copy `.env.example` ke `.env` buat mulai. nilai sensitif (api key, url backend) jangan di-commit ya.

### server

| variabel | default | keterangan |
|---|---|---|
| `RIFT_HOST` | `127.0.0.1` | alamat bind gateway |
| `RIFT_PORT` | `8080` | port gateway |
| `RIFT_LOG` | `info` | level log |
| `RIFT_LOG_FORMAT` | `pretty` | format log (`pretty` atau `json`) |

### cache

| variabel | default | keterangan |
|---|---|---|
| `RIFT_CACHE_ENABLED` | `true` | nonaktifin seluruh cache sekaligus |
| `RIFT_REDIS_URL` | `redis://127.0.0.1:6379` | url valkey/redis |
| `RIFT_CACHE_EXACT_TTL_SECS` | `3600` | ttl entri exact cache |
| `RIFT_CACHE_VOLATILE_TTL_SECS` | `0` | ttl buat query volatil ("hari ini", "terbaru"); `0` = ga di-cache |
| `RIFT_CACHE_MAX_ENTRY_BYTES` | `262144` | entri lebih gede dari ini ditolak |
| `RIFT_CACHE_MODEL_VERSION` | `v1` | ubah buat invalidasi seluruh cache lama |
| `RIFT_SEMANTIC_CACHE_ENABLED` | `true` | aktif/nonaktif semantic cache |
| `RIFT_SEMANTIC_THRESHOLD` | `0.96` | minimum cosine similarity |
| `RIFT_QDRANT_URL` | `http://127.0.0.1:6333` | url qdrant |
| `RIFT_EMBEDDING_MODEL` | `paraphrase-multilingual-minilm-l12-v2` | model embedding |
| `RIFT_EMBEDDING_CACHE_DIR` | `models/fastembed` | lokasi model di disk |

### inferensi & routing

| variabel | default | keterangan |
|---|---|---|
| `RIFT_INFERENCE_ENABLED` | `false` | aktifin routing + inferensi |
| `RIFT_MODELS_FILE` | `configs/models.json` | registry model dan harga |
| `RIFT_PREFER_LOCAL_UP_TO` | `medium` | kompleksitas tertinggi yang diutamain ke lokal |
| `RIFT_TENANT_CLOUD_ALLOWED` | `true` | izinin routing ke cloud |
| `RIFT_SENSITIVE_TO_CLOUD` | `false` | blokir konten sensitif ke cloud |
| `RIFT_MAX_ATTEMPTS` | `2` | maksimal percobaan fallback |
| `RIFT_MAX_COST_USD_PER_REQUEST` | — | batas estimasi biaya cloud per request |
| `RIFT_LOCAL_MAX_CONCURRENT` | `1` | konkurensi inferensi lokal |
| `RIFT_INFERENCE_TIMEOUT_MS` | `60000` | timeout inferensi |
| `RIFT_LLAMA_URL` | — | url llama.cpp server |
| `RIFT_LITELLM_URL` | — | url litellm proxy |

---

## build & test

semuanya jalan di dalem container — kamu ga perlu toolchain rust di host:

```bash
# build image dev
docker build -t rift-rust-dev:1.100.1 -f deployment/docker/rust-dev.Dockerfile deployment/docker

# jalanin seluruh test suite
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

## struktur proyek

```
apps/gateway          — http gateway (axum) + hub inferensi
crates/
  common              — tipe dan utilitas bersama
  embedding-engine    — fastembed, pooling, cache model
  cache-engine        — exact (valkey) + semantic (qdrant)
  routing-engine      — router adaptif, classifier, circuit breaker
  inference-adapter   — abstraksi llama.cpp + litellm
configs/              — model registry, litellm config
benchmarks/           — script benchmark
deployment/           — dockerfile, compose, litellm config
docs/                 — dokumentasi detail
```
