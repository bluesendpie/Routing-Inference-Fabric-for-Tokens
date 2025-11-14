# Arsitektur RIFT

Tiga bidang (plane). Setelah Batch 2, Control Plane memiliki gateway, cache, router adaptif, dan hub eksekusi; Execution Plane memiliki llama.cpp (CPU terverifikasi) dan LiteLLM (diverifikasi dengan mock). Rincian operasional: [../inference.md](../inference.md).

| Plane | Komponen | Status |
|---|---|---|
| Control (Rust) | API Gateway (Axum), Cache Coordinator (`cache-engine`) | **Implemented** |
| Control (Rust) | Adaptive Router, registry model, Cost Estimator, Resource Monitor (`routing-engine`); orkestrasi eksekusi, breaker, gate, fallback (`gateway::inference`) | **Implemented** (klasifikasi belum dibenchmark) |
| Control (Rust) | Policy Engine terpisah, Quality Evaluator, autentikasi | Not Implemented (Batch 3) |
| Execution | llama.cpp lokal (CPU), LiteLLM → cloud via `inference-adapter` | **Implemented**; GPU diblokir driver; model kerja & OpenRouter nyata belum diverifikasi |
| Execution | Speculative decoding | Not Implemented (Batch 4) |
| Data & Observability | Valkey (exact cache), Qdrant (semantic), FastEmbed (embedding), tracing | **Implemented**; Prometheus/Grafana Not Implemented |

## Batas modul
- `crates/common`: konfigurasi env `RIFT_*` (server, log, cache; rahasia dibungkus `Secret` agar tidak muncul di `Debug`) dan tipe kawat API (health, readiness, error, chat completions). Tanpa dependensi framework HTTP.
- `crates/embedding-engine`: trait `Embedder` (sinkron, CPU), `FastEmbedder` (ONNX, fitur `fastembed`), `EmbeddingService` (async: model dimuat sekali di background, inferensi di `spawn_blocking`, semaphore + timeout, health). Registry model (`EmbeddingModelKind`).
- `crates/cache-engine`: seluruh logika cache.
  - `context`: `CacheContext` (identitas request: tenant, model+versi, system prompt, parameter, percakapan, bahasa) dan derivasi kunci.
  - `kv` / `redis_kv` / `memory`: abstraksi `KvStore`; implementasi Redis/Valkey (koneksi lazy + reconnect, timeout tiap operasi) dan in-memory (tes, dengan injeksi kegagalan).
  - `vector` / `qdrant` / `memory`: abstraksi `VectorIndex`; Qdrant via REST; filter wajib.
  - `policy`: kelayakan lookup dan admission (tipe data sensitif, volatil, stream, respons gagal).
  - `validation`: validasi ulang setiap entri terhadap konteks sekarang.
  - `guard`: veto leksikal untuk hit semantik.
  - `dedup`: `SingleFlight`.
  - `engine`: `CacheEngine` (lookup, store, invalidate, health, purge).
- `crates/routing-engine` (tanpa I/O kecuali probe `/proc`): `analysis` (profil request), `registry` (model JSON), `router` (filter keras + ranking → `RoutingDecision`), `cost` (estimasi vs record aktual), `resource` (snapshot + probe host).
- `crates/inference-adapter`: trait `InferenceBackend` (health, models, chat, chat_stream), `OpenAiBackend` (llama.cpp/LiteLLM/generik; parser SSE), `MockBackend`, `InferenceError` (kode stabil, `is_retryable`, `counts_against_backend`).
- `apps/gateway`: router + middleware (lib), handler tipis, `bootstrap` (membangun cache dan hub dari konfigurasi), `inference/` (`InferenceHub`: ketersediaan, `Breaker`, `Gate`, eksekusi+fallback, `sse`), `routes/status`, `main`. Contoh `examples/semantic_bench.rs`.

## Alur `POST /v1/chat/completions`
1. Body dibatasi, di-parse, divalidasi (`ErrorResponse` bila gagal).
2. Konteks tenant **tepercaya** dari konfigurasi (`RIFT_DEV_TENANT_ID`); header seperti `x-tenant-id` diabaikan.
3. `CacheContext` dibentuk; `lookup_coalesced` (single-flight per tenant+identitas request).
4. `CachePolicy.eligibility`: stream, input sensitif, query volatil → lewati; multi-turn/terlalu panjang → hanya exact.
5. **Exact**: kunci `rift:v1:<tenant>:g<generation>:exact:<sha256 identitas>` di Valkey → `validate` ulang.
6. **Semantic** (hanya single-turn): embedding query → Qdrant dengan filter wajib (`tenant_id`, `generation`, `model`, `model_version`, `embedding_model`, `task`, `system_prompt_hash`, `params_hash`, `lang`, `expires_at > now`) dan `score_threshold` → guard leksikal → ambil respons dari Valkey (satu sumber kebenaran TTL) → `validate`.
7. Hit → 200 + `x-rift-cache: hit-exact|hit-semantic` (+ `x-rift-cache-score`, `x-rift-route: cache`). Error backend cache → miss (fail-open).
8. **Miss** (Batch 2): inferensi dinonaktifkan → `501 not_implemented`. Aktif → `analyze` → `InferenceHub.availability()` (health, daftar model runtime, breaker; dengan TTL) + `resources()` → `Router.decide` → `complete`/`start_stream` (gate konkurensi, deadline, rantai fallback berbatas) → normalisasi (`model` = id registry) → bila non-stream dan `finish_reason=stop`: `CachePolicy.admit` + `store` asinkron → respons dengan header `x-rift-*`.
9. Error tidak pernah di-cache; stream tidak membaca/menulis cache (D18, D36). Kebijakan privasi/tenant dihormati di routing **dan** fallback (D31).

## Isolasi tenant
`TenantId` tervalidasi (`[a-z0-9_-]`, ≤64) sehingga aman dalam kunci Redis dan filter Qdrant. Isolasi berlapis: (1) tenant ada di kunci Redis, (2) filter payload Qdrant (+ indeks tenant), (3) `validate` memeriksa ulang tenant pada tiap entri, (4) `generation` per tenant memungkinkan invalidasi seluruh tenant O(1). `TenantContext` hanya dibuat oleh kode server (`development(...)`); autentikasi menggantikannya di Batch 3.

## Readiness
`GET /health/ready` menjalankan pengecekan paralel dengan batas waktu `RIFT_HEALTH_TIMEOUT_MS`. Status per dependensi: `healthy`, `degraded`, `unavailable`, `disabled` (tidak pernah ditampilkan sehat). Agregat: `ready` (200), `degraded` (200; dependensi opsional terganggu), `not_ready` (503; dependensi wajib `unavailable`). Redis selalu wajib; Qdrant/embedding wajib bila semantic cache aktif dan `RIFT_SEMANTIC_CACHE_REQUIRED=true` (default). Cache dinonaktifkan (`RIFT_CACHE_ENABLED=false`) → semua check `disabled`, status `ready`. Liveness tidak memeriksa dependensi.

## Middleware (luar → dalam)
Request ID → Trace → Timeout (default 30 dtk, 408) → Body limit (default 1 MiB, 413).

## Kontrak
- Error: `{"error":{"code":"snake_case","message":"..."}}`. Kode: `invalid_request`, `payload_too_large`, `not_found`, `method_not_allowed`, `not_implemented`, `internal_error`, `model_not_found`, `no_eligible_model`, `privacy_policy_blocked`, `inference_*` (lihat inference.md).
- Readiness: `{"status":"ready|degraded|not_ready","checks":[{"name","status","required","healthy","latency_ms?","detail?"}]}`. Field `healthy` dipertahankan untuk kompatibilitas Batch 0.
- Chat completions: bentuk OpenAI (non-stream JSON atau SSE `chat.completion.chunk`); metadata routing di header `x-rift-*`; hit cache mengembalikan `ChatCompletionResponse` tersimpan.
- `GET /v1/rift/status`: keadaan model/ketersediaan/circuit/resource/counter (tanpa konten prompt).

## Modul berikutnya
`evaluation-engine` (Batch 3), `telemetry` (Batch 3). `resource-monitor` dan `orchestrator` tidak dibuat sebagai crate terpisah: probe host ada di `routing-engine` dan orkestrasi di `gateway::inference` (cukup kecil; pisahkan bila tanggung jawabnya tumbuh).
