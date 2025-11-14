# Inferensi Hibrida RIFT (Batch 2)

Dokumen operasional untuk routing adaptif, runtime lokal (llama.cpp), cloud (LiteLLM), streaming, fallback, biaya, dan pemantauan resource. Status verifikasi ada di [STATUS.md](STATUS.md); keputusan di [decisions.md](architecture/decisions.md) (D28–D42).

## Alur permintaan (`POST /v1/chat/completions`)
validasi → tenant tepercaya dari konfigurasi → cache exact/semantic (hit → 200) → **analisis request** → ketersediaan model (health, daftar model runtime, circuit breaker) + snapshot resource → **keputusan router** → eksekusi dengan fallback berbatas → normalisasi → tulis cache (hanya respons non-stream `finish_reason=stop`) → respons + header routing. Inferensi nonaktif (`RIFT_INFERENCE_ENABLED=false`, default) → miss tetap `501 not_implemented`.

## Router adaptif (`crates/routing-engine`)
**Analisis** (deterministik, regex/panjang; **belum dibenchmark akurasinya**): estimasi token (≈4 karakter/token), kategori tugas (`general`, `code`, `math`, `translation`, `summarization`, `structured`), kompleksitas `low/medium/high` dari skor (input panjang, percakapan panjang, kode, matematika, kata penalaran EN/ID, `x-rift-quality: high`), kebutuhan JSON, deteksi data sensitif.

**Filter keras** (setiap penolakan memiliki kode): `disabled`, `unavailable` (health/model tidak dimuat/circuit open), `streaming_unsupported`, `cloud_not_allowed`, `privacy_local_only`, `sensitive_content`, `context_too_long`, `task_unsupported`, `capability_too_low` (hanya bila `RIFT_STRICT_CAPABILITY=true`; selain itu model kurang mampu diperingkat terakhir dan ditandai `best_effort_capability`), `deadline_too_tight`, `resource_saturated`, `low_memory` (hanya bila RAM terukur), `cost_exceeded`, `price_unknown` (batas biaya diset tetapi harga tidak ada; hanya untuk cloud).

**Ranking**: (mampu) → lokasi sesuai preferensi (kompleksitas ≤ `RIFT_PREFER_LOCAL_UP_TO` → lokal dulu, selain itu cloud dulu) → estimasi biaya terendah (tanpa harga = terakhir) → latensi ekspektasi → id. Fallback = kandidat berikutnya (maks `RIFT_MAX_ATTEMPTS`−1).

**Kode alasan keputusan**: `pinned_model`, `local_preferred`, `complexity_favours_cloud`, `local_ineligible_used_cloud`, `cloud_ineligible_used_local`, `privacy_restricted_to_local`. Seluruh keputusan (alasan, penolakan, sinyal, jumlah fallback) dicatat di log terstruktur tanpa isi prompt.

Model `model: "auto"`/kosong → router memilih; nama registry → dipin (tanpa fallback; privasi tetap berlaku); nama lain → `404 model_not_found`.

## Registry model (`configs/models.json`)
Field: `id` (alias publik), `provider`, `location` (`local|cloud`), `backend` (`llama|litellm`), `upstream_model`, `max_complexity`, `tasks` (kosong = semua), `context_tokens`, `max_output_tokens`, `enabled`, `supports_streaming`, `price` (`input_per_mtok_usd`, `output_per_mtok_usd`, `note`; opsional), `resources` (`vram_mb`, `ram_mb`; informasi), `expected_latency_ms` (isian operator, bukan hasil ukur). Validasi saat start: id unik, bukan `auto`, nilai positif, harga ≥ 0. **Harga tidak ada = "tidak tersedia", bukan 0.** Isi harga cloud dari daftar harga provider yang Anda verifikasi sendiri.

## Runtime lokal: llama.cpp
```
# model GGUF di ./models/gguf (di luar Git & image), lalu:
docker compose --profile local-cpu up -d llama-cpu            # CPU (terverifikasi)
# docker compose --profile local-gpu up -d llama-gpu          # GPU: lihat "Verifikasi GPU" (saat ini diblokir)
RIFT_INFERENCE_ENABLED=true docker compose up -d gateway
```
Variabel: `RIFT_LLAMA_MODEL_FILE`, `RIFT_LLAMA_CTX`, `RIFT_LLAMA_THREADS`, `RIFT_LLAMA_CPUS`, `RIFT_LLAMA_MEM_LIMIT`. Server dijalankan dengan `--alias rift-local --parallel 1 --no-webui --metrics`, hanya di jaringan internal Docker (tanpa port host). Gateway mendeteksi ketersediaan lewat `/health` (503 saat memuat = `degraded`) dan `/v1/models` (alias harus cocok dengan `upstream_model`).

### Verifikasi GPU (hasil aktual)
| Langkah | Hasil |
|---|---|
| `nvidia-smi` host | RTX 4050 Laptop, 6141 MiB, driver **531.97** (CUDA maks 12.1) |
| `docker run --gpus all debian nvidia-smi` | **Berhasil** — GPU terlihat di container (passthrough WSL2 berfungsi) |
| Image `llama.cpp:server-cuda12-b13119` | **Ditolak** `nvidia-container-cli`: butuh `cuda>=12.8` |
| Sama + `NVIDIA_DISABLE_REQUIRE=true` | `ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device` |
| Image lama `server-cuda-b5343` (CUDA 12.4) + bypass | Hasil sama (tidak ada device) |
**Kesimpulan:** passthrough GPU aktif, tetapi driver host 531.97 terlalu lama untuk runtime CUDA ≥ 12.4 pada image llama.cpp yang tersedia. **Tindakan pemilik:** perbarui driver NVIDIA Windows ke versi yang mendukung CUDA ≥ 12.8 (seri 570+), lalu uji `docker compose --profile local-gpu up llama-gpu`. Perubahan driver tidak dilakukan oleh RIFT. Sementara itu runtime lokal memakai CPU (profil `local-cpu`).

### Model GGUF
Hanya model uji `stories260K.gguf` (1,2 MB, `ggml-org/tiny-llamas`, sha256 `047bf464…c04b`) yang diunduh, untuk membuktikan plumbing (health, daftar model, completion, streaming) — kualitas jawabannya tidak bermakna. Usulan model kerja menunggu persetujuan pemilik (lihat laporan Batch 2 dan STATUS.md). Setelah disetujui: unduh ke `models/gguf/`, set `RIFT_LLAMA_MODEL_FILE` dan `RIFT_LLAMA_CTX`, sesuaikan `context_tokens` di `configs/models.json`.

## Cloud: LiteLLM + OpenRouter
`deployment/litellm/config.yaml` mendefinisikan alias `rift-cloud` → `${RIFT_OPENROUTER_MODEL}` dengan `api_key: os.environ/OPENROUTER_API_KEY`; **tidak ada kredensial di berkas**. Isi `.env` lokal (tidak di-commit):
```
OPENROUTER_API_KEY=...        LITELLM_MASTER_KEY=sk-...        RIFT_OPENROUTER_MODEL=openrouter/<vendor>/<model>
docker compose --profile cloud up -d litellm
```
`LITELLM_MASTER_KEY` default compose hanyalah placeholder untuk layanan internal tanpa port host; ganti di `.env`. Retry LiteLLM (`num_retries: 1`) dan timeout 60 dtk berada di level deployment; total percobaan per request tetap dibatasi RIFT. Biaya provider dibaca dari header `x-litellm-response-cost` bila LiteLLM dapat menghitungnya (isi `input_cost_per_token`/`output_cost_per_token` di config bila perlu).

**Uji tanpa kredensial dan tanpa biaya:** `RIFT_LITELLM_CONFIG=config.mock.yaml` memakai `mock_response` LiteLLM (tidak menghubungi provider). **Panggilan OpenRouter nyata belum diverifikasi** (tidak ada kredensial).

## Streaming & pembatalan
`stream: true` → `text/event-stream`: chunk `role`, delta `content`, chunk `finish_reason`, chunk `usage` (bila hulu melaporkan), `data: [DONE]`. Token diteruskan inkremental (tanpa buffering penuh). Fallback antar-model hanya sebelum event pertama; setelah itu backend terkunci. Kegagalan di tengah stream → event `{"error":{"code","message"}}` lalu stream berakhir **tanpa** `[DONE]`. Klien memutus koneksi → stream di-drop → koneksi ke hulu ditutup (terverifikasi di tes mock: slot dilepas dan `cancelled_streams` naik; bahwa llama.cpp menghentikan generasi saat koneksi tertutup belum diverifikasi di sini), slot konkurensi dilepas, counter `cancelled_streams` bertambah. Header `x-rift-ttft-ms` mencatat waktu ke event pertama. Stream tidak memakai cache.

## Fallback & keandalan
Rantai = primary + fallback dari router (maks `RIFT_MAX_ATTEMPTS`, default 2). Kegagalan apa pun selain `BadRequest`/`Cancelled` berlanjut ke kandidat berikutnya; konten sensitif tidak pernah punya kandidat cloud; model yang di-pin tidak punya fallback. Deadline: `x-rift-deadline-ms` (100–600000) membatasi seluruh rantai. Circuit breaker per backend (`RIFT_BREAKER_FAILURE_THRESHOLD`=3, `RIFT_BREAKER_COOLDOWN_MS`=15000). Gate konkurensi: lokal `RIFT_LOCAL_MAX_CONCURRENT`=1 + antrean `RIFT_LOCAL_MAX_QUEUE`=8 (tunggu ≤ `RIFT_LOCAL_QUEUE_WAIT_MS`); cloud `RIFT_CLOUD_MAX_CONCURRENT`=16. Antrean penuh → lokal tidak dipilih dan jatuh ke cloud bila diizinkan. Tidak ada retry pada model yang sama.

## Biaya
`estimated_usd` = token × harga terkonfigurasi (token input diperkirakan ≈ chars/4, output = `max_tokens` terbatasi `max_output_tokens`; setelah eksekusi dipakai `usage` hulu bila ada). `provider_reported_usd` dari header LiteLLM. Tagihan *aktual* tidak diukur RIFT. Lokal tidak dianggap gratis: `basis=amortized` bila operator mengisi harga amortisasi, selain itu `unavailable`; `wall_ms` selalu dicatat. Header: `x-rift-est-cost-usd` (estimasi pra-eksekusi), `x-rift-cost-usd` + `x-rift-cost-kind: estimated`, `x-rift-provider-cost-usd`. Batas `RIFT_MAX_COST_USD_PER_REQUEST` berlaku pada estimasi cloud.

## Pemantauan resource
`GET /v1/rift/status` → `inference.resources`: `local_inflight`, `local_queued`, `local_max_concurrent`, `ram_available_mb`, `ram_total_mb` (dari `/proc/meminfo`, yaitu VM Docker), `cpu_percent` (selisih `/proc/stat`; `null` pada sampel pertama), `vram_free_mb` dan `gpu_percent` = **`null`** (tidak terukur; kontainer gateway tidak memiliki NVML). Nilai yang tidak terukur tidak pernah disimulasikan.

## Kontrak API
**Header respons chat**: `x-rift-route` (`cache|local|cloud`), `x-rift-cache` (`hit-exact|hit-semantic|miss`), `x-rift-cache-score`, `x-rift-model`, `x-rift-provider`, `x-rift-reason`, `x-rift-complexity`, `x-rift-attempts`, `x-rift-fallback`, `x-rift-latency-ms` (non-stream), `x-rift-ttft-ms` (stream), header biaya di atas.
**Header permintaan (hanya memperketat)**: `x-rift-privacy: local-only`, `x-rift-quality: high`, `x-rift-deadline-ms: <n>`.
**Error baru**: `model_not_found` 404; `no_eligible_model` 503; `privacy_policy_blocked` 403; `inference_timeout` 504; `inference_unavailable` 503; `inference_rate_limited` 429; `inference_bad_request` 400; `inference_upstream_error`/`inference_auth_failed`/`inference_invalid_response` 502. Detail hulu tidak dikembalikan ke klien.
**`GET /v1/rift/status`**: `{service, version, inference:{enabled, models:[{id,provider,location,backend,enabled,available,detail,circuit,price_configured}], resources, stats:{requests_routed, executed_local, executed_cloud, fallbacks_used, failures, cancelled_streams, no_route, avg_latency_ms}}, cache:{...}}`. Tanpa konten prompt/respons; belum terautentikasi (Batch 3).
**Readiness**: check opsional `llama` dan `litellm` (`healthy|degraded|unavailable|disabled`).

## Variabel lingkungan inferensi
`RIFT_INFERENCE_ENABLED`, `RIFT_MODELS_FILE`, `RIFT_LLAMA_URL`, `RIFT_LITELLM_URL`, `RIFT_LITELLM_API_KEY` (rahasia), `RIFT_INFERENCE_TIMEOUT_MS`=60000, `RIFT_STREAM_IDLE_TIMEOUT_MS`=30000, `RIFT_INFERENCE_CONNECT_TIMEOUT_MS`=1000, `RIFT_INFERENCE_HEALTH_TIMEOUT_MS`=1500, `RIFT_INFERENCE_HEALTH_TTL_MS`=3000, `RIFT_LOCAL_MAX_CONCURRENT`, `RIFT_LOCAL_MAX_QUEUE`, `RIFT_LOCAL_QUEUE_WAIT_MS`, `RIFT_CLOUD_MAX_CONCURRENT`, `RIFT_MAX_ATTEMPTS`, `RIFT_BREAKER_FAILURE_THRESHOLD`, `RIFT_BREAKER_COOLDOWN_MS`, `RIFT_TENANT_CLOUD_ALLOWED`, `RIFT_SENSITIVE_TO_CLOUD`, `RIFT_PREFER_LOCAL_UP_TO`, `RIFT_MAX_COST_USD_PER_REQUEST`, `RIFT_STRICT_CAPABILITY`, `RIFT_LOCAL_MIN_FREE_RAM_MB`. Nilai di luar rentang menggagalkan start dengan pesan jelas.

## Keterbatasan yang diketahui
Lihat bagian "Risiko & keterbatasan" di [STATUS.md](STATUS.md).
