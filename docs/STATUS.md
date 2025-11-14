# STATUS RIFT — Batch 2 (diverifikasi 2026-12-10)

## Ringkasan
- Batch 0 (Fondasi) dan Batch 1 (Core & Cache): selesai (lihat riwayat di bawah; keterbatasan Batch 1 tetap berlaku).
- Batch 2 (Intelligence & Hybrid Inference): **selesai dengan keterbatasan penting**. Router adaptif Rust, registry model, adapter inferensi terpadu, jalur lokal (llama.cpp) dan cloud (LiteLLM), streaming SSE, fallback, circuit breaker, gate konkurensi, estimasi biaya, monitor resource, dan integrasi cache terimplementasi dan teruji (mock + uji hidup dengan layanan nyata).
- **Belum terverifikasi / diblokir:** (1) GPU — driver host 531.97 terlalu lama untuk image CUDA llama.cpp; inferensi lokal berjalan di CPU; (2) **model kerja GGUF belum diunduh** (menunggu persetujuan pemilik; hanya model uji 1,2 MB); (3) **OpenRouter nyata belum diuji** (tidak ada kredensial; jalur cloud diverifikasi dengan LiteLLM `mock_response`); (4) tidak ada GUI di repositori, jadi tidak ada integrasi GUI.

## Status komponen Batch 2
| Komponen | Status | Bukti |
|---|---|---|
| `routing-engine`: analisis request, registry model (JSON), filter keras + ranking, rekam keputusan dengan kode alasan, estimasi biaya, probe host `/proc` | Implemented, Tested | 27 unit |
| Akurasi klasifikasi kompleksitas/tugas | **Experimental — belum dibenchmark**, tanpa klaim akurasi | — |
| `inference-adapter`: backend HTTP OpenAI-compatible (llama.cpp, LiteLLM), parser SSE, normalisasi error, biaya dari header LiteLLM, `MockBackend` | Implemented, Tested | 9 tes HTTP (server palsu in-process) + uji hidup |
| Gateway `InferenceHub`: ketersediaan (health+daftar model+breaker), gate konkurensi+antrean, rantai fallback berbatas, deadline, stream dengan fallback pra-token | Implemented, Tested | 6 unit + 19 integrasi (mock) |
| Streaming SSE end-to-end, error di tengah stream, klien putus → slot dilepas | Implemented, Tested (mock); uji hidup untuk llama.cpp & LiteLLM | tes integrasi + curl |
| Pembatalan hulu saat klien putus | Koneksi hulu ditutup (di-drop) — Tested di mock; **efek di llama.cpp (berhenti generasi) belum diverifikasi** | — |
| Routing lokal vs cloud, fallback lokal↔cloud, privasi (sensitif tak ke cloud), batas biaya, resource-aware (antrean penuh → cloud), model dipin, `model_not_found` | Implemented, Tested | 19 tes integrasi + uji hidup (llama dihentikan → cloud; sensitif → 403) |
| Tulis cache setelah inferensi sukses (hanya non-stream, `finish_reason=stop`) | Implemented, Tested | tes integrasi + uji hidup (hit-exact) |
| Biaya: estimasi vs provider-reported vs billed | Estimasi & provider-reported Implemented; **billed tidak diukur**; harga cloud di `configs/models.json` belum diisi (estimasi = tidak tersedia) | tes + uji hidup (`x-rift-provider-cost-usd` dari LiteLLM mock) |
| Resource monitor: RAM/CPU dari `/proc`, antrean/inflight; VRAM/GPU = `null` | Partially (GPU tidak terukur) | tes parser + `/v1/rift/status` |
| `GET /v1/rift/status`, header `x-rift-*` | Implemented, Tested | tes + curl |
| Docker: llama.cpp CPU (`local-cpu`), LiteLLM (`cloud`), digest dipin, healthcheck, tanpa port host | Implemented; uji hidup: kedua layanan `healthy` | `docker compose ps` |
| Docker: llama.cpp GPU (`local-gpu`) | **Blocked** (driver host) — konfigurasi ada, tidak berjalan | lihat verifikasi GPU |
| llama.cpp dengan model kerja nyata | **Blocked** (persetujuan unduhan) — plumbing terbukti dengan model uji 1,2 MB | uji hidup |
| LiteLLM → OpenRouter nyata | **Not verified** (tanpa kredensial); jalur LiteLLM terbukti dengan `mock_response` | uji hidup |
| RouteLLM sebagai pembanding riset | **Not Implemented** (opsional; butuh layanan Python + data berlabel; ditunda) | — |
| Single-flight untuk eksekusi inferensi (request identik serentak) | **Not Implemented** — hanya lookup cache yang digabung; N miss identik → N panggilan hulu | — |
| GUI | Tidak ada di repositori; tidak dibuat | — |

## Verifikasi GPU
Ringkasan (detail di [inference.md](inference.md)): GPU terlihat di Docker (`--gpus all` + `nvidia-smi` berhasil), tetapi image llama.cpp CUDA gagal: `cuda>=12.8` dibutuhkan; driver host 531.97 mendukung maks CUDA 12.1; bypass persyaratan dan image CUDA 12.4 sama-sama menghasilkan `no CUDA-capable device`. **Tindakan pemilik:** perbarui driver NVIDIA (seri 570+). Tidak diulang berkali-kali sesuai instruksi.

## Hasil verifikasi aktual (Batch 2)
- `cargo fmt --check` OK; `cargo clippy --workspace --all-targets -- -D warnings` bersih.
- `cargo test --workspace` dengan Valkey, Qdrant, dan model embedding tersedia: **143 lulus, 0 gagal** (cache-engine 18+12+5, common 18, embedding-engine 6+4, gateway 6 unit + 10 API + 9 cache + 19 inferensi, inference-adapter 9, routing-engine 27). Catatan jujur: pada satu dari tiga run penuh, 3 tes live Qdrant gagal sekali (penyebab tidak ditemukan; lulus pada run ulang berikutnya, termasuk dijalankan terpisah) — dianggap flake yang perlu dipantau.
- Uji hidup (Docker): valkey, qdrant, llama-cpu (model uji), litellm (`mock_response`), gateway `healthy`; `/health/ready` = `ready` dengan 7 check. Request sederhana → `local` (llama.cpp nyata); request kompleks → `cloud` (LiteLLM, `x-rift-provider-cost-usd` terbaca); hit cache `hit-exact`; stream lokal dan cloud; llama dihentikan → request sederhana jatuh ke cloud, readiness `degraded` (200), request sensitif → 403 `privacy_policy_blocked` (tidak ke cloud); llama dihidupkan → `ready`.
- Benchmark overhead gateway ([docs/benchmarks/inference-overhead.md](benchmarks/inference-overhead.md)): overhead jalur miss ≈ 17–19 ms P50 (23,8–26 ms P95), cache hit exact 2,3 ms P50 (total, klien Python ke 127.0.0.1, satu mesin, request berurutan).
- Konsumsi (snapshot idle): gateway ≈ 970 MiB, litellm ≈ 995 MiB (limit dinaikkan 1 GiB → 1,5 GiB), llama-cpu 42 MiB (model uji; model kerja ≈ 3+ GB), valkey 16 MiB, qdrant 34 MiB. Docker VM 8 GB RAM / 12 CPU.

## Model GGUF yang diusulkan (menunggu persetujuan — belum diunduh)
`unsloth/Qwen3-4B-Instruct-2507-GGUF`, berkas `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, **2,5 GB**, lisensi Apache-2.0, revisi repo `a06e946b…`, mode non-thinking, multibahasa termasuk Indonesia. Perkiraan (belum diukur): GPU ±3,5–3,8 GB VRAM pada konteks 4096 (bobot 2,5 GB + KV ±0,6 GB + buffer komputasi) — muat di 6 GB **setelah driver diperbarui**; CPU ±3,3 GB RAM (muat di VM 8 GB bersama gateway ±1 GB dan LiteLLM ±1 GB, ketat). Alternatif lebih ringan: `Qwen/Qwen3-1.7B-GGUF` Q8_0 (1,83 GB). Model kerja kedua tidak diunduh.

## Risiko & keterbatasan (Batch 2)
1. **Inferensi lokal belum diuji dengan model sungguhan**; kualitas, latensi, dan throughput lokal belum diukur. Benchmark overhead memakai model uji 1 MB dan LiteLLM mock; angka itu hanya overhead gateway, **bukan performa inferensi**.
2. **GPU tidak berfungsi** pada driver saat ini; VRAM/GPU tidak terukur (`null`).
3. Klasifikasi kompleksitas/kapabilitas adalah heuristik uncalibrated (EN/ID); keputusan routing deterministik dan teruji, **akurasinya tidak diklaim**.
4. Harga cloud belum dikonfigurasi → estimasi biaya cloud `tidak tersedia` sampai operator mengisi `configs/models.json`; estimasi token ≈ chars/4. Biaya tagihan aktual tidak diukur.
5. Panggilan cloud nyata (OpenRouter) belum diverifikasi; model gratis OpenRouter punya rate limit dan dapat berubah.
6. Tidak ada retry pada model yang sama; fallback hanya sebelum token pertama pada stream; kegagalan di tengah stream menghasilkan event error tanpa `[DONE]`.
7. Stream tidak di-cache (keputusan Batch 1 dipertahankan). Penulisan cache asinkron (hit pertama dapat terlambat beberapa ms). Kunci cache tidak memuat model terpilih router, sehingga prompt yang sama dapat dilayani dari jawaban model mana pun (request yang menyebut `model` memiliki identitas terpisah).
8. Single-flight tidak mencakup eksekusi hulu (N request identik serentak = N panggilan).
9. Deteksi data sensitif berbasis regex dan tidak lengkap; klien hanya dapat memperketat kebijakan.
10. `/v1/rift/status` dan seluruh API belum terautentikasi (Batch 3); bind host 127.0.0.1.
11. Sampel CPU pertama `null`; RAM yang dilaporkan adalah RAM VM Docker, bukan host.
12. Di Windows, klien yang memakai `localhost` dapat menambah ±2 dtk per koneksi (percobaan `::1`); gunakan `127.0.0.1`.
13. `LITELLM_MASTER_KEY` default compose adalah placeholder untuk layanan internal; ganti di `.env`.
14. Satu flake tes live Qdrant teramati sekali (lihat atas).

## Prasyarat Batch 3
1. Persetujuan pemilik atas model GGUF di atas (atau pilihan lain) agar inferensi lokal nyata dapat diuji dan dibenchmark; perbarui driver NVIDIA bila ingin GPU.
2. Kredensial OpenRouter (di `.env` lokal) bila ingin verifikasi cloud nyata; isi harga di `configs/models.json`.
3. Keputusan model autentikasi/otorisasi (kunci API per tenant vs JWT) dan tempat penyimpanan kebijakan tenant.
4. Dataset evaluasi untuk kualitas/eskalasi dan untuk benchmark klasifikasi routing (termasuk perbandingan RouteLLM bila diinginkan).

---

# Riwayat Batch 1 (tetap berlaku kecuali disebut di atas)

## Status komponen Batch 1
| Komponen | Status | Bukti |
|---|---|---|
| Gateway Axum, health, middleware, error envelope (Batch 0) | Implemented, Tested | 10 tes API |
| Readiness dengan `checks` (gateway, redis, qdrant, embedding, cache); status healthy/degraded/unavailable/disabled; 503 bila dependensi wajib mati | Implemented, Tested | tes in-process + simulasi kegagalan di container |
| Liveness independen dari dependensi | Implemented, Tested | tes + container |
| Exact cache Valkey (kunci deterministik SHA-256, TTL, invalidasi, generation per tenant) | Implemented, Tested | tes in-memory + tes live Valkey |
| Semantic cache Qdrant (REST), inisialisasi idempoten, validasi dimensi, filter payload, purge expired | Implemented, Tested | tes live Qdrant |
| Embedding FastEmbed/ONNX CPU, load sekali di background, `spawn_blocking`, batas konkurensi & timeout | Implemented, Tested | 6 unit + 4 tes model nyata |
| Validasi konteks (tenant, model/versi, system prompt, task, parameter, percakapan, kedaluwarsa, bahasa) | Implemented, Tested | unit + tes engine |
| Admission policy (non-2xx, kosong, finish_reason abnormal, data sensitif, volatil, stream, terlalu besar) | Implemented, Tested | unit + tes engine |
| Eviction: TTL + `maxmemory volatile-lru` (Valkey) + purge vektor kedaluwarsa berkala | Implemented; eviction memori **belum diuji** di bawah tekanan | — |
| Isolasi tenant (key, generation, filter payload, validasi ulang) | Implemented, Tested | tes lintas-tenant exact+semantik, in-memory dan live |
| Tenant context | Implemented — **tenant dev internal dari konfigurasi**, header klien tidak dipercaya (tes) | tes gateway |
| Single-flight (coalescing) per tenant+identitas request, batas in-flight, timeout, cleanup | Implemented, Tested; **hanya dalam satu proses** (tanpa lock terdistribusi) | tes dedup + gateway |
| Guard leksikal untuk hit semantik | Implemented; **generalisasi lemah** (lihat benchmark) | unit + benchmark held-out |
| Benchmark threshold semantik (dataset 92 + held-out 42) | Done; recall rendah, dataset kecil | `docs/benchmarks/semantic-cache.md` |
| Evaluasi respons, auth, OTel, Prometheus | Not Implemented (Batch 3) | — |
| Metrik cache | Partially: counter di memori, tampil di detail readiness; belum ada endpoint/Prometheus | — |
| Graceful shutdown, timeout 408 | Implemented, **belum diuji otomatis** (sejak Batch 0) | — |

## Hasil verifikasi Batch 1
- `cargo fmt --check` OK; `cargo clippy --workspace --all-targets -- -D warnings` bersih.
- `cargo test --workspace` (dengan Valkey, Qdrant, dan model lokal tersedia): **81 lulus, 0 gagal** — cache-engine 18 unit + 12 engine + 5 live; common 17; embedding-engine 6 unit + 4 model nyata; gateway 10 API + 9 cache. Tanpa layanan eksternal, tes live/model mencetak `SKIP` dan lulus trivial.
- Stack Compose nyata: valkey, qdrant, gateway `healthy`. `/health/ready` = `ready` dengan 5 check sehat. Valkey dihentikan → 503 `not_ready` (redis unavailable), `/health/live` tetap 200, chat tetap 501 (fail-open); Valkey dihidupkan → pulih dalam 1–2 dtk (3 percobaan). Qdrant dihentikan → 503 (qdrant dan cache degraded), pulih setelah dihidupkan. Data Valkey (AOF) bertahan setelah restart; restart gateway tidak membuat ulang koleksi Qdrant.
- Benchmark semantik: lihat `docs/benchmarks/semantic-cache.md`. Threshold 0,96, MiniLM: 0 false hit pada 88 pasangan berbeda; recall 40% (tuning) / 18,8% (held-out).

## Dependensi & versi
| Item | Versi | Lisensi |
|---|---|---|
| llama.cpp server (CPU) | `ghcr.io/ggml-org/llama.cpp:server-b13119` (digest `sha256:e8da32ac…`) | MIT |
| llama.cpp server (CUDA, diblokir driver) | `server-cuda12-b13119` (digest `sha256:69767ed0…`, 7,1 GB) | MIT |
| LiteLLM Proxy | `ghcr.io/berriai/litellm:main-v1.83.14-stable` (digest `sha256:c81eb79c…`, 2,55 GB) | MIT (inti) |
| Rust crates baru | hanya `futures-util 0.3` (fitur `std`) dan fitur `stream` reqwest (menarik `wasm-streams` secara transitif); `regex`, `serde`, `thiserror` sudah ada | MIT/Apache-2.0 |
| Model uji | `ggml-org/tiny-llamas/stories260K.gguf` (1,2 MB) | — (uji plumbing saja) |
| Valkey (image) | `valkey/valkey:9.0.9-alpine3.25` (digest `sha256:75c72b6e…`) | BSD-3-Clause |
| Qdrant (image) | `qdrant/qdrant:v1.20.3-unprivileged` (digest `sha256:0a1e0b01…`) | Apache-2.0 |
| fastembed | 7.8.2 (ort 2.0.0-rc.15, ONNX Runtime statis, CPU) | Apache-2.0 |
| redis (redis-rs) | 1.8.4 | BSD-3-Clause |
| reqwest | 0.13.5 (rustls) | MIT/Apache-2.0 |
| Model embedding | `paraphrase-multilingual-MiniLM-L12-v2` (384 dim) | Apache-2.0 |

Redis diganti **Valkey** (fork BSD-3, protokol kompatibel) karena lisensi Redis 8 (RSALv2/SSPL/AGPLv3) kurang permisif; klien tetap redis-rs.

## Penyimpanan model & sumber daya
- Model di `./models/fastembed` (≈930 MB untuk dua model; **di luar Git dan image**; read-only di container gateway). Diunduh sekali lewat `docker compose --profile tools run --rm model-fetch`; gateway berjalan dengan `RIFT_EMBEDDING_ALLOW_DOWNLOAD=false`.
- Docker VM: 12 CPU, 8 GB RAM. Pengukuran idle (satu snapshot): gateway ≈ **965 MiB** (model fp32 dimuat; batas 2 GiB), valkey ≈ 19 MiB, qdrant ≈ 35 MiB. Image: gateway 203 MB, valkey 64 MB, qdrant 286 MB; image toolchain `rift-rust-dev` 1,39 GB (lokal, untuk build/tes).
- Volume Docker: `rift_valkey-data`, `rift_qdrant-data` (persisten), `rift-cargo-registry`, `rift-target` (cache build; `rift-ort-cache` yatim dari percobaan awal, aman dihapus pengguna).

## Risiko & keterbatasan
1. **Recall semantic cache rendah** (18,8–40%) karena threshold konservatif; dataset evaluasi kecil, ditulis tangan, dua bahasa. Tidak ada klaim akurasi produksi.
2. **Guard leksikal bersifat heuristik**; pada held-out hanya menolak 5/26 pasangan berbeda. Perbedaan gaya/panjang jawaban dan objek ("singkat" vs "mendetail") lolos pada skor ≥0,95.
3. Cache hanya dapat terisi setelah inferensi ada (Batch 2); jalur `store` teruji lewat API library, belum lewat request HTTP.
4. Coalescing hanya in-process; lebih dari satu instance gateway tidak berbagi in-flight. Antarmuka `SingleFlight::run` disiapkan agar implementasi terdistribusi bisa ditambahkan.
5. Teks query disimpan di payload Qdrant (untuk guard); input sensitif (email, kunci API, nomor kartu/NIK, "password:") tidak di-cache, tetapi deteksi berbasis regex dan tidak lengkap.
6. Tanpa autentikasi: tenant adalah tenant dev dari konfigurasi; port di-bind 127.0.0.1 (host). Valkey dan Qdrant dipublikasikan hanya ke 127.0.0.1 untuk tes dan tanpa kata sandi; **jangan diekspos** sebelum Batch 3.
7. Eviction di bawah tekanan memori (`volatile-lru`) belum diuji; pembatasan memori Valkey 256 MB + limit container 384 MB.
8. Pemuatan model memakan ±6 dtk (cache panas) hingga ±60–90 dtk saat pertama (unduh); selama itu `embedding` = unavailable dan readiness 503 (semantic cache dikonfigurasi wajib). Set `RIFT_SEMANTIC_CACHE_REQUIRED=false` bila ingin `degraded`.
9. Driver NVIDIA/GPU tidak dipakai (embedding CPU); verifikasi passthrough GPU tetap prasyarat Batch 2.
10. Host tetap tanpa Rust; semua build/tes lewat container.
