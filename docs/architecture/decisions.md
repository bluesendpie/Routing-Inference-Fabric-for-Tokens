# Keputusan Arsitektur

| # | Keputusan | Alasan |
|---|---|---|
| D1 | Cargo workspace; hanya `apps/gateway` dan `crates/common` pada Batch 0 | Hindari abstraksi prematur; crate ditambah saat ada tanggung jawab nyata |
| D2 | Edition 2024, toolchain di-pin 1.100.1 (`rust-toolchain.toml`) | Reproduksibilitas; sama dengan image build Docker |
| D3 | Axum 0.8 dengan fitur minimal (`http1`, `json`, `tokio`, `macros`, `tracing`) | Mengecilkan dependensi dan waktu build |
| D4 | Kontrak chat kompatibel OpenAI, `deny_unknown_fields` | Klien existing dapat dipakai; kontrak ketat mencegah parameter diabaikan diam-diam |
| D5 | Konfigurasi hanya via env `RIFT_*`, nilai default aman, validasi rentang | Cocok untuk Docker; gagal cepat saat salah konfigurasi |
| D6 | Router dibangun sebagai library terpisah dari `main` | Seluruh permukaan HTTP dapat diuji tanpa membuka port |
| D7 | Build & test dijalankan di container karena host tidak memiliki Rust/MSVC | Tidak memasang toolchain di mesin pengguna tanpa izin; reproduksibel |
| D8 | Image runtime `debian:trixie-slim`, non-root (uid 10001), rootfs read-only, `cap_drop: ALL` | Hardening dasar; curl hanya untuk healthcheck |
| D9 | Port gateway di-bind ke `127.0.0.1` pada host | Tidak terekspos ke jaringan sebelum autentikasi ada (Batch 3) |
| D10 | llama.cpp/LiteLLM belum ada di compose (Redis→Valkey dan Qdrant ditambahkan di Batch 1, lihat D11–D12) | Hemat resource; ditambah pada batch terkait |
| D11 | Redis diganti **Valkey 9.0.9** (image di-pin + digest); klien tetap `redis` crate | Valkey berlisensi BSD-3 dan protokol kompatibel; Redis 8 berlisensi RSALv2/SSPL/AGPLv3. Kompatibilitas diverifikasi dengan tes live. Dapat ditukar kembali karena akses lewat trait `KvStore` |
| D12 | Qdrant diakses via **REST (reqwest + rustls)**, bukan klien gRPC | Mengurangi dependensi (tanpa tonic/protobuf); satu request per lookup sehingga gRPC tidak memberi keuntungan terukur. Antarmuka `VectorIndex` menjaga opsi migrasi |
| D13 | Inisialisasi koleksi Qdrant idempoten: buat bila tidak ada; bila ada, verifikasi dimensi + Cosine dan **tolak** (error `Schema`) bila beda; tidak pernah drop/recreate | Mencegah kehilangan data; ketidakcocokan harus diselesaikan manual |
| D14 | FastEmbed 7.8.2, ONNX Runtime statis CPU (`ort-download-binaries`), TLS rustls; thread ONNX dibatasi (default 2) | CPU dulu sesuai instruksi; tanpa dependensi OpenSSL; tidak merebut CPU gateway |
| D15 | Model: `paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 384 dim). E5-small (MIT) tetap didukung | Benchmark: separasi skor jauh lebih baik (maks negatif held-out 0,947 vs 0,978; median negatif 0,815 vs 0,946). Lihat `docs/benchmarks/semantic-cache.md` |
| D16 | Threshold semantik **0,96**, bukan 0,92 | 0,92 → false-hit 19,4% (MiniLM) / 72,6% (E5) pada dataset sendiri. 0,95 adalah titik 0-false-hit pertama tetapi margin 0,003; 0,96 memberi margin ±0,013. Recall rendah diterima (menghindari false hit lebih penting) |
| D17 | Filter payload `lang` pada pencarian semantik | Embedding multibahasa menilai parafrase lintas-bahasa ±0,94; tanpa filter, pertanyaan Inggris dapat menerima jawaban Indonesia |
| D18 | Semantic cache hanya untuk request **single-turn** non-stream, non-volatil, non-sensitif, ≤400 karakter; selain itu exact-only atau dilewati | Jawaban multi-turn bergantung pada riwayat; embedding memotong input panjang; data sensitif tidak boleh disimpan tanpa kebijakan |
| D19 | Respons disimpan hanya di Valkey; Qdrant menyimpan vektor + metadata + `exact_key` | Satu sumber kebenaran untuk TTL/invalidasi; vektor yatim dibersihkan saat lookup dan oleh purge berkala |
| D20 | Invalidasi tenant via counter **generation** dalam kunci dan filter | O(1) tanpa SCAN; entri lama kedaluwarsa oleh TTL |
| D21 | Guard leksikal (angka, satuan, entitas, istilah berlawanan) sebagai veto tambahan | Mengurangi false hit yang tidak terpisahkan oleh cosine; **bukti generalisasi lemah** (5/26 pada held-out), jadi bukan pengganti threshold konservatif |
| D22 | Cache **fail-open**: error Valkey/Qdrant/embedding → miss + counter, bukan 500; readiness yang melaporkan | Cache adalah optimisasi, bukan jalur kebenaran |
| D23 | Single-flight in-process dengan batas in-flight (bypass bila penuh), timeout, cleanup via guard `Drop` | Satu instance gateway saat ini; tanpa lock terdistribusi (tidak dibenarkan oleh deployment) |
| D24 | Tenant tepercaya = tenant dev dari konfigurasi; header klien diabaikan | Autentikasi baru di Batch 3; mencegah spoofing |
| D25 | Readiness 4 status + agregasi (`ready/degraded/not_ready`); Redis wajib, semantic wajib secara default | Disabled tidak boleh tampak sehat; liveness terpisah |
| D26 | Image toolchain `rift-rust-dev` (rust + g++) untuk build/tes; Dockerfile gateway memasang g++ pada stage builder | ONNX Runtime statis butuh libstdc++/g++ saat link |
| D27 | Valkey/Qdrant dipublikasikan hanya ke 127.0.0.1; Valkey `cap_drop ALL` + cap minimum (CHOWN, DAC_OVERRIDE, SETUID, SETGID, KILL) | Entrypoint resmi perlu root sebentar; kapabilitas minimum ditemukan lewat uji nyata |
| D28 | Router = crate murni `routing-engine` (tanpa I/O): analisis → filter hard-constraint dengan kode penolakan → ranking deterministik → `RoutingDecision` (alasan, fallback, daftar penolakan). Eksekusi ada di gateway (`inference::InferenceHub`) | Rust memegang semua keputusan Local-vs-Cloud; mudah diuji; LiteLLM tidak membuat keputusan routing |
| D29 | Registry model berupa JSON (`configs/models.json`), harga opsional; harga tidak ada = `tidak tersedia`, bukan 0 | Tidak ada harga provider di logika bisnis; tidak mengarang angka |
| D30 | Klien hanya boleh **memperketat** kebijakan (`x-rift-privacy: local-only`, `x-rift-quality: high`, `x-rift-deadline-ms`); kebijakan tenant berasal dari konfigurasi server | Mencegah spoofing kebijakan, selaras D24 |
| D31 | Konten sensitif (regex: email, telepon, NIK, nomor kartu, kunci API, "password:") **tidak pernah** dikirim ke cloud kecuali `RIFT_SENSITIVE_TO_CLOUD=true`; tidak ada fallback ke cloud; bila tidak ada rute lokal → `403 privacy_policy_blocked` | Fallback harus menghormati privasi; deteksi heuristik dan tidak lengkap |
| D32 | Satu adapter HTTP OpenAI-compatible (`OpenAiBackend`) untuk llama.cpp dan LiteLLM, plus `MockBackend` untuk tes; error dinormalisasi (`InferenceError` dengan kode stabil) | llama-server dan LiteLLM sama-sama berbicara API OpenAI; tidak menduplikasi logika routing di adapter |
| D33 | Fallback berbatas: `RIFT_MAX_ATTEMPTS` (default 2) total percobaan, urutan dari router, `BadRequest` tidak di-fallback, stream hanya bisa fallback **sebelum token pertama**; tanpa retry pada model yang sama | Hindari loop tak terbatas dan eksekusi ganda; deadline dihormati |
| D34 | Circuit breaker per backend (N kegagalan beruntun → open → cooldown → satu probe half-open); gate konkurensi per lokasi dengan antrean terbatas dan waktu tunggu terbatas; keduanya memengaruhi routing (backend `circuit open`/jenuh tidak dipilih) | Mencegah membebani runtime lokal dan menghantam provider yang sedang gagal |
| D35 | Streaming SSE kompatibel OpenAI (role chunk, delta, finish, usage, `[DONE]`); error di tengah stream = event `{"error":...}` **tanpa** `[DONE]`; klien putus → stream di-drop → koneksi hulu ditutup dan slot dilepas | Klien dapat membedakan output lengkap dan terpotong; cancellation nyata |
| D36 | Stream tidak membaca/menulis cache (D18 dipertahankan). Respons non-stream hanya di-cache bila `finish_reason=stop` dan isi tidak kosong; penulisan asinkron dan fail-open | Output terpotong/error tidak boleh di-cache; tes Batch 1 tetap berlaku |
| D37 | Biaya dipisah: `estimated` (harga terkonfigurasi × token), `provider_reported` (header `x-litellm-response-cost`), dan *billed* (tidak diklaim). Lokal tidak dianggap gratis: harga amortisasi opsional + `wall_ms` selalu dicatat | Instruksi proyek: bedakan estimasi vs aktual |
| D38 | Resource monitor memakai `/proc` nyata (RAM, CPU); VRAM/GPU = `null` bila tidak terukur | Tidak ada metrik simulasi |
| D39 | Image llama.cpp dipin dengan digest: CPU `server-b13119` (profil `local-cpu`, default), CUDA `server-cuda12-b13119` (profil `local-gpu`, **diblokir** driver host 531.97) | Hasil verifikasi nyata; lihat `docs/STATUS.md` |
| D40 | Inferensi nonaktif secara default (`RIFT_INFERENCE_ENABLED=false` → miss tetap 501); bila aktif, backend yang tidak terjangkau tampil di readiness (opsional → `degraded`) dan tidak menggagalkan startup | Gateway harus bisa hidup tanpa layanan inferensi opsional |
| D41 | Model uji `stories260K.gguf` (1,2 MB) hanya untuk memverifikasi plumbing llama.cpp; bukan model kerja | Model kerja menunggu persetujuan pemilik |
| D42 | `GET /v1/rift/status` mengekspos keadaan routing/runtime nyata (model, ketersediaan, circuit, resource, counter) tanpa konten prompt; belum terautentikasi (Batch 3) | Kontrak backend untuk GUI/dasbor di masa depan |
