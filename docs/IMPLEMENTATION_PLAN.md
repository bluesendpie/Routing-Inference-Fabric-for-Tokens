# Rencana Implementasi RIFT

Pengembangan per batch. Batch selesai hanya jika fungsi, integrasi, tes, dokumentasi, dan keterbatasan terverifikasi.

## Batch 0 — Fondasi ✅ (lihat STATUS.md)

## Batch 1 — Core & Cache ✅ (lihat STATUS.md; dengan keterbatasan)
**Deliverable (terealisasi):** Valkey exact cache; Qdrant semantic cache; FastEmbed (MiniLM multibahasa); validasi konteks; TTL, admission, eviction (TTL + volatile-lru), deduplikasi (single-flight); isolasi tenant; readiness memeriksa dependensi; Compose; benchmark threshold. *Orchestrator penuh dan metrik Prometheus ditunda ke Batch 2/3.*
**Kriteria penerimaan:**
1. Exact cache: hit mengembalikan respons identik; key memuat tenant+model+versi+system prompt+parameter+pesan; isolasi tenant lulus — ✅ (tes in-memory dan live).
2. Semantic cache: threshold dari benchmark; false-hit dilaporkan — ✅ 0,96; 0 false hit pada 88 pasangan berbeda; recall 18,8–40% (keterbatasan dicatat).
3. Deduplikasi: N request identik bersamaan → 1 eksekusi hulu — ✅ untuk lookup (12 request → 2 pembacaan backend); **eksekusi hulu belum digabung** (Batch 2 tidak menambahkannya).
4. Readiness 503 saat dependensi wajib mati — ✅ (tes + container).
5. Latensi lookup P50/P95 di `docs/benchmarks/` — ✅ (semantik 10,7/15,2 ms; exact 0,35/0,70 ms; satu mesin, tanpa beban paralel).

## Batch 2 — Intelligence & Hybrid Inference ✅ dengan keterbatasan (lihat STATUS.md dan inference.md)
**Deliverable (terealisasi):** router adaptif deterministik + registry model + estimasi biaya + monitor resource (`routing-engine`); adapter inferensi terpadu (`inference-adapter`); hub eksekusi di gateway (breaker, gate konkurensi, fallback berbatas, deadline); llama.cpp (CPU) dan LiteLLM di Compose; streaming SSE + pembatalan; integrasi cache (tulis setelah sukses); `GET /v1/rift/status`.
**Kriteria penerimaan:**
1. Keputusan routing deterministik & teruji — ✅ (27 unit + 19 integrasi; akurasi klasifikasi **tidak diklaim**).
2. Streaming SSE end-to-end — ✅ (mock + uji hidup llama.cpp/LiteLLM).
3. Cancel klien menghentikan hulu — ◐ koneksi hulu ditutup dan slot dilepas (teruji di mock); efek di llama.cpp belum diverifikasi.
4. Fallback saat provider gagal — ✅ (mock + uji hidup: llama dihentikan → cloud; sensitif tidak pernah ke cloud).
5. Usage/biaya tercatat, estimasi vs aktual dibedakan — ✅ estimasi dan provider-reported; tagihan aktual tidak diukur; harga cloud belum diisi.
6. llama.cpp dengan model sungguhan dan GPU — ⛔ diblokir (persetujuan model; driver NVIDIA 531.97 < CUDA 12.8). Plumbing terbukti dengan model uji.
7. OpenRouter nyata — ⛔ belum diverifikasi (tanpa kredensial).
8. GUI — tidak ada di repositori; tidak dibuat.
9. RouteLLM sebagai pembanding riset — tidak dikerjakan (opsional).

## Batch 3 — Quality, Security & Reliability
Evaluasi respons (JSON schema dll.), eskalasi, autentikasi/otorisasi, isolasi tenant, circuit breaker, health provider, logging terstruktur, OpenTelemetry, Prometheus/Grafana.

## Batch 4 — Optimization & Benchmarking
Speculative decoding (eksperimental sampai terukur), concurrency adaptif, penjadwalan resource, eksperimen prefix/KV cache, load/stress test, benchmark cache/routing/inferensi, perbandingan biaya & kualitas.
