# Benchmark Semantic Cache (Batch 1)

Tanggal: 2026-12-10. Mesin: laptop 12 core logis, CPU saja (ONNX Runtime, 2 thread), Docker Desktop. Valkey 9.0.9 dan Qdrant v1.20.3 sungguhan (container). Angka di bawah adalah hasil eksekusi nyata `apps/gateway/examples/semantic_bench.rs`, bukan estimasi.

Reproduksi: `docker run ... semantic_bench <model> /src/models/fastembed benchmarks/semantic/<dataset>.json [redis-url qdrant-url threshold]` (lihat bagian "Cara menjalankan").

## Dataset (`benchmarks/semantic/`)
| Berkas | Pasangan | Ekuivalen | Berbeda | Peran |
|---|---|---|---|---|
| `dataset.json` | 92 | 30 | 62 | Dipakai untuk memilih model, merancang guard, dan memilih threshold awal (**tuning**) |
| `heldout.json` | 42 | 16 | 26 | Ditulis setelah itu, topik baru, **tidak dipakai untuk tuning** guard |

Kategori: paraphrase (Indonesia/Inggris), near-miss (kata mirip, makna beda: Rust↔Swift, enable↔disable, kelebihan↔kekurangan), constraint (batasan konteks beda: angka, satuan, tingkat audiens, bahasa target), different_answer (topik sama, pertanyaan beda). Label `equivalent=true` berarti jawaban yang sama boleh dipakai ulang. Kasus context-dependent (multi-turn) dan lintas-bahasa diuji end-to-end, bukan lewat skor.

**Keterbatasan dataset:** ditulis tangan oleh pengembang, 134 pasangan total, hanya dua bahasa, domain didominasi teknologi. Tidak mewakili trafik produksi. Interval kepercayaan lebar: 0 false hit dari 88 pasangan berbeda hanya menjamin laju false hit ≲ 3,4% (aturan tiga, 95%). Angka ini bukti arah, bukan jaminan akurasi produksi.

## Perbandingan model (cosine murni, tanpa guard)
| Model | Lisensi | Skor ekuivalen (min / median) | Skor berbeda (median / **maks**) tuning | Skor berbeda maks held-out | Embedding P50 / P95 (query tunggal) |
|---|---|---|---|---|---|
| `multilingual-e5-small` | MIT | 0,912 / 0,972 | 0,946 / **0,989** | 0,978 | 9,2 / 13,1 ms |
| `paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | 0,629 / 0,945 | 0,815 / **0,990** | 0,947 | 8,6 / 11,6 ms |

Skor E5 terkompresi tinggi (pasangan berbeda berjarak 0,946 median), sehingga threshold 0,92 menghasilkan **false-hit rate 72,6%** pada dataset tuning. MiniLM memisahkan jauh lebih baik tetapi paraphrase terjauh turun sampai 0,507–0,629 (singkatan seperti "repo", "OOP"), sehingga recall rendah. Lintas-bahasa: kalimat Indonesia dan Inggris dengan makna sama berskor ±0,94 → **filter bahasa wajib** pada pencarian (diimplementasikan).

**Model dipilih: `paraphrase-multilingual-minilm-l12-v2`** (separasi lebih baik, lisensi Apache-2.0, 384 dimensi, ≈470 MB ONNX fp32, dilatih untuk kemiripan parafrase simetris). E5-small tetap didukung via `RIFT_EMBEDDING_MODEL`.

## Sapuan threshold — MiniLM (TP/FP/FN; precision; recall; false-hit rate = FP / pasangan berbeda)
Kolom "+guard" memakai guard leksikal (`crates/cache-engine/src/guard.rs`): veto bila angka, satuan, entitas/akronim, atau istilah berlawanan berbeda.

Dataset tuning (30 ekuivalen / 62 berbeda):
| Threshold | Cosine saja: TP / FP | Precision | Recall | False-hit | +guard: TP / FP | Precision | Recall | False-hit |
|---|---|---|---|---|---|---|---|---|
| 0,90 | 25 / 16 | 0,610 | 0,833 | 0,258 | 25 / 0 | 1,000 | 0,833 | 0,000 |
| 0,92 | 22 / 12 | 0,647 | 0,733 | 0,194 | 22 / 0 | 1,000 | 0,733 | 0,000 |
| 0,94 | 16 / 9 | 0,640 | 0,533 | 0,145 | 16 / 0 | 1,000 | 0,533 | 0,000 |
| 0,95 | 14 / 3 | 0,824 | 0,467 | 0,048 | 14 / 0 | 1,000 | 0,467 | 0,000 |
| 0,96 | 12 / 2 | 0,857 | 0,400 | 0,032 | 12 / 0 | 1,000 | 0,400 | 0,000 |
| 0,98 | 2 / 2 | 0,500 | 0,067 | 0,032 | 2 / 0 | 1,000 | 0,067 | 0,000 |

Held-out (16 ekuivalen / 26 berbeda) — guard **tidak** dirancang dari data ini:
| Threshold | Cosine saja: TP / FP | Precision | Recall | False-hit | +guard: TP / FP | Precision | Recall | False-hit |
|---|---|---|---|---|---|---|---|---|
| 0,90 | 12 / 3 | 0,800 | 0,750 | 0,115 | 10 / 2 | 0,833 | 0,625 | 0,077 |
| 0,92 | 8 / 3 | 0,727 | 0,500 | 0,115 | 7 / 2 | 0,778 | 0,438 | 0,077 |
| 0,94 | 7 / 1 | 0,875 | 0,438 | 0,038 | 6 / 1 | 0,857 | 0,375 | 0,038 |
| 0,95 | 5 / 0 | 1,000 | 0,312 | 0,000 | 5 / 0 | 1,000 | 0,312 | 0,000 |
| 0,96 | 3 / 0 | 1,000 | 0,188 | 0,000 | 3 / 0 | 1,000 | 0,188 | 0,000 |

Temuan jujur tentang guard: ia menolak 45 dari 62 pasangan berbeda pada dataset tuning (karena dirancang dari sana) tetapi hanya 5 dari 26 pada held-out. **Generalisasinya lemah**; pada data baru ia hanya menambah sedikit perlindungan. Kegagalan yang lolos: gaya/panjang jawaban ("secara singkat" vs "secara mendetail", 0,947/0,922), audiens, objek berbeda ("data pengguna" vs "data produk"), operasi beda ("membuat" vs "mengubah" tabel).

## Keputusan threshold
**Threshold default = 0,96** (`RIFT_SEMANTIC_THRESHOLD`), model MiniLM, guard aktif. Alasan: 0,95 adalah titik terendah dengan 0 false hit pada kedua dataset, tetapi margin ke negatif terkuat held-out (0,947) hanya 0,003; 0,96 memberi margin ±0,013 dengan biaya recall. Prioritas proyek: menghindari false hit di atas hit rate. Nilai 0,92 yang lazim **tidak dipakai**: false-hit rate terukur 19,4% (MiniLM) / 72,6% (E5) tanpa guard.

Konsekuensi: recall rendah (**40% tuning, 18,8% held-out**) — semantic cache hanya menangkap parafrase yang sangat dekat. Nilai tambah utama Batch 1 ada pada exact cache + coalescing; semantic cache saat ini konservatif. Peningkatan di Batch 4: dataset lebih besar dari trafik nyata, verifikator tahap kedua (cross-encoder/NLI) bila terukur berguna, threshold per-kategori tugas.

## End-to-end (Valkey + Qdrant nyata, threshold 0,96, MiniLM)
| Dataset | TP | FP (hit pada pasangan berbeda) | FN | TN | Precision | Recall | False-hit rate |
|---|---|---|---|---|---|---|---|
| tuning | 12 | 0 | 18 | 62 | 1,000 | 0,400 | 0,000 |
| held-out | 3 | 0 | 12 | 26 | 1,000 | 0,188 | 0,000 |

Held-out: 1 pasangan ekuivalen mendapat jawaban dari entri pasangan lain ("Explain encapsulation in OOP" → entri "What is encapsulation in OOP?"); diperiksa manual, maknanya ekuivalen (artefak dataset: entri dari pasangan lain tersimpan di cache yang sama), bukan false hit.

Pemeriksaan keselamatan: request multi-turn dengan pertanyaan akhir yang sama dengan entri tersimpan → **0 hit** semantik (0/30 dan 0/16); parafrase Inggris terhadap entri Indonesia → **0 hit** (filter bahasa).

Latensi (CPU, n=92 / n=42, satu proses, tanpa beban paralel):
| Operasi | P50 | P95 | Maks |
|---|---|---|---|
| Lookup semantik end-to-end (embedding + Qdrant + Valkey) | 10,7 / 12,1 ms | 15,2 / 17,7 ms | 19,4 / 17,8 ms |
| Embedding saja (query tunggal) | 8,6–12,9 ms | 11,6–18,4 ms | 13–29,6 ms |
| Exact hit (Valkey) | 0,22–0,35 ms | 0,39–0,70 ms | — |

Embedding mendominasi latensi lookup semantik. Ini pengukuran satu mesin dan satu proses; bukan benchmark beban (Batch 4).

## Cara menjalankan
```
docker run --rm --network rift_rift-internal -v "<repo>:/src" -v rift-cargo-registry:/usr/local/cargo/registry -v rift-target:/target -e CARGO_TARGET_DIR=/target -w /src rift-rust-dev:1.100.1 \
  sh -c 'cargo build --release -p rift-gateway --example semantic_bench && /target/release/examples/semantic_bench paraphrase-multilingual-minilm-l12-v2 /src/models/fastembed /src/benchmarks/semantic/heldout.json redis://valkey:6379 http://qdrant:6333 0.96'
```
Benchmark membuat koleksi Qdrant sementara (`rift_bench_<ts>`) dan menghapusnya sendiri; tidak menyentuh koleksi `rift_semantic_cache`.
