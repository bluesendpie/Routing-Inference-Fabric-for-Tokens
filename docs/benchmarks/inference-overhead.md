# Benchmark overhead gateway (Batch 2)

**Yang diukur:** overhead gateway RIFT (total waktu klien − latensi hulu yang dilaporkan `x-rift-latency-ms`) dan latensi cache hit. **Bukan** performa inferensi: hulu adalah llama.cpp dengan model uji 1,2 MB (8 token) dan LiteLLM `mock_response`, jadi latensi hulu sengaja kecil.

**Lingkungan:** Windows 11 + Docker Desktop (VM 12 CPU / 8 GB), gateway di container (2 CPU), klien Python (`benchmarks/inference/gateway_overhead.py`) ke `127.0.0.1:8080`, request berurutan (tanpa beban paralel), 60 request unik per skenario, satu run (2026-12-10). Perintah: `python benchmarks/inference/gateway_overhead.py 60`.

| Skenario | Total P50 | Total P95 | Hulu P50 | Overhead gateway P50 / P95 |
|---|---|---|---|---|
| Lokal (llama.cpp, miss) | 20,6 ms | 28,8 ms | 4,0 ms | 16,8 / 23,8 ms |
| Cloud (LiteLLM mock, miss) | 24,5 ms | 33,0 ms | 6,0 ms | 19,0 / 26,0 ms |
| Exact cache hit | 2,3 ms | 3,7 ms | – | – |

**Interpretasi dan batas klaim**
- Overhead jalur *miss* didominasi lookup semantic cache (embedding CPU ±10 ms + Qdrant, konsisten dengan benchmark Batch 1: P50 10,7 ms), bukan routing; keputusan router sendiri tidak diukur terpisah.
- Satu run, satu mesin, tanpa konkurensi; tidak ada klaim throughput. Hasil bergantung pada beban VM Docker.
- Peringatan metodologi: awalnya klien memakai `localhost`, yang di Windows menambah ±2 dtk per koneksi (percobaan IPv6 `::1` gagal dulu); angka di atas memakai `127.0.0.1`.
- Performa inferensi lokal nyata (TTFT, token/detik) **belum diukur** karena model kerja belum disetujui/diunduh dan GPU belum dapat dipakai.
