"""Ukur overhead gateway RIFT (total - latensi upstream) untuk jalur lokal, cloud, dan cache hit.

Pakai 127.0.0.1 (bukan `localhost`): di Windows `localhost` mencoba ::1 dulu dan menambah ~2 dtk per koneksi.
Jalankan: python benchmarks/inference/gateway_overhead.py [jumlah_request]
"""
import json
import statistics as st
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
RUN = str(int(time.time()))


def call(body):
    t = time.perf_counter()
    r = urllib.request.urlopen(
        urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    )
    r.read()
    return (time.perf_counter() - t) * 1000, r.headers


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(0, int(len(xs) * p) - 1)]


def report(label, tot, extra=""):
    print(f"{label}: n={len(tot)} total P50={st.median(tot):.1f} P95={pct(tot, .95):.1f} ms {extra}")


for label, mk in [
    ("lokal (llama.cpp, 8 token)", lambda i: {"messages": [{"role": "user", "content": f"story {RUN} {i} cat"}], "max_tokens": 8}),
    ("cloud (LiteLLM mock_response)", lambda i: {"model": "rift-cloud", "messages": [{"role": "user", "content": f"pertanyaan {RUN} {i}"}]}),
]:
    tot, up = [], []
    for i in range(N):
        el, h = call(mk(i))
        tot.append(el)
        up.append(float(h["x-rift-latency-ms"]))
    ov = [a - b for a, b in zip(tot, up)]
    report(label, tot, f"| upstream P50={st.median(up):.1f} | overhead gateway P50={st.median(ov):.1f} P95={pct(ov, .95):.1f} ms")

body = {"model": "rift-cloud", "messages": [{"role": "user", "content": f"hit {RUN}"}]}
call(body)
time.sleep(1.5)
hits = []
for _ in range(N):
    el, h = call(body)
    assert h.get("x-rift-route") == "cache", "bukan cache hit"
    hits.append(el)
report("exact cache hit", hits)
