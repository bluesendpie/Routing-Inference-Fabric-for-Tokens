# syntax=docker/dockerfile:1
# Toolchain untuk build/test/benchmark RIFT di container (host Windows tanpa Rust).
# g++ dibutuhkan untuk menautkan ONNX Runtime statis (ort/fastembed).
FROM rust:1.100.1-slim-trixie
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/* \
    && rustup component add rustfmt clippy
