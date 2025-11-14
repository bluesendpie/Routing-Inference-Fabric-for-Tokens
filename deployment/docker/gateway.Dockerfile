# syntax=docker/dockerfile:1
# Multi-stage build untuk rift-gateway. Versi di-pin untuk reproduksibilitas.

FROM rust:1.100.1-slim-trixie AS builder
WORKDIR /src
# g++ dibutuhkan untuk menautkan ONNX Runtime statis (fastembed/ort).
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY apps ./apps
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p rift-gateway \
    && cp target/release/rift-gateway /rift-gateway

FROM debian:trixie-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin rift
COPY --from=builder /rift-gateway /usr/local/bin/rift-gateway
USER 10001:10001
ENV RIFT_HOST=0.0.0.0 RIFT_PORT=8080 RIFT_LOG_FORMAT=json
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health/live || exit 1
ENTRYPOINT ["/usr/local/bin/rift-gateway"]
