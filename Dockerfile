# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Stage 1: Builder (Ubuntu 24.04 + pinned Blood v0.0.26 + clang/lld/OpenSSL)
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG BLOOD_VERSION=0.0.26

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        clang \
        curl \
        git \
        libssl-dev \
        lld \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Blood toolchain (install.sh verifies SHA-256 against SHA256SUMS.txt fail-closed).
RUN curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "${BLOOD_VERSION}" \
    && /root/.blood/bin/blood --version

ENV PATH="/root/.blood/bin:${PATH}"

WORKDIR /src

# Copy workspace manifests & packages, fetch locked dependencies fail-closed, and build release ELF + Wasm + ORT Web.
COPY workspace.blood package.lock ./
COPY packages/ ./packages/
COPY scripts/stage-ort-web.sh ./scripts/stage-ort-web.sh

RUN mkdir -p /out \
    && blood pkg fetch \
    && blood build --frozen --release -o /out/blood-provenance prov_cli.main \
    && blood build --frozen --release --target wasm32-unknown-unknown --emit cdylib -o /out/prov_wasm.wasm prov_wasm \
    && TMPDIR=/tmp bash scripts/stage-ort-web.sh

# ---------------------------------------------------------------------------
# Stage 2: Minimal Non-Root Runtime (Ubuntu 24.04)
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libheif-plugin-aomdec \
        libheif1 \
        libssl3t64 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/blood --shell /usr/sbin/nologin blood

WORKDIR /app

COPY --chown=blood:blood --from=builder /out/blood-provenance /app/blood-provenance
COPY --chown=blood:blood --from=builder /out/prov_wasm.wasm /app/assets/wasm/prov_wasm.wasm
COPY --chown=blood:blood --from=builder /src/assets/ort/ /app/assets/ort/
COPY --chown=blood:blood assets/trust/c2pa-trust-list.pem /app/assets/trust/c2pa-trust-list.pem
COPY --chown=blood:blood assets/weights/poster-quad-v1.bin /app/assets/weights/poster-quad-v1.bin
COPY --chown=blood:blood packages/prov_web/client/ /app/packages/prov_web/client/
COPY --chown=blood:blood public/ /app/public/

RUN chmod 0755 /app/blood-provenance

USER blood

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["curl", "-sf", "http://127.0.0.1:8080/health"]

ENTRYPOINT ["/app/blood-provenance", "serve", "--host", "0.0.0.0", "--port", "8080"]
