#!/usr/bin/env bash
set -euo pipefail

# Stage the six same-origin ONNX Runtime Web 1.31.1 dist files under assets/ort/.
# MIT License — Microsoft ONNX Runtime. Run from the repository root.
VERSION="1.31.1"
PKG_URL="https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-${VERSION}.tgz"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/assets/ort"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp/opencode}/ort-web-stage.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

FILES=(
  "ort.webgpu.min.mjs"
  "ort.wasm.min.mjs"
  "ort-wasm-simd-threaded.jsep.mjs"
  "ort-wasm-simd-threaded.jsep.wasm"
  "ort-wasm-simd-threaded.mjs"
  "ort-wasm-simd-threaded.wasm"
)

echo "Downloading onnxruntime-web ${VERSION} from ${PKG_URL} ..."
TARBALL="${TMP_DIR}/onnxruntime-web-${VERSION}.tgz"
curl -fsSL --retry 2 --connect-timeout 15 -o "${TARBALL}" "${PKG_URL}"
test -s "${TARBALL}"
# Verify the download is a readable gzip tar archive with the pinned package.
tar -tzf "${TARBALL}" > "${TMP_DIR}/listing.txt"
grep -q "^package/" "${TMP_DIR}/listing.txt"

mkdir -p "${TMP_DIR}/extract"
tar -xzf "${TARBALL}" -C "${TMP_DIR}/extract"
if [ ! -d "${TMP_DIR}/extract/package" ]; then
  echo "error: archive did not contain package/ directory" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
for file in "${FILES[@]}"; do
  found="$(find "${TMP_DIR}/extract/package" -type f -name "${file}" | head -n 1 || true)"
  if [ -z "${found}" ]; then
    echo "error: expected dist file '${file}' missing from archive" >&2
    exit 1
  fi
  if [ ! -s "${found}" ]; then
    echo "error: extracted dist file '${file}' is empty" >&2
    exit 1
  fi
  cp "${found}" "${OUT_DIR}/${file}"
  echo "staged ${file} ($(wc -c < "${OUT_DIR}/${file}" | tr -d ' ') bytes, sha256 $(sha256sum "${OUT_DIR}/${file}" | cut -d' ' -f1))"
done

cat > "${OUT_DIR}/THIRD-PARTY-NOTICES.md" <<'NOTICE'
# Third-Party Notices — ONNX Runtime Web

The files in this directory are unmodified distribution files from
`onnxruntime-web@1.31.1` (npm registry tarball
`https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz`).

- **Project:** ONNX Runtime Web (`onnxruntime-web`)
- **Version:** 1.31.1
- **Copyright:** Copyright (c) Microsoft Corporation
- **License:** MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Staged files (same-origin `/app/ort/`):
`ort.webgpu.min.mjs`, `ort.wasm.min.mjs`,
`ort-wasm-simd-threaded.jsep.mjs`, `ort-wasm-simd-threaded.jsep.wasm`,
`ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm`.
NOTICE

echo "Staged ONNX Runtime Web ${VERSION} into ${OUT_DIR}"
