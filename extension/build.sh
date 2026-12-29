#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WASM_DIR="$SCRIPT_DIR/wasm"
WASM_OUT="$WASM_DIR/prov_wasm.wasm"
TRUST_SRC="$REPO_ROOT/assets/trust/c2pa-trust-list.pem"
TRUST_OUT="$WASM_DIR/c2pa-trust-list.pem"

export PATH="$HOME/.blood/bin:$PATH"

mkdir -p "$WASM_DIR"
cd "$REPO_ROOT"

blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o "$WASM_OUT"
cp "$TRUST_SRC" "$TRUST_OUT"

test -s "$WASM_OUT"
test -s "$TRUST_OUT"

echo "Built $WASM_OUT"
echo "Copied trust list to $TRUST_OUT"
