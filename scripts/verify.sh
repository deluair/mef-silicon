#!/usr/bin/env bash
# 6-Gate Local CI Verification Pipeline for deluair/mef-silicon (zero GitHub-hosted minutes).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1/6: Read-Only Pinned Manifest, Deterministic ARM64 Build & C Baselines ==="
python3 scripts/fetch_data.py --verify

mkdir -p dist build
TMP_BIN="$(mktemp -t mef_arm64_repro.XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT
PYTHONPATH="$ROOT" python3 silicon/build_mef.py --out "$TMP_BIN"
if [ -f dist/mef_arm64 ]; then
  if ! cmp -s dist/mef_arm64 "$TMP_BIN"; then
    echo "FAIL: rebuilt binary differs from committed dist/mef_arm64 (run python3 silicon/build_mef.py)" >&2
    exit 1
  fi
  echo "Reproducibility verified: rebuilt binary is byte-identical to dist/mef_arm64."
else
  cp "$TMP_BIN" dist/mef_arm64
  chmod +x dist/mef_arm64
fi

clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
  baselines/c/mef_c.c -o build/mef_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror \
  baselines/c/mef_c_simd.c -o build/mef_c_simd -lm
echo "PASS C baselines compiled cleanly (-Wall -Wextra -Werror)"

echo "=== Gate 2/6: Binary Hygiene (<=64 KiB, nm -u empty, codesign -vvv, NEON, x18 & reg-31 scan) ==="
SIZE="$(stat -f%z dist/mef_arm64)"
echo "dist/mef_arm64 size: ${SIZE} bytes"
test "$SIZE" -le 65536
codesign -vvv dist/mef_arm64
NM_OUT="$(nm -u dist/mef_arm64)"
test -z "$NM_OUT"
NEON_COUNT="$(otool -tvj dist/mef_arm64 | grep -cE '\.(2d|16b)\b' || true)"
echo "NEON 128-bit SIMD instruction count: ${NEON_COUNT}"
test "$NEON_COUNT" -ge 100
X18_BAD="$(otool -tvj dist/mef_arm64 | grep -cE '\b[wx]18\b' || true)"
echo "Darwin x18 platform register violations: ${X18_BAD}"
test "$X18_BAD" -eq 0
REG31_BAD="$(otool -tvj dist/mef_arm64 | grep -cE '(mov\s+x[0-9]+,\s*sp\b|mov\s+[wx][0-9]+,\s*[wx]zr\b|(orr|and|eor|mul|udiv|sdiv|madd|msub|cbz|cbnz)\s+[^\n]*\bsp\b)' || true)"
echo "Full-disassembly reg-31 scan violations: ${REG31_BAD}"
test "$REG31_BAD" -eq 0

echo "=== Gate 3/6: Binary Hygiene, Disassembly, Manifest & Privacy Pytest Suite ==="
uv run --with pytest pytest -v tests/test_binary_hygiene.py

echo "=== Gate 4/6: Exact FP64 Parity (statsmodels HAC, C) & Adversarial Exit-Code Suite ==="
uv run --with pytest --with numpy --with scipy --with statsmodels pytest -v tests/test_parity.py

echo "=== Gate 5/6: Static Lint (ruff) & Artifact Consistency ==="
if command -v ruff >/dev/null 2>&1; then
  ruff check silicon/ scripts/ baselines/ tests/
else
  uvx ruff check silicon/ scripts/ baselines/ tests/
fi
test -s data/benchmark_results.json
test -s assets/mef_benchmark.png
test -s assets/header.jpg

echo "=== Gate 6/6: Zero Billable GitHub Actions Workflows (Local CI Only) ==="
if [ -d "$ROOT/.github/workflows" ] && [ -n "$(ls -A "$ROOT/.github/workflows" 2>/dev/null || true)" ]; then
  echo "FAIL: .github/workflows must be empty (local CI only)" >&2
  exit 1
fi
if command -v gh-actions-cost-guard >/dev/null 2>&1; then
  gh-actions-cost-guard "$ROOT"
else
  echo "BILLABLE: none (verified zero .github/workflows natively)"
fi

echo "ALL 6 GATES PASSED."
