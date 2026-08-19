#!/usr/bin/env bash
# Deterministic test: prove that enabling the MoE runtime (--moe-runtime) does
# NOT change model output. Runs llama-cli twice on the same model/prompt with
# greedy sampling, a fixed seed, single-threaded CPU decode — once with the
# flag, once without — and diffs the generated text byte-for-byte. The "with"
# run also logs at verbose so we can confirm the registry discovered experts.
#
# Usage: ./deterministic_test.sh <model.gguf> [prompt]
set -euo pipefail

MODEL="$1"
PROMPT="${2:-The quick brown fox jumps over the lazy dog}"
CLI="E:/moe-runtime/llama.cpp/build/bin/Release/llama-cli.exe"
COMMON=(-m "$MODEL" -p "$PROMPT" -n 24 --temp 0 --seed 42 -ngl 0 -t 1 --no-display-prompt --single-turn)

echo "=== run WITHOUT --moe-runtime ==="
"$CLI" "${COMMON[@]}" > without.txt 2> without.log
echo "exit: $?"

echo "=== run WITH --moe-runtime (verbose) ==="
"$CLI" "${COMMON[@]}" --moe-runtime -v > with.txt 2> with.log
echo "exit: $?"

echo "=== moe-runtime discovery log ==="
grep -iE "moe-runtime|discovered" with.log || echo "(no discovery log found)"

echo "=== diff of generated text (timing lines ignored; empty = identical) ==="
# Strip the throughput/timing line (cold vs warm page cache differs between the
# two runs) and any blank lines; compare only the actual generated text.
clean() { grep -vE "t/s|Prompt:|Generation:" "$1" | sed '/^[[:space:]]*$/d'; }
if diff <(clean without.txt) <(clean with.txt) >/dev/null; then
    echo "PASS: generated text identical with and without --moe-runtime"
else
    echo "FAIL: output differs:"
    diff <(clean without.txt) <(clean with.txt) || true
    exit 1
fi
