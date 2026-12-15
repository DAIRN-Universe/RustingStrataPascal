#!/usr/bin/env bash
set -euo pipefail

# RS11 Option C — Lenovo SM 6.1 (GTX 1050 Mobile) Hardware Acceptance Runner
# Usage:
#   BONSAI_GGUF=/path/to/bonsai.gguf HUIHUI_GGUF=/path/to/huihui.gguf ./lenovo-validate.sh
# Optional:
#   LARGE_MOE_GGUF=/path/to/large-moe.gguf (for >2 GiB partial-residency + adaptive-cache run)

DIR=$(cd "$(dirname "$0")" && pwd)
OUT=${RS11_OUT:-"$DIR/lenovo-results-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$OUT"

export STRATA_EXPERIMENTAL_PASCAL=1

echo "== RS11 Lenovo Hardware Validation ==" | tee "$OUT/summary.log"
echo "Host: $(hostname) | Date: $(date -Is)" | tee -a "$OUT/summary.log"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/summary.log"
cat "$DIR/BASE_REVISION" "$DIR/CANDIDATE_COMMIT" | tee -a "$OUT/summary.log"

run_step() {
    local name=$1; shift
    echo "--- [$name] ---" | tee -a "$OUT/summary.log"
    if "$@" > "$OUT/${name}.log" 2>&1; then
        echo "PASS: $name" | tee -a "$OUT/summary.log"
    else
        echo "FAIL: $name (see $OUT/${name}.log)" | tee -a "$OUT/summary.log"
        return 1
    fi
}

# 1. Host unit tests (L1)
run_step L1-host-tests "$DIR/lib-tests" cuda:: expert_cache:: cpu_worker::

# 2. Direct NVRTC 12.x SM 6.1 compilation (f16 + q8 KV)
run_step L2-nvrtc-sm61 "$DIR/lib-tests" cuda::pascal_tests::pascal_nvrtc_compiles_sm61 --ignored --exact --nocapture

# 3. Cold + warm CUDA module load and host_mailbox
rm -rf "${XDG_CACHE_HOME:-$HOME/.cache}/rusting_strata"
run_step L2-module-cold "$DIR/lib-tests" cuda::pascal_tests::pascal_loads_module_and_host_mailbox --ignored --exact --nocapture
run_step L2-module-warm "$DIR/lib-tests" cuda::pascal_tests::pascal_loads_module_and_host_mailbox --ignored --exact --nocapture

# 4. Isolated kernel parity: DP4A GEMV/GEMM, KV decode/GQA/prefill, MoE mailbox coherence
run_step L2-dp4a-gemv-gemm "$DIR/lib-tests" cuda::pascal_tests::pascal_dp4a_gemv_and_gemm_match_cpu --ignored --exact --nocapture
run_step L2-kv-gqa-prefill "$DIR/lib-tests" cuda::pascal_tests::pascal_kv_decode_gqa_and_prefill_match_cpu --ignored --exact --nocapture
run_step L2-moe-mailbox "$DIR/lib-tests" cuda::pascal_tests::pascal_moe_mailbox_coherence_matches_cpu --ignored --exact --nocapture

# 5. Targeted compute-sanitizer checks (if compute-sanitizer is on PATH)
if command -v compute-sanitizer >/dev/null 2>&1; then
    run_step L3-sanitizer-gemv compute-sanitizer --tool memcheck "$DIR/lib-tests" cuda::pascal_tests::pascal_dp4a_gemv_and_gemm_match_cpu --ignored --exact --nocapture
    run_step L3-sanitizer-mailbox compute-sanitizer --tool memcheck "$DIR/lib-tests" cuda::pascal_tests::pascal_moe_mailbox_coherence_matches_cpu --ignored --exact --nocapture
else
    echo "SKIP: compute-sanitizer not found on PATH" | tee -a "$OUT/summary.log"
fi

# 6. Dense model parity (Bonsai 2B Q2_0, hd=256 -> --chunk 0)
if [[ -n "${BONSAI_GGUF:-}" ]]; then
    run_step L4-bonsai-dense env RS11_GGUF="$BONSAI_GGUF" RS11_CHUNK=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
else
    echo "UNAVAILABLE: set BONSAI_GGUF for dense parity" | tee -a "$OUT/summary.log"
fi

# 7. MoE parity: fully resident, partially resident, forced CPU (STRATA_EXPERT_MB=0), and batched prefill (chunk=32)
if [[ -n "${HUIHUI_GGUF:-}" ]]; then
    run_step L4-huihui-resident env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-prefill-chunk32 env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=32 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-partial-200mb env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 STRATA_EXPERT_MB=200 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-forced-cpu env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 STRATA_EXPERT_MB=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-cli-q8kv "$DIR/rustingstrata" generate --model "$HUIHUI_GGUF" --prompt "Hello" --max-tokens 16 --gpu --backend cuda --kv q8 --chunk 32
    # Insufficient-memory check (impossible VRAM margin must fail cleanly)
    if "$DIR/rustingstrata" generate --model "$HUIHUI_GGUF" --prompt "Hello" --max-tokens 4 --gpu --backend cuda --vram-margin 4096 > "$OUT/L4-vram-refusal.log" 2>&1; then
        echo "FAIL: L4-vram-refusal (expected failure on 4096 MiB margin)" | tee -a "$OUT/summary.log"
        exit 1
    else
        echo "PASS: L4-vram-refusal" | tee -a "$OUT/summary.log"
    fi
else
    echo "UNAVAILABLE: set HUIHUI_GGUF for MoE parity" | tee -a "$OUT/summary.log"
fi

# 8. Optional >2 GiB MoE partial-residency + adaptive caching test
if [[ -n "${LARGE_MOE_GGUF:-}" ]]; then
    run_step L5-large-moe-hybrid "$DIR/rustingstrata" generate --model "$LARGE_MOE_GGUF" --prompt "Explain cache locality in two sentences." --max-tokens 32 --gpu --backend cuda --vram-margin 256
fi

echo "== Completed: see $OUT/summary.log =="
