#!/usr/bin/env bash
set -euo pipefail

# RS11-A — Lenovo SM 6.1 (GTX 1050 Mobile) Hardware Acceptance Runner
# Extends RS11 with HD=256 batched prefill (--chunk 32/64/128), tile boundary parity,
# thermal monitoring, and automatic restoration of CPU Turbo Boost state.
#
# Usage:
#   BONSAI_GGUF=/path/to/bonsai.gguf HUIHUI_GGUF=/path/to/huihui.gguf ./lenovo-validate.sh
# Optional:
#   LARGE_MOE_GGUF=/path/to/large-moe.gguf

DIR=$(cd "$(dirname "$0")" && pwd)
OUT=${RS11A_OUT:-"$DIR/lenovo-results-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$OUT"

export STRATA_EXPERIMENTAL_PASCAL=1

# Save and restore CPU Turbo Boost state if readable/writable
TURBO_PATH=""
TURBO_ORIG=""
if [[ -f /sys/devices/system/cpu/intel_pstate/no_turbo ]]; then
    TURBO_PATH=/sys/devices/system/cpu/intel_pstate/no_turbo
    TURBO_ORIG=$(cat "$TURBO_PATH" 2>/dev/null || true)
elif [[ -f /sys/devices/system/cpu/cpufreq/boost ]]; then
    TURBO_PATH=/sys/devices/system/cpu/cpufreq/boost
    TURBO_ORIG=$(cat "$TURBO_PATH" 2>/dev/null || true)
fi

restore_env() {
    if [[ -n "$TURBO_PATH" && -n "$TURBO_ORIG" && -w "$TURBO_PATH" ]]; then
        printf '%s\n' "$TURBO_ORIG" > "$TURBO_PATH" 2>/dev/null || true
    fi
}
trap restore_env EXIT

log_thermals() {
    local tag=$1
    local gpu_t cpu_t vram_u
    gpu_t=$(nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "N/A")
    cpu_t=$(awk '{printf "%.1fC ", $1/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null || echo "N/A")
    echo "[thermal:$tag] GPU(C,MiB)=${gpu_t} | CPU=${cpu_t}| turbo_state(${TURBO_PATH:-none})=${TURBO_ORIG:-N/A}" >> "$OUT/thermals.log"
}

echo "== RS11-A Lenovo Hardware Validation ==" | tee "$OUT/summary.log"
echo "Host: $(hostname) | Date: $(date -Is)" | tee -a "$OUT/summary.log"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/summary.log"
cat "$DIR/BASE_REVISION" "$DIR/RS11_REVISION" "$DIR/CANDIDATE_COMMIT" | tee -a "$OUT/summary.log"
log_thermals "start"

run_step() {
    local name=$1; shift
    echo "--- [$name] ---" | tee -a "$OUT/summary.log"
    log_thermals "before-$name"
    if "$@" > "$OUT/${name}.log" 2>&1; then
        log_thermals "after-$name"
        echo "PASS: $name" | tee -a "$OUT/summary.log"
    else
        log_thermals "fail-$name"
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

# 4. Isolated kernel parity: DP4A GEMV/GEMM, KV decode/GQA/prefill, HD=256 tile boundaries, MoE mailbox coherence
run_step L2-dp4a-gemv-gemm "$DIR/lib-tests" cuda::pascal_tests::pascal_dp4a_gemv_and_gemm_match_cpu --ignored --exact --nocapture
run_step L2-kv-gqa-prefill "$DIR/lib-tests" cuda::pascal_tests::pascal_kv_decode_gqa_and_prefill_match_cpu --ignored --exact --nocapture
run_step L2-hd256-prefill-boundaries "$DIR/lib-tests" cuda::pascal_tests::pascal_hd256_batched_prefill_boundaries --ignored --exact --nocapture
run_step L2-moe-mailbox "$DIR/lib-tests" cuda::pascal_tests::pascal_moe_mailbox_coherence_matches_cpu --ignored --exact --nocapture

# 5. Targeted compute-sanitizer checks
if command -v compute-sanitizer >/dev/null 2>&1; then
    run_step L3-sanitizer-hd256 compute-sanitizer --tool memcheck "$DIR/lib-tests" cuda::pascal_tests::pascal_hd256_batched_prefill_boundaries --ignored --exact --nocapture
    run_step L3-sanitizer-mailbox compute-sanitizer --tool memcheck "$DIR/lib-tests" cuda::pascal_tests::pascal_moe_mailbox_coherence_matches_cpu --ignored --exact --nocapture
else
    echo "SKIP: compute-sanitizer not found on PATH" | tee -a "$OUT/summary.log"
fi

# 6. Dense HD=256 model (Bonsai 2B Q2_0): single-token regression + native batched prefill (--chunk 32/64/128)
if [[ -n "${BONSAI_GGUF:-}" ]]; then
    run_step L4-bonsai-chunk0 env RS11_GGUF="$BONSAI_GGUF" RS11_CHUNK=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-bonsai-chunk32 env RS11_GGUF="$BONSAI_GGUF" RS11_CHUNK=32 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-bonsai-chunk64 env RS11_GGUF="$BONSAI_GGUF" RS11_CHUNK=64 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-bonsai-chunk128 env RS11_GGUF="$BONSAI_GGUF" RS11_CHUNK=128 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-bonsai-cli-chunk64 "$DIR/rustingstrata" generate --model "$BONSAI_GGUF" --prompt "Explain how attention tiles fit into GPU shared memory." --max-tokens 32 --gpu --backend cuda --chunk 64
else
    echo "UNAVAILABLE: set BONSAI_GGUF for dense HD=256 parity and batched prefill" | tee -a "$OUT/summary.log"
fi

# 7. MoE regression: fully resident, batched prefill, partial residency, forced CPU, Q8 KV, VRAM refusal
if [[ -n "${HUIHUI_GGUF:-}" ]]; then
    run_step L4-huihui-resident env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-prefill-chunk32 env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=32 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-partial-200mb env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 STRATA_EXPERT_MB=200 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-forced-cpu env RS11_GGUF="$HUIHUI_GGUF" RS11_CHUNK=0 STRATA_EXPERT_MB=0 "$DIR/lib-tests" cuda::pascal_tests::pascal_model_parity --ignored --exact --nocapture
    run_step L4-huihui-cli-q8kv "$DIR/rustingstrata" generate --model "$HUIHUI_GGUF" --prompt "Hello" --max-tokens 16 --gpu --backend cuda --kv q8 --chunk 32
    if "$DIR/rustingstrata" generate --model "$HUIHUI_GGUF" --prompt "Hello" --max-tokens 4 --gpu --backend cuda --vram-margin 4096 > "$OUT/L4-vram-refusal.log" 2>&1; then
        echo "FAIL: L4-vram-refusal (expected failure on 4096 MiB margin)" | tee -a "$OUT/summary.log"
        exit 1
    else
        echo "PASS: L4-vram-refusal" | tee -a "$OUT/summary.log"
    fi
else
    echo "UNAVAILABLE: set HUIHUI_GGUF for MoE regression" | tee -a "$OUT/summary.log"
fi

# 8. Optional >2 GiB MoE hybrid test
if [[ -n "${LARGE_MOE_GGUF:-}" ]]; then
    run_step L5-large-moe-hybrid "$DIR/rustingstrata" generate --model "$LARGE_MOE_GGUF" --prompt "Explain cache locality in two sentences." --max-tokens 32 --gpu --backend cuda --vram-margin 256
fi

log_thermals "end"
echo "== Completed: see $OUT/summary.log and $OUT/thermals.log =="
