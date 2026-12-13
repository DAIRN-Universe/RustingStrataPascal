#!/usr/bin/env bash
# Targeted Pascal validation harness for local/cuda-pascal (L1 host, L2 kernels, L3 sanitizers, L4 model regressions, L5 full acceptance).
set -euo pipefail
export LC_ALL=C
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
export RUSTFLAGS=${RUSTFLAGS:--C target-cpu=x86-64-v3}

usage() {
  cat <<'HELP'
Usage: tools/pascal-test.sh L1|L2|L3|L4|L5 [options]
  --group NAME         Select a kernel/model group (default: all)
  --sanitizer TOOL     L3 only: racecheck, memcheck, synccheck, initcheck, or all
  --timeout DURATION   Per-test GNU timeout (default: 600s; L5: 5400s)
  --build-timeout DURATION  Per-build timeout (default: 1800s)
  --lib-bin PATH       Prebuilt Rust library test executable
  --cli-bin PATH       Prebuilt Rust CLI test executable (L1/L5)
  --out DIRECTORY      New directory for run evidence
  --list               Print selected exact tests without executing anything
  --full               Explicitly authorize L5 full-model instrumentation
Compatibility: fast = L1; targeted = L1+L2; hardware = L1+L2+L4;
rs06-h = L2 geometry; acceptance = L5 (requires --full).
HELP
}
die() { printf '%s\n' "$*" >&2; exit 2; }

invocation=("$0" "$@")
level=${1:-}
case $level in ''|-h|--help) usage; exit 0 ;; esac
shift
group=all sanitizer=all limit= build_limit=1800s lib_bin= cli_bin= out= list=0 full=0
while (($#)); do
  case $1 in
    --list) list=1; shift; continue ;;
    --full) full=1; shift; continue ;;
  esac
  (($# >= 2)) || die "Missing value for $1"
  case $1 in
    --group) group=$2 ;;
    --sanitizer) sanitizer=$2 ;;
    --timeout) limit=$2 ;;
    --build-timeout) build_limit=$2 ;;
    --lib-bin) lib_bin=$2 ;;
    --cli-bin) cli_bin=$2 ;;
    --out) out=$2 ;;
    *) die "Unknown option: $1" ;;
  esac
  shift 2
done

case ${level^^} in
  L1|FAST) stages=L1 ;;
  L2) stages=L2 ;;
  L3) stages=L3 ;;
  L4) stages=L4 ;;
  L5|ACCEPTANCE) stages=L5 ;;
  TARGETED) stages="L1 L2" ;;
  HARDWARE) stages="L1 L2 L4" ;;
  RS06-H) stages=L2; group=geometry ;;
  *) die "Unknown validation level: $level" ;;
esac
if [[ $stages == L5 ]]; then
  [[ $group == all && $sanitizer == all ]] || die "L5 requires the complete selection"
  ((list || full)) || die "L5 requires --full and an approved Lenovo hardware acceptance plan"
  limit=${limit:-5400s}
else
  limit=${limit:-600s}
fi
for duration in "$limit" "$build_limit"; do
  [[ $duration =~ ^[0-9]+([.][0-9]+)?[smhd]?$ && $duration =~ [1-9] ]] || die "Invalid timeout: $duration"
done
case $sanitizer in all|racecheck|memcheck|synccheck|initcheck) ;; *) die "Unknown sanitizer: $sanitizer" ;; esac
[[ $stages == L3 || $sanitizer == all ]] || die "--sanitizer requires L3"

cuda=cuda::tests
launch=cuda::pascal_prefill::launch
prefill=cuda::pascal_prefill::hardware
attn=cuda::pascal_attention_test
kernels=cuda::pascal_kernel_test
model=gpu_model::pascal::tests
bonsai=$model::rs05_b_bonsai_cuda
module=$cuda::rs03_a_loads_pascal_module

targets=() names=() tools=() groups=()
add() {
  targets+=("$1") names+=("$2") tools+=("${3:--}") groups+=("${4:-host}")
}

host() {
  local name
  for name in pascal_kernel_policy_and_admission_bounds min_arch_error_rejects_pascal_and_older \
      min_arch_error_allows_volta_and_newer cubin_cache_key_changes_with_mma_fma \
      cache_key_depends_on_nvrtc_tag device_log_does_not_call_pascal_volta; do
    add lib "$cuda::$name"
  done
  add lib config::hadamard_rotation_is_the_matrix_product
  add lib config::hadamard_ssm_out_regroups_the_value_heads
  for name in rs04_b_checks_pascal_launch_contract rs05_b_checks_bonsai_prefill_boundary \
      rs06_h_checks_model_prefill_dispatch_and_extents rs07_g_checks_gqa6_and_integer_ratio_prefill_plans; do
    add lib "$launch::$name"
  done
  for name in rs06_a_allows_compatible_profile_with_other_name_and_size \
      rs06_a_rejects_incompatible_arch_geometry_and_tensors rs06_h_checks_model_capabilities_before_cuda \
      rs06_h_allows_compatible_dense_geometry_with_different_model_dimensions \
      rs06_h_checks_linear_kv_context_boundaries rs06_b_allows_ctx_512_to_4096_and_checks_vram_budget \
      rs07_a_streaming_rejects_resident_layers_over_n_layer rs07_a_pack_dense_stream_layout_alignment_and_bounds \
      rs07_classifies_unrecoverable_cuda_errors rs07_ptq_policy_layout_and_budget \
      rs07_g_64_layer_geometry_and_budget rs07_g_rejects_invalid_generalized_geometry \
      issue4_saved_valid_and_stream_fault_recovery issue4_context_truncation_cache_begin_and_cpu_logits; do
    add lib "$model::$name"
  done
  for name in rs05_u2_pascal_gate_rejects_dynamic_chunk rs05_u2_pascal_gate_rejects_video_and_image \
      rs06_a_pascal_gate_allows_generate_chat_score_serve_and_blocks_bench \
      rs07_pascal_flags_require_experimental_env; do
    add cli "flag_tests::$name"
  done
}

kernel() {
  local suite=$1 name=$2 tool=${3:--} stage=${4:-L2}
  if [[ $group == all || $group == "$suite" || ($stage == L2 && $group == geometry &&
       ( $suite == attention || $suite == decode || $suite == prefill || $suite == kv )) ]]; then
    add gpu "$name" "$tool" "$suite"
  fi
}

isolated() {
  if [[ $group == module || $stages == L5 ]]; then kernel module "$module"; fi
  kernel add "$cuda::rs03_b_executes_pascal_add"
  kernel gemv "$cuda::rs03_c_executes_pascal_dp4a_gemv"
  kernel gemm "$cuda::rs03_d_executes_pascal_fma_gemm"
  kernel dequant "$kernels::pascal_q2_dequant"
  kernel hadamard "$kernels::pascal_hadamard"
  kernel conv "$kernels::pascal_conv_fifo"
  kernel state "$kernels::pascal_delta_state"
  kernel prefill "$prefill::rs04_b_checks_pascal_tiled_prefill"
  kernel decode "$attn::rs06_h_checks_decode_geometry_matrix"
  kernel decode "$attn::rs07_g_checks_decode_gqa_6_and_odd_ratios"
  kernel kv "$attn::rs03_e_checks_fp16_kv_and_decode"
  kernel attention "$prefill::rs05_b_bonsai_attention_dispatch"
  kernel attention "$prefill::rs06_h_checks_bonsai_dispatch_extended_context"
  kernel attention "$prefill::rs06_h_checks_prefill_then_decode"
  kernel prefill "$prefill::pascal_prefill_additional_kv_heads"
  kernel prefill "$prefill::pascal_attention_16_4"
  kernel attention "$prefill::rs07_checks_16_4_model_dispatch"
  kernel attention "$prefill::rs07_g_checks_24_4_model_dispatch"
  kernel hadamard "$kernels::rs07_hadamard_4096"
  kernel hadamard "$kernels::rs07_hadamard_distinct_widths"
  kernel hadamard "$kernels::rs07_g_hadamard_1024_target_widths"
  kernel state "$kernels::rs07_delta_state_16_32"
  kernel state "$kernels::rs07_g_delta_state_16_48"
}

safety() {
  local tool=$1
  kernel attention "$prefill::pascal_tiled_sanitizer" "$tool" L3
  if [[ $group == prefill || $group == decode || $group == kv ]]; then
    kernel "$group" "$prefill::pascal_tiled_sanitizer" "$tool" L3
  fi
  kernel gemv "$cuda::rs03_c_executes_pascal_dp4a_gemv" "$tool" L3
  kernel gemm "$cuda::rs03_d_executes_pascal_fma_gemm" "$tool" L3
  kernel hadamard "$kernels::pascal_hadamard" "$tool" L3
  kernel state "$kernels::pascal_delta_state" "$tool" L3
  kernel attention "$prefill::rs07_checks_16_4_model_dispatch" "$tool" L3
  kernel hadamard "$kernels::rs07_hadamard_4096" "$tool" L3
  kernel hadamard "$kernels::rs07_hadamard_distinct_widths" "$tool" L3
  kernel hadamard "$kernels::rs07_g_hadamard_1024_target_widths" "$tool" L3
  kernel state "$kernels::rs07_delta_state_16_32" "$tool" L3
  kernel state "$kernels::rs07_g_delta_state_16_48" "$tool" L3
  case $tool in racecheck|synccheck) local selected=NA ;; *) local selected=$tool ;; esac
  kernel add "$cuda::rs03_b_executes_pascal_add" "$selected" L3
  kernel dequant "$kernels::pascal_q2_dequant" "$selected" L3
  kernel conv "$kernels::pascal_conv_fifo" "$selected" L3
}

for stage in $stages; do
  if [[ $group == rs07-ptq-integration ]]; then
    case $stage in
      L2)
        add gpu "$model::rs07_ptq_mixed_inference" - "$group"
        add gpu "$model::rs07_g_ptq_mixed_inference_24_4_48" - "$group" ;;
      L3)
        for tool in memcheck initcheck racecheck synccheck; do
          [[ $sanitizer == all || $sanitizer == "$tool" ]] || continue
          add gpu "$model::rs07_ptq_mixed_inference" "$tool" "$group"
          add gpu "$model::rs07_g_ptq_mixed_inference_24_4_48" "$tool" "$group"
        done ;;
      *) die "rs07-ptq-integration supports L2 and L3" ;;
    esac
    continue
  fi
  case $stage in
    L1) [[ $group == all || $group == host || $stages != L1 ]] || die "L1 supports only host"; host ;;
    L2) isolated ;;
    L3)
      for tool in racecheck memcheck synccheck initcheck; do
        if [[ $sanitizer == all || $sanitizer == "$tool" ]]; then safety "$tool"; fi
      done ;;
    L4)
      case $group in
        all)
          add model "$bonsai" - bonsai
          add model "$model::rs07_a_dense_streaming_profiles" - bonsai
          add model "$model::rs07_partial_forward_requires_reset" - bonsai
          add model "$model::issue4_context_truncation_and_prefix_miss_hardware" - bonsai ;;
        bonsai) add model "$bonsai" - bonsai ;;
        rs07-q2) add model "$model::rs07_a_dense_streaming_profiles" - rs07-q2 ;;
        bonsai-9b) add gpu "$model::rs07_bonsai_9b_logits" - bonsai-9b ;;
        issue4-fault) add model "$model::rs07_partial_forward_requires_reset" - issue4-fault ;;
        issue4-truncation) add model "$model::issue4_context_truncation_and_prefix_miss_hardware" - issue4-truncation ;;
        *) [[ $stages != L4 ]] || die "L4 supports bonsai, rs07-q2, bonsai-9b, issue4-fault, issue4-truncation" ;;
      esac ;;
    L5)
      host
      isolated
      add gpu "$model::rs07_ptq_mixed_inference" - ptq
      add gpu "$model::rs07_g_ptq_mixed_inference_24_4_48" - ptq
      add model "$bonsai" - bonsai
      add model "$model::rs07_a_dense_streaming_profiles" - bonsai
      add model "$model::rs07_partial_forward_requires_reset" - bonsai
      add model "$model::issue4_context_truncation_and_prefix_miss_hardware" - bonsai
      for tool in memcheck synccheck initcheck racecheck; do
        add model "$bonsai" "$tool" bonsai
        add gpu "$prefill::rs04_b_checks_pascal_tiled_prefill" "$tool" prefill
      done ;;
  esac
done

((" ${#names[@]} " > 0)) || die "No tests for group $group at $level"
selection() {
  local i
  for i in "${!names[@]}"; do
    printf '%s\t%s\t%s\t%s\n' "${targets[i]}" "${groups[i]}" "${tools[i]}" "${names[i]}"
  done
}
if ((list)); then
  printf 'TARGET\tGROUP\tSANITIZER\tEXACT_TEST\n'
  selection
  exit 0
fi

revision=$(git rev-parse --verify HEAD 2>/dev/null || echo "unknown")
if [[ -n $out ]]; then
  mkdir -- "$out"
  out=$(realpath -- "$out")
else
  out=$(mktemp -d "${TMPDIR:-/tmp}/pascal-validation.XXXXXXXX")
fi
printf 'Evidence directory %s\n' "$out"
evidence=$out/results.tsv
printf 'step\tstatus\texit_code\tseconds\tdetail\n' > "$evidence"
overall=0 step=0 label= started=0

record() {
  local status=$1 rc=$2 elapsed=$3 detail=$4
  printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$status" "$rc" "$elapsed" "$detail" | tee -a "$evidence"
  case $status in
    FAIL|INCOMPLETE) if ((overall == 0 || overall == 2)); then overall=$rc; fi ;;
    'NOT RUN') if ((overall == 0)); then overall=2; fi ;;
  esac
}

run() {
  local kind=$1 duration=$2; shift 2
  local log rc=0
  ((step += 1))
  printf -v log '%s/%03d.log' "$out" "$step"
  printf '%q ' "$@" > "${log%.log}.command"
  printf '\n' >> "${log%.log}.command"
  started=$SECONDS
  timeout --kill-after=10s "$duration" /usr/bin/time -o "${log%.log}.time" \
    -f 'elapsed_seconds=%e host_max_rss_KiB=%M' "$@" > "$log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "${log%.log}.exit"
  local elapsed=$((SECONDS - started))
  case $rc in
    124|137|129|130|143) record INCOMPLETE "$rc" "$elapsed" "$log (timeout or signal)"; return ;;
    0) ;;
    *) record FAIL "$rc" "$elapsed" "$log"; return ;;
  esac
  if [[ $kind != command ]] && ! awk '
      /^running / { runs++; if ($0 == "running 1 test") one++ }
      /^test result:/ { summaries++; if ($0 ~ /^test result: ok\. 1 passed; 0 failed; 0 ignored;/) passed++ }
      END { exit !(runs == 1 && one == 1 && summaries == 1 && passed == 1) }
    ' "$log"; then
    record INCOMPLETE 3 "$elapsed" "$log (expected exactly one passing test)"
  elif [[ $kind == racecheck ]] && ! grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$log"; then
    record INCOMPLETE 3 "$elapsed" "$log (missing clean Racecheck summary)"
  elif [[ $kind =~ ^(memcheck|synccheck|initcheck)$ ]] && ! grep -Eq 'ERROR SUMMARY: 0 errors([[:space:]]|$)' "$log"; then
    record INCOMPLETE 3 "$elapsed" "$log (missing clean sanitizer summary)"
  else
    record PASS 0 "$elapsed" "$log"
  fi
}

lib_reason= cli_reason= hw_reason= model_reason=
resolve() {
  local binary=$1 target=$2 artifact=$3
  local -n path=$binary reason=${binary%%_*}_reason
  if [[ -z $path ]]; then
    if ! command -v cargo >/dev/null || ! command -v python3 >/dev/null; then
      reason="cargo and python3 are required to resolve $target or supply a prebuilt binary"
      return
    fi
    label=build-$target
    run command "$build_limit" nice -n 15 cargo test --locked -j 2 --no-run --message-format=json "${@:4}"
    path=$(python3 - "$out/$(printf '%03d' "$step").log" "$target" <<'PY'
import json, sys
paths = []
with open(sys.argv[1]) as log:
    for line in log:
        if not line.startswith("{"): continue
        entry = json.loads(line)
        if entry.get("reason") == "compiler-artifact" and sys.argv[2] in entry["target"]["kind"]:
            if entry["profile"]["test"] and entry.get("executable"):
                paths.append(entry["executable"])
if len(paths) == 1:
    print(paths[0])
PY
)
  fi
  if [[ ! -f $path || ! -x $path ]]; then
    reason="missing or non-executable $artifact test binary"
  else
    path=$(realpath -- "$path")
    sha256sum -- "$path" >> "$out/binaries.sha256"
  fi
}

if [[ " ${targets[*]} " =~ \ (gpu|model)\  ]]; then
  export STRATA_EXPERIMENTAL_PASCAL=1
  if ! command -v nvidia-smi >/dev/null; then
    hw_reason='nvidia-smi is unavailable'
  elif ! nvidia-smi --query-gpu=name,uuid,compute_cap,memory.total,driver_version --format=csv,noheader > "$out/gpu.log" 2>&1; then
    hw_reason='NVIDIA driver/device unavailable, see gpu.log'
  elif ! grep -Eq ', 6\.1,' "$out/gpu.log"; then
    hw_reason='no visible SM 6.1 device, see gpu.log'
  elif [[ ${STRATA_NVRTC:-} != /* || ! -r ${STRATA_NVRTC:-} ]]; then
    hw_reason='set STRATA_NVRTC to the readable absolute NVRTC library path'
  elif [[ ${XDG_CACHE_HOME:-} != /* ]]; then
    hw_reason='set XDG_CACHE_HOME to an absolute revision cache directory'
  fi
fi
if [[ " ${targets[*]} " == *" model "* && -z $hw_reason ]]; then
  if [[ ! -r ${RS05_B_GGUF:-} || ! -f ${RS05_B_GGUF:-} ]]; then
    model_reason='missing RS05_B_GGUF (Bonsai 2B Q2_0)'
  fi
fi

if [[ " ${targets[*]} " == *" cli "* ]]; then
  resolve cli_bin bin CLI --bin rustingstrata
fi
if [[ " ${targets[*]} " == *" lib "* || ( -z $hw_reason && ( " ${targets[*]} " == *" gpu "* || -z $model_reason ) ) ]]; then
  resolve lib_bin lib library --lib
fi

for i in "${!names[@]}"; do
  name=${names[i]} tool=${tools[i]} target=${targets[i]}
  label=${groups[i]}/$tool/$name
  if [[ $tool == NA ]]; then
    record 'NOT APPLICABLE' - 0 'no shared-memory exchange or barriers'
    continue
  fi
  reason=$lib_reason exe=$lib_bin
  args=(--exact --nocapture --test-threads=1)
  case $target in
    cli) reason=$cli_reason; exe=$cli_bin ;;
    gpu|model)
      reason=${hw_reason:-$reason}
      args+=(--ignored)
      if [[ $target == model ]]; then reason=${reason:-$model_reason}; fi
      ;;
  esac
  if [[ $tool != - ]] && ! command -v compute-sanitizer >/dev/null; then
    reason=${reason:-compute-sanitizer unavailable}
  fi
  if [[ -n $reason ]]; then
    record 'NOT RUN' - 0 "$reason"
    continue
  fi
  cmd=("$exe" "$name" "${args[@]}")
  kind=test
  if [[ $tool != - ]]; then
    kind=$tool
    cmd=(compute-sanitizer --tool "$tool" --error-exitcode 99 "${cmd[@]}")
  fi
  if [[ $name == "$bonsai" ]]; then
    logit_tag=$tool
    if [[ $tool == - ]]; then logit_tag=plain; fi
    cmd=(env "RS05_B_LOGITS=$out/bonsai-$logit_tag.f32" "${cmd[@]}")
  fi
  run "$kind" "$limit" "${cmd[@]}"
done
exit "$overall"
