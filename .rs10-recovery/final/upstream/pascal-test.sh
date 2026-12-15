#!/usr/bin/env bash
# Targeted Pascal validation harness (L1 host, L2 kernels, L3 sanitizers, L4 model regressions, L5 full acceptance).
set -euo pipefail
export LC_ALL=C
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${RS10_SOURCE_ROOT:-$root}"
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
  ((list || full)) || die "L5 requires --full and an approved SM 6.1 hardware acceptance plan"
  limit=${limit:-5400s}
else
  limit=${limit:-600s}
fi
for duration in "$limit" "$build_limit"; do
  [[ $duration =~ ^[0-9]+([.][0-9]+)?[smhd]?$ && $duration =~ [1-9] ]] || die "Invalid timeout: $duration"
done
case $sanitizer in all|racecheck|memcheck|synccheck|initcheck) ;; *) die "Unknown sanitizer: $sanitizer" ;; esac
[[ $stages == L3 || $sanitizer == all ]] || die "--sanitizer requires L3"

# RS10 portable run: prebuilt test executables are mandatory for execution.
if (( ! list )); then
    [[ -n $lib_bin ]] || die "supply the bundled --lib-bin"
    if [[ $stages == L1 ]]; then [[ -n $cli_bin ]] || die "supply the bundled --cli-bin"; fi
fi

cuda=cuda::tests
pascal=cuda::pascal_tests
bonsai=gpu_model::pascal::pascal_bonsai_decode_matches_cpu
module=$pascal::pascal_loads_module
gemv=$pascal::pascal_q2_gemv_matches_cpu
kv=$pascal::pascal_kv_decode_matches_cpu

moe_kernel=cuda::pascal_tests::pascal_resident_moe_k_quants_match_cpu
moe_model=gpu_model::pascal::pascal_resident_moe_matches_cpu

targets=() names=() tools=() groups=()
add() {
  targets+=("$1") names+=("$2") tools+=("${3:--}") groups+=("${4:-host}")
}

host() {
  add lib expert_cache::tests::pascal_expert_budget_includes_tables_and_never_reduces_slots
  local name
  add lib "$pascal::pascal_architecture_policy"
  add lib "$pascal::pascal_decode_dispatch"
  add lib "$pascal::pascal_rejects_unsupported_kv_settings"
  add lib gpu_model::pascal::pascal_requires_recurrent_layout
  for name in min_arch_error_rejects_pascal_and_older min_arch_error_allows_volta_and_newer \
      arch_support_error_rejects_cuda13_on_sm70 arch_support_error_allows_cuda12_on_sm70 \
      arch_support_error_allows_cuda13_on_turing_and_newer turing_fma_only_for_turing_without_tensor_cores \
      cubin_cache_key_changes_with_mma_fma kernel_names kernel_names_tu11x_dp4a dyn_shmem_need_per_family; do
    add lib "$cuda::$name"
  done
  add lib config::hadamard_rotation_is_the_matrix_product
  add lib config::hadamard_ssm_out_regroups_the_value_heads
  add cli pascal_cli_admission
}

for stage in $stages; do
  case $stage in
    L1) [[ $group == all || $group == host ]] || die "L1 supports host"; host ;;
    L2)
      [[ $group != all && $group != module ]] || add gpu "$module" - module
      [[ $group != all && $group != gemv ]] || add gpu "$gemv" - gemv
      [[ $group != all && $group != kv ]] || add gpu "$kv" - kv
      [[ $group != all && $group != moe ]] || add gpu "$moe_kernel" - moe
      ;;
    L3)
      for tool in memcheck initcheck racecheck synccheck; do
        [[ $sanitizer == all || $sanitizer == "$tool" ]] || continue
        [[ $group != all && $group != gemv ]] || add gpu "$gemv" "$tool" gemv
        [[ $group != all && $group != kv ]] || add gpu "$kv" "$tool" kv
        [[ $group != all && $group != moe ]] || add gpu "$moe_kernel" "$tool" moe
      done
      ;;
    L4)
      [[ $group != all && $group != bonsai ]] || add model "$bonsai" - bonsai
      [[ $group != all && $group != moe ]] || add model "$moe_model" - moe
      ;;
    L5) die "RS10 L5 requires a separately planned acceptance run" ;;
  esac
done
((${#targets[@]})) || die "No matching tests for $level $group"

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

revision=$(cat "$(dirname "${BASH_SOURCE[0]}")/BASE_REVISION" 2>/dev/null || git rev-parse --verify HEAD 2>/dev/null || echo "unknown")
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
      if [[ $name == "$bonsai" && ! -r ${RS05_B_GGUF:-} ]]; then
        reason=${reason:-"missing RS05_B_GGUF (Bonsai 2B Q2_0)"}
      elif [[ $name == "${moe_model:-}" && ! -r ${RS10_MOE_GGUF:-} ]]; then
        reason=${reason:-"missing RS10_MOE_GGUF (Huihui Q4_K_M)"}
      fi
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
  if [[ $name == "$moe_model" ]]; then cmd=(env "RS10_MOE_LOGITS=$out/huihui.f32" "${cmd[@]}"); fi
  run "$kind" "$limit" "${cmd[@]}"
done
exit "$overall"
