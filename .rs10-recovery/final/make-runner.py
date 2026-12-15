import pathlib, sys
flavor, source, dest = sys.argv[1:]
s = pathlib.Path(source).read_text()
header = '''# RS10 portable run: prebuilt test executables are mandatory for execution.
if (( ! list )); then
    [[ -n $lib_bin ]] || die "supply the bundled --lib-bin"
    if [[ $stages == L1 ]]; then [[ -n $cli_bin ]] || die "supply the bundled --cli-bin"; fi
fi
'''
s = s.replace('cuda=cuda::tests\n',header+'\ncuda=cuda::tests\n',1)
s = s.replace('revision=$(git rev-parse --verify HEAD 2>/dev/null || echo "unknown")',
              'revision=$(cat "$root/BASE_REVISION" 2>/dev/null || git rev-parse --verify HEAD 2>/dev/null || echo "unknown")',1)
start=s.index('if [[ " ${targets[*]} " == *" model "')
end=s.index('\nif [[ " ${targets[*]} " == *" cli "',start)
s=s[:start]+s[end:]
s=s.replace('      if [[ $target == model ]]; then reason=${reason:-$model_reason}; fi', '''      if [[ $name == "$bonsai" && ! -r ${RS05_B_GGUF:-} ]]; then
        reason=${reason:-"missing RS05_B_GGUF (Bonsai 2B Q2_0)"}
      elif [[ $name == "${moe_model:-}" && ! -r ${RS10_MOE_GGUF:-} ]]; then
        reason=${reason:-"missing RS10_MOE_GGUF (Huihui Q4_K_M)"}
      fi''')
if flavor != 'checkpoint':
    unit = 'cuda::pascal_tests' if flavor == 'upstream' else 'cuda::pascal_moe_test'
    s = s.replace('targets=() names=()',f'moe_kernel={unit}::pascal_resident_moe_k_quants_match_cpu\nmoe_model=gpu_model::pascal::pascal_resident_moe_matches_cpu\n\ntargets=() names=()',1)
    s = s.replace('      [[ $group != all && $group != kv ]] || add gpu "$kv" - kv','      [[ $group != all && $group != kv ]] || add gpu "$kv" - kv\n      [[ $group != all && $group != moe ]] || add gpu "$moe_kernel" - moe',1)
    s = s.replace('        [[ $group != all && $group != kv ]] || add gpu "$kv" "$tool" kv','        [[ $group != all && $group != kv ]] || add gpu "$kv" "$tool" kv\n        [[ $group != all && $group != moe ]] || add gpu "$moe_kernel" "$tool" moe',1)
    s = s.replace('    L4) [[ $group == all || $group == bonsai ]] || die "L4 supports bonsai"; add model "$bonsai" - bonsai ;;','''    L4)
      [[ $group != all && $group != bonsai ]] || add model "$bonsai" - bonsai
      [[ $group != all && $group != moe ]] || add model "$moe_model" - moe
      ;;''')
    s = s.replace('  run "$kind" "$limit"', '  if [[ $name == "$moe_model" ]]; then cmd=(env "RS10_MOE_LOGITS=$out/huihui.f32" "${cmd[@]}"); fi\n  run "$kind" "$limit"',1)
    s = s.replace('host() {\n  local name','host() {\n  add lib expert_cache::tests::pascal_expert_budget_includes_tables_and_never_reduces_slots\n  local name',1)
if flavor == 'fork':
    s = s.replace('bonsai=gpu_model::pascal::pascal_bonsai_decode_matches_cpu','bonsai=gpu_model::pascal::tests::rs05_b_bonsai_cuda')
    s = s.replace('module=$pascal::pascal_loads_module','module=$cuda::rs03_a_loads_pascal_module')
    s = s.replace('gemv=$pascal::pascal_q2_gemv_matches_cpu','gemv=$cuda::rs03_c_executes_pascal_dp4a_gemv')
    s = s.replace('kv=$pascal::pascal_kv_decode_matches_cpu','kv=cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode')
    a=s.index('  add lib "$pascal::pascal_architecture_policy"')
    b=s.index('  for name in',a)
    s=s[:a]+'  add lib gpu_model::pascal::tests::rs06_a_rejects_incompatible_arch_geometry_and_tensors\n'+s[b:]
    s = s.replace('  add cli pascal_cli_admission','  add cli flag_tests::rs05_u2_pascal_gate_rejects_dynamic_chunk')
pathlib.Path(dest).write_text(s.replace('cat "$root/BASE_REVISION"', 'cat "$(dirname "${BASH_SOURCE[0]}")/BASE_REVISION"'))
