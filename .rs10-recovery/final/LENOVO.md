# RS10 hardware validation on Lenovo

Use the prebuilt executables in this archive. Run each archive in its own directory and assign each one a separate results and cubin cache directory. The checkpoint tests the original dense candidate. The upstream and fork archives test resident MoE and include their dense regression.

## Before running

1. Before unpacking, place the archive and its matching `.tar.gz.sha256` file in the same directory and run `sha256sum -c <archive>.tar.gz.sha256` with the actual archive name. From the unpacked archive, run `sha256sum -c SHA256SUMS`. Record `BASE_REVISION`, `SOURCE_TREE` if included, the SHA-256 of `source.patch` if included, `TOOLCHAIN`, and the binary hashes. The exact source for an experimental bundle is its base commit plus that patch. Neither resident MoE bundle requires a checkout or recompilation on Lenovo.
2. Record `nvidia-smi -q`, `compute-sanitizer --version`, `getconf GNU_LIBC_VERSION`, and `ldd ./lib-tests ./cli-tests ./rustingstrata`. Record the NVIDIA driver and actual NVRTC and builtins library versions, paths, and hashes. The Acer executables use x86-64-v3. Check `ELF-VERSIONS` against the Lenovo libraries. If a binary cannot run, record the blocker and request another artifact.
3. Point `STRATA_NVRTC` to the absolute path of the working NVRTC 12.x library. Set `CUDA_VISIBLE_DEVICES` to the GTX 1050 Mobile. Use the standalone bundle's existing `pascal-test.sh` with its `--lib-bin` pointing at the bundled `lib-tests`. Hardware runs are serialized. Preserve existing power settings and log available VRAM before and after each run and the sampled peak during the run.
4. Set `RS05_B_GGUF` to the verified Bonsai 2B Q2_0 file. Its recorded SHA-256 is `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`. For the MoE archives, set `RS10_MOE_GGUF=/opt/models/Huihui-MoE-1B-A0.6B-SFT.Q4_K_M.gguf`. The pinned publisher lists SHA-256 `66b53d8dc68334d5c60983017f47d2dd265a6c0645d1407e82092cc096a209d1`. Verify both with `sha256sum` and preserve the metadata and hashes with the results. Set `RS10_BOOLE_GGUF` to the local Boole model path if available. A different model file requires matching the recorded identity and inventory before interpreting the numerical result.
5. Create a fresh evidence directory. Set `XDG_CACHE_HOME` to a fresh absolute directory within it before the first module probe. Reuse that directory for all later runs of this archive. Run with the default Pascal launch and KV options. The runner sets `STRATA_EXPERIMENTAL_PASCAL=1` for its hardware tests.

## Exact suites

```bash
set -euo pipefail
bundle=$PWD
results=$(mktemp -d "$PWD/rs10-evidence.XXXXXX")
export XDG_CACHE_HOME="$results/cache"
export STRATA_NO_GRAPH=1
runner="$bundle/pascal-test.sh"
lib="$bundle/lib-tests"

"$runner" L2 --group module --lib-bin "$lib" --timeout 1800s --out "$results/module-cold"
if [[ $(cat "$bundle/BASE_REVISION") != 13c9035f88255f1f844c83069632b40001d467e3 ]]; then
  "$runner" L2 --group module --lib-bin "$lib" --timeout 600s --out "$results/module-warm"
fi

for group in gemv kv; do
  "$runner" L2 --group "$group" --lib-bin "$lib" --timeout 600s --out "$results/L2-$group"
  for sanitizer in memcheck initcheck racecheck synccheck; do
    "$runner" L3 --group "$group" --sanitizer "$sanitizer" --lib-bin "$lib" \
      --timeout 600s --out "$results/L3-$group-$sanitizer"
  done
done
"$runner" L4 --group bonsai --lib-bin "$lib" --timeout 1800s --out "$results/L4-bonsai"
```

The fork module test asserts both cold and warm behavior itself, so run it once on an empty revision cache. Keep the cubin identity and the cold and warm logs. Required results must contain exactly one completed test and zero sanitizer findings. Missing tools, timeouts and skipped tests remain pending.

The MoE bundles additionally run:

```bash
"$runner" L2 --group moe --lib-bin "$lib" --timeout 600s --out "$results/L2-moe"
for sanitizer in memcheck initcheck racecheck synccheck; do
  "$runner" L3 --group moe --sanitizer "$sanitizer" --lib-bin "$lib" \
    --timeout 600s --out "$results/L3-moe-$sanitizer"
done
"$runner" L4 --group moe --lib-bin "$lib" --timeout 1800s --out "$results/L4-moe"
```

The MoE kernel probe checks GPU-selected expert IDs and resident slots, Q4_K and Q6_K routed DP4A GEMV, and expert combine against CPU references. The Huihui L4 fixture checks prompt and forced-token logits against the CPU, the final layer's selected experts and GPU slot mapping, zero mailbox and CPU worker use, full device-resident expert pools, and an insufficient-VRAM refusal. Preserve the logits file, checksum, reported relative L2 and max abs errors, expert slots, and memory samples.

## CLI and refusal checks

Run Huihui only for the two MoE archives. Keep the exact generated output and stderr. The frozen checkpoint supports only the Bonsai dense CLI regression.

```bash
run=(./rustingstrata generate --model "$RS10_MOE_GGUF" --prompt 'Why is the sky blue?' -n 32
     --gpu --backend cuda --device 0 --kv f16 --ctx 256 --chunk 0 --mtp 0)
STRATA_EXPERIMENTAL_PASCAL=1 "${run[@]}" --vram-margin 256 >"$results/huihui-cli.log" 2>&1
rg -n 'sm_61|resident experts|GPU memory|prompt .*tok' "$results/huihui-cli.log"

if env -u STRATA_EXPERIMENTAL_PASCAL "${run[@]}" --vram-margin 256 >"$results/no-opt-in.log" 2>&1; then exit 1; fi
if STRATA_EXPERIMENTAL_PASCAL=1 "${run[@]}" --vram-margin 4096 >"$results/insufficient-vram.log" 2>&1; then exit 1; fi
if [[ -n ${RS10_BOOLE_GGUF:-} ]]; then
  if STRATA_EXPERIMENTAL_PASCAL=1 ./rustingstrata generate --model "$RS10_BOOLE_GGUF" \
      --prompt 'Test' -n 1 --gpu --backend cuda --device 0 --kv f16 --ctx 256 --chunk 0 --mtp 0 \
      >"$results/boole-refusal.log" 2>&1; then exit 1; fi
fi
```

Review each failure log for the specific expected refusal. For Boole, record whether the actual file first fails a supported-operation or tensor contract, or the VRAM budget. To test the Q8 KV and batch refusals, rerun Huihui with `--kv q8` and `--chunk 32` separately in place of the original values. Verify no refusal ran CPU or Vulkan inference, and no experts were offloaded. Other architectures remain outside this Lenovo hardware claim.

Return the evidence directories, failure logs, archive and binary hashes, model hashes, and the exact result for every required check. Keep main promotion and the upstream PR pending until the results have been reviewed.
