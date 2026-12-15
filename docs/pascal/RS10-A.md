# RS10-A — Minimal upstream Pascal CUDA extraction

## Review and local candidate commit

`f06702168a892cf93b38845e776b11f17d899de7` is the reviewed local commit on `contrib/pascal-core`. Its sole parent is the verified official base `cf011c88759baa8a23aa0a2791898b67e5d4d7ea`. The committed diff matches the staged review snapshot and the worktree is clean. The branch stays unpublished.

- Pascal KV admission validates the raw K/V environment values. The ordinary CUDA parser treats unknown strings as FP16, so checking its decoded value alone let malformed settings through. Empty, misspelled, quantized and legacy Q8 settings now fail for the Pascal profile. The regular CUDA parser retains its upstream behavior.
- Recurrent layout admission requires a DeltaNet layer and the established 16-group, 16-value-head, 128-state, 2048-inner, four-sample-convolution geometry. The previous attention-only exception could pass zero groups to the dense Hadamard recurrence permutation, which divides by the group count.
- Library entry points reject Pascal splits before device copy-rate probes, RPC before the first remote token dispatch, slot batching before slot lookup, and prompt-cache load or persistence before file access. These checks apply to the experimental backend only.
- The locked Acer `cargo check --tests` passed in 5.32 s with Rust/Cargo 1.100.1. All 17 exact L1 tests passed, including the new KV-mode and recurrent-layout regressions. The CLI and library test builds took 105 s and 82 s respectively. The runner recorded test commands, times, exits and executable hashes under `/tmp/rs10-a-commit-review/L1/`.
- GNU CPP output matched the official base byte for byte for 588 CUDA configurations, covering 12 architecture/math profiles from SM70 to SM120 with all 49 K/V combinations, and two HIP profiles. The SM 6.1 source excluded the unsupported instruction families. SM 6.0, SM 6.2 and quantized Pascal KV preprocessing failed as intended. The checked script and output are `check-cuda-source.sh` and `cuda-source.log` in the evidence directory. The shared CUDA source change still gives newer CUDA profiles new cubin cache keys.
- Formatting remains unavailable on Acer because rustfmt is absent. No toolchain change was made. Patch whitespace checks passed.

The reviewed patch changes eight source files with 658 additions and 19 deletions over the same official base.

| File | Added | Deleted |
| --- | ---: | ---: |
| `src/backend.rs` | 2 | 0 |
| `src/cuda/kernels.cu` | 23 | 4 |
| `src/cuda/mod.rs` | 122 | 11 |
| `src/cuda/pascal_tests.rs` | 196 | 0 |
| `src/gpu_model.rs` | 27 | 2 |
| `src/gpu_model/pascal.rs` | 206 | 0 |
| `src/gpu_model/prefill.rs` | 4 | 0 |
| `src/main.rs` | 78 | 2 |

The exact review diff is `/tmp/rs10-a-commit-review/pascal-core.patch` (SHA-256 `42fd6263d2f8de6ad252e393810cf572e879900b90ac636ba9b81672ea69f78c`). The revised test runner is at `/tmp/rs10-a-commit-review/tools/pascal-test.sh` and stays outside the contribution.

**RS10-B remains pending.** No NVRTC module load, GPU comparison or sanitizer run was performed for the candidate. The RS09 reports remain historical evidence.

## Decode-only extraction for review

The follow-up authorized a decode-only slice. The local worktree at `/tmp/RustingStrata-RS10-A` contains the implementation on `contrib/pascal-core`, based directly on the fetched official `cf011c88759baa8a23aa0a2791898b67e5d4d7ea`. It is an uncommitted review patch. The branch tip is still the upstream base. No candidate commit, publication, or hardware run was performed.

The experimental profile is selected by `STRATA_EXPERIMENTAL_PASCAL=1` and explicit `generate --gpu --backend cuda`. It requires exact SM 6.1 and NVRTC 12.x. The loader reuses upstream resident load with `chunk = 0`, one slot, and no drafts. Prompt ingestion uses upstream `step_all`. Decode uses the existing single-token forward, native Q2_0 DP4A GEMV, fused norm/RoPE/FP16 KV store and per-head `attn_decode_256 → attn_merge`. Graph capture is disabled for the Pascal profile.

Admission requires a resident dense `qwen35` model with the existing explicit-sign Hadamard v2 block-512 tied-head layout, Q2_0 projection weights, F32 auxiliary tensors, gated 8-query/2-KV-head attention at width 256, and the supported DeltaNet shape where present. The check validates each tensor's type, shape and extent, the resident weights and KV against available memory and margin, the actual decode buffers, and selected function resources before inference. The ordinary allocator also enforces its allocation margin. Context is bounded to 4–4096 tokens. The profile rejects other architectures, batched GEMV and GEMM, batched prefill, MoE, host KV or CPU mailboxes, quantized KV, CUDA Graph capture, draft and adapter modes, prompt caches, RPC and split models, vision, and streaming. Pascal errors propagate through the explicit loader. Ordinary upstream backend selection is preserved when opt-in is absent.

| Changed file | Added | Deleted | Purpose |
| --- | ---: | ---: | --- |
| `src/backend.rs` | 2 | 0 | Expose the active Pascal restriction to common model entry points. |
| `src/cuda/kernels.cu` | 23 | 4 | Guard the pre-Volta source profile, tensor-core helper, Turing prefill paths, and three mailbox wait sites. |
| `src/cuda/mod.rs` | 111 | 11 | Pin device and NVRTC admission, check native cubin and launch resources, and enforce one-token CUDA dispatch. |
| `src/cuda/pascal_tests.rs` | 179 | 0 | Host architecture/dispatch tests and ignored module, GEMV and KV-attention probes. |
| `src/gpu_model.rs` | 22 | 2 | Add the explicit resident loader and enforce token, slot and batch limits at the shared model entry points. |
| `src/gpu_model/pascal.rs` | 193 | 0 | Validate the dense model and its resident buffers and compare the complete generation path to CPU. |
| `src/gpu_model/prefill.rs` | 3 | 0 | Reject batched, cached and slot-prefill entry points for Pascal. |
| `src/main.rs` | 78 | 2 | Fail closed for unsupported commands/options, bypass calibration for explicit Pascal generation, and test CLI admission. |
| **Total** | **611** | **19** | **8 files** |

The original release-based contribution spans 18 files and adds 5,636 lines. The decode-only patch removes roughly 89% of its added lines. It omits the fork's tiled prefill, streaming, PTQ conversion, Hadamard and MTP extensions, RPC support, and fork infrastructure. Further review can check whether the guarded backend remains confined enough to remove the duplicate inventory check on the general loader without weakening the public `GpuModel::gpu` boundary.

Review patch `/tmp/rs10-a-review/pascal-core.patch`, SHA-256 `2e8579d46e89e972cb29f27c1356015fa7da5435ff8b63df410cdfe76c492ca1`. The patch includes new files. It applies cleanly to the official base and reproduces all eight working-tree files byte for byte. The adapted runner sits outside the candidate at `/tmp/rs10-a-review/tools/pascal-test.sh`.

### Candidate validation on Acer

- Rust/Cargo 1.100.1. Final locked `cargo check --tests` passed in 5.82 s with the shared Acer target directory. Raw output is in `/tmp/rs10-a-review/check.log`. The four GPU fixtures were discovered as ignored tests in the candidate library executable.
- The final L1 harness passed all 15 exact tests with zero skips: architecture, decode dispatch, CLI admission, 10 existing CUDA policy/resource tests, and two upstream Hadamard tests. The final CLI test build took 101 s. The unchanged library test executable was built in 91 s in the initial L1 run and reused. Exact commands, logs, runtimes, and binary SHA-256 sums are in `/tmp/rs10-a-review/L1-final/`.
- GNU C preprocessor outputs matched the upstream source byte-for-byte across 18 configurations covering SM70 tensor/FMA, SM75 tensor/FMA, SM80 and SM86 with KV template modes 0, 1 and 4. The representative HIP configuration also matched. Pascal preprocessing omitted MMA, ldmatrix, async-copy instructions and nanosleep, and rejected SM60, SM62 and quantized KV profiles. These are source checks. The changed source text gives newer CUDA profiles a new cache key even though the sampled preprocessed code matches.
- `cargo fmt --all -- --check` was unavailable because rustfmt is missing. No toolchain component was installed. Patch whitespace check passed.
- Direct GPU comparisons remain ignored on Acer. GEMV compares deterministic Q2_0 projections against CPU dequantization with equivalent input rounding at relative L2 ≤ 1e-4. FP16 KV storage compares bits exactly and attention compares the gated causal result against f64 softmax at relative L2 ≤ 1e-5. The full-model check preserves the fork fixture's CPU threshold of relative L2 ≤ 0.05 and max absolute error ≤ 1.0, allowing accumulated quantized GEMV approximation. It checks a fixed 65-token prompt, four forced continuation tokens, and the separate greedy path on the same CPU sequence. All reference tolerances remain untested on the extraction.

### RS10-B commands after review

Freeze the reviewed source and use a test binary built from that same revision, with an approved local Lenovo build or a portable Acer artifact using `RUSTFLAGS="-C target-cpu=x86-64-v3"`. Set `STRATA_NVRTC` to the validated absolute NVRTC 12.x library, set `CUDA_VISIBLE_DEVICES` for the SM 6.1 card, and use a new absolute `XDG_CACHE_HOME` for the cold module probe. Record the NVIDIA environment and the binary/model hashes as described in the initial audit. The runner sets `STRATA_EXPERIMENTAL_PASCAL=1` for hardware probes. Reuse the cache for all subsequent cases, including the warm module rerun.

```bash
"$runner" L2 --group module --lib-bin "$lib_test" --timeout 1800s --out "$results/L2-module-cold"
"$runner" L2 --group module --lib-bin "$lib_test" --timeout 600s --out "$results/L2-module-warm"
for group in gemv kv; do
  "$runner" L2 --group "$group" --lib-bin "$lib_test" --timeout 600s --out "$results/L2-$group"
  for tool in memcheck initcheck racecheck synccheck; do
    "$runner" L3 --group "$group" --sanitizer "$tool" --lib-bin "$lib_test" \
      --timeout 600s --out "$results/L3-$group-$tool"
  done
done
"$runner" L4 --group bonsai --lib-bin "$lib_test" --timeout 1800s --out "$results/L4"
```

Archive the produced cubin files and check cold versus warm timing and cache entries against the same source and toolkit. Set `RS05_B_GGUF` to the hash-verified Bonsai 2B Q2_0 file before L4. Run the CLI positive and negative cases in the initial audit. L4 exercises inherited Hadamard, RoPE, convolution and DeltaNet in the complete resident path. If L4 fails or L3 leaves any production path unresolved, isolate and sanitize the affected operation. L5 remains a separate plan.

**Decision for the follow-up: stop for review before RS10-B.** Acer evidence covers the review patch only. RS09 smoke results remain historical. Native NVRTC module compilation/load, Lenovo GPU/CPU parity, sanitizers and independent SM70+ hardware checks are unrun.

## Initial audit before decode-only extraction was authorized

**Decision: NO-GO for RS10-B.** The source branch does not contain a standalone production admission and fallback change that can be applied within this stage's exclusions. Stop before widening the patch. The token-by-token path gives a plausible next extraction, with the dependencies below.

## Revisions and patch accounting

| Item | Revision |
| --- | --- |
| Official main, fetched directly from RustingStudio on Acer | `cf011c88759baa8a23aa0a2791898b67e5d4d7ea` |
| Official v1.8.3 release | `6a41cfabe08c82b9ba312a4a8a28aeec0d45d13a` |
| Fork main with RS09 acceptance report | `13c9035f88255f1f844c83069632b40001d467e3` |
| RS09 hardware-tested integration | `c38557856b52d76f65e760ff860372e0024dbc21` |
| RS09 extraction source, `contrib/pascal-v1.8.3` | `e9b284fd159feedf591f2e521770169bfd72c403` |
| Local `contrib/pascal-core` | `cf011c88759baa8a23aa0a2791898b67e5d4d7ea`, clean base checkout at `/tmp/RustingStrata-RS10-A` |
| Candidate SHA | None. No extraction commit. |

The requested branch has zero changed files, zero additions and zero deletions versus official main. The RS10-A report is the sole working-tree addition in the original checkout. It records the audit and test plan outside the upstream patch.

The RS09 contribution adds 5,636 lines and removes 133 in 18 files over v1.8.3. The direct tree comparison to official main spans 28 files, 5,688 additions and 1,416 deletions. That comparison includes upstream RPC and Jinja changes absent from the release-based contribution. Official main adds 1,287 lines and removes 56 across 14 files since v1.8.3. CUDA source and the CUDA loader are identical between v1.8.3 and this upstream head. The model, CLI, and prefill entry points moved. In particular, the new RPC path can load model partitions, which would be an additional admission boundary if Pascal were enabled in the shared constructor.

The maintainer asks for a small architecture and fallback change, CPU output comparisons, and preservation of the paths used by newer cards. Earlier Issue #2 describes the separate tiled prefill stage. [Maintainer response](https://github.com/RustingStudio/RustingStrata/issues/110#issuecomment-7671460849) · [Fork Issue #2](https://github.com/DAIRN-Universe/RustingStrataPascal/issues/2) · [Official base](https://github.com/RustingStudio/RustingStrata/commit/cf011c88759baa8a23aa0a2791898b67e5d4d7ea)

## Audit

| Area | Official implementation and extraction dependencies |
| --- | --- |
| Admission | `Gpu::new` calls `min_arch_error` before compiling. Pre-Volta yields an error with `CUDA init` context. Automatic backend resolution treats that context as a reason to try Vulkan. The CLI also has a separate user-controlled CPU fallback. Keep both upstream defaults for ordinary starts. A future Pascal request should require exact SM 6.1, `STRATA_EXPERIMENTAL_PASCAL=1`, and an explicit CUDA path that propagates refusals. The fork uses a distinct model loader and constructor for this reason. |
| NVRTC | `Gpu::new` formats `sm_{major}{minor}`, and `nvrtc::cubin` passes it as `--gpu-architecture`. The cache incorporates source, architecture, toolkit version and extra options. Keep the existing cache layout and require a verified NVRTC 12.x for SM 6.1 before any cache hit. Retain the existing Volta/toolkit policy. |
| Instruction selection | `mma16816` has an upstream scalar FMA branch. For Pascal, keep tensor-core MMA and `ldmatrix` out of the selected device code. Volta `mma884` declarations need an architecture guard. Synchronous copies already exist below SM 8.0. Separate `MMA_FMA` from the Turing-only prefill choices (`gemmi*` DP4A and the FP16x2 attention path) when compiling the Pascal profile. Native DP4A remains available for validated quantized GEMV. CUDA source also has three mailbox `__nanosleep` sites which must be compiled out of the Pascal path, even if dense inference never invokes them. Their host callers must be rejected before launch. |
| Module load | Keep source definitions and resolved entry points in agreement. Upstream selects int8 and TU11x functions via `kernel_names_with` and configures function attributes during load. For Pascal, verify binary SM, static plus dynamic shared memory, thread limits and positive occupancy for every admitted launch. Volta carveout policy is inappropriate on Pascal. Compiling a full module does not establish that all of its functions can run within 48 KiB. |
| Minimum decode kernels | Reuse upstream Q2_0 DP4A GEMV, FP16 KV store, `attn_decode_256` and `attn_merge`. The fork's default production decode constrains gated attention to HD=256, eight query heads, two KV heads, and one token. It forces per-head decode, shares the same partial-stride and split-count contract with merge, and validates the buffers. Preserve the remaining upstream dense operations that the admitted graph actually calls, including the existing Hadamard layout and DeltaNet/conv for Bonsai. Their paths still need candidate-specific evidence. |
| Batched prefill | Upstream's HD=256 launcher requests `2 × (64 + 2 × 32) × (256 + 8) + 2 × 64 × (32 + 8) = 72,704` bytes. Even omitting Volta P staging leaves 67,584 bytes. The target has 49,152 bytes. The RS09 model uses `attn_prefill_m_at`, fork-specific tiled entry points, and scratch/KV extent checks. Keeping scalar FMA alone neither fixes this resource limit nor connects the fallback to dispatch. |
| Newer CUDA and other backends | Preserve Volta MMA884 or its existing FMA override, Turing MMA1688 or existing TU11x FMA/DP4A policy, Ampere+ MMA16816 and int8 selection, and the existing Turing and Ampere resource/async-copy decisions. Preserve HIP/Vulkan dispatch. CUDA source is shared with HIP, so CUDA-only guards need a HIP exclusion or identical HIP preprocessing. |

## Extraction boundary and reductions

A decode-only resident profile could use upstream `GpuModel::load(..., chunk = 0, ...)` and `prefill_with → step_all → step` for prompt ingestion. With default settings this avoids batched attention and batched GEMM dispatch. Reject `STRATA_VERIFY_GEMM` overrides that can select GEMM even at one token, and keep the Pascal attention launch independent of the default grouped-decode threshold. Use an explicit fixed zero chunk and ensure calibration, dynamic prefill or alternate entry points cannot re-enable batching. Also test greedy generation through `step_greedy → verify_greedy → verify_run`. The prefill route uses `step`, so a prompt-only test misses that separate decode entry. This is a proposed reduction and has no candidate execution evidence.

The fork's admission cannot simply be moved to that route. Its resource check references the tiled-prefill geometry and segment entry points, and its resident budget shares `stream_layer_layout` and `weight_layout` with dense streaming and PTQ conversion. Decouple fixed decode geometry, model tensor inventory and checked resident allocation accounting before enabling the route. Preserve pre-launch checks for the KV ranges, split scratch, GEMV widths and loaded function resources. A buildable module or a one-line architecture threshold change cannot enforce these contracts. The reviewed source has neither this decode-only composition nor its integrated CPU-reference test.

For the first production slice, restrict admission to explicit CUDA, SM 6.1, a single GPU and slot, fixed FP16 KV, the initial context bound of 4,096 tokens, default kernel settings, a fully resident validated dense tensor layout, and token-by-token execution. Reuse the existing 512-element Hadamard layout if required by the Q2_0 regression fixture. Keep Hadamard extensions, alternate attention segments/geometries, batched prefill, PTQ unpack, MoE and mailbox execution, host KV, quantized KV, graph capture, adapters, speculative/MTP paths, vision, RPC, split GPU, and streaming disabled or explicitly refused according to the operation. Avoid adding the generic `Backend` prefill ABI changes, the HIP signature change, alternate caches, or fork infrastructure. Retain just the relevant deterministic fixtures. A kernel-only precursor could compile and exercise selected kernels without admitting models. Either scope should be agreed before continuing.

On the branch as prepared, **no Pascal CUDA inference path is enabled**. Explicit CUDA continues to reject Pascal. The upstream automatic backend selection keeps its established behavior.

## Test design

Use upstream's inline `cuda::tests` convention for pure policy checks and ignored, explicitly launched GPU comparisons. Upstream integration tests use `tests/common` for device selection and can skip for missing hardware or models. The required Pascal probes must reject missing dependencies when invoked for acceptance. Upstream CI builds the locked release on Linux and Windows. It supplies no SM 6.1 runtime coverage.

| Contract | Deterministic fixture and prior tolerance |
| --- | --- |
| Quantized decode GEMV | Generate nonuniform activations and Q2_0 blocks. Reuse CPU dequantization and match 32-element activation int8 rounding and scales before the dot product. Check supported K widths and tails, finite results and relative L2 ≤ 1e-4. This follows the existing RS03-C budget for accumulation and reduction differences after matching rounding. |
| FP16 KV store | Test finite signed values, offsets and sentinel rows. Compare stored FP16 bits exactly to CPU round-to-nearest and verify untouched regions. |
| Decode and merge | Drive the same production launch pair at HD=256 and 8/2 heads. Independently compute a stable f64 softmax over stored FP16 bits with FP32 queries and apply the gate. Exercise short and partial splits, nonzero positions and a long prefix, with output canaries. Relative L2 ≤ 1e-5 allows FP32 reduction and exponential differences while retaining the RS03-E threshold. |
| Existing dense operations reached by the model | For the inherited Q2_0 dequant check, compare exact representable output. For existing signed Hadamard 512, conv FIFO and DeltaNet recurrence, reuse direct matrix, scalar FIR and f64 state references. Keep relative L2 ≤ 1e-6 and max absolute error ≤ 1e-5 for the arithmetic fixtures and exact FIFO/sentinel data where applicable. |
| FMA GEMM if a later design admits batched execution | Compare against CPU dequantized weights and activations with the matching FP16 operand rounding, using both tile shapes and M/N/K tails. Keep the previous relative L2 ≤ 1e-4 for FP32/FMA summation order. A decode-only profile would omit this runtime path. |
| Policy and model | Host tests must discriminate SM 6.0, 6.1, 6.2, 7.0, 7.5 and 8.x; require the exact opt-in, explicit CUDA and NVRTC 12.x for SM 6.1; pin SM70+ source flags, function lists and intended dispatch with or without opt-in. Cover disallowed layouts and modes before loading or launching. L4 compares all logits over identical fixed prompt and forced continuation tokens using the independent CPU path. The existing full-model fork fixture uses relative L2 ≤ 0.05 and max absolute error ≤ 1.0 for its CPU prompt comparison. Its much tighter replay checks compare GPU runs with each other. Fix and justify CPU thresholds for the new decode-only fixture before RS10-B. Generated text alone is insufficient. |

The numerical budgets above come from the RS03 and RS05/RS06 fixture sources. They define proposed checks for a future extraction. RS09 smoke tests do not establish parity or sanitizer results for this work.

## Acer results

- Upstream checkout and ancestry verified, source diff inspected, and `git diff --check` clean on the zero-change branch.
- `CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata" nice -n 15 cargo check --locked -j 2` passed on the upstream base in 56.00 s. Rust/Cargo 1.100.1, x86_64 Linux. Shared target directory as specified by the project.
- `cargo fmt --all -- --check` unavailable. The active toolchain lacks rustfmt. The installed Rust 1.95.0 also has no rustfmt component. No toolchain change was made. Raw output is in `/tmp/rs10-a-upstream-fmt.log`.
- All 10 existing, exact CPU CUDA policy tests passed on the upstream base. They covered admission, NVRTC compatibility, Turing math selection, cache keys, kernel lists and shared-memory requirements. Each invocation ran one test with zero skips. The first invocation included compilation. Total elapsed time across the runs was 250.85 s. Exact test names and raw results are in `/tmp/rs10-a-upstream-host-tests.log`. Test executable SHA-256 was `f5836d9e1e1d49d9287c8b0134939a892ad29f3be4a364bf9fd1850ad5788675`.
- Candidate tests, NVRTC compilation, and device execution were not run. No SM70+, HIP, or Vulkan hardware result was obtained.

## RS10-B procedure after review

The branch has no runnable Pascal candidate. These steps describe what to run after the code and exact fixture selection are approved. Run from a frozen candidate checkout and keep the validation harness outside the upstream patch. The RS09 runner's L3 KV alias points at a tiled-prefill test, and its L4 fixture targets the broader fork behavior. Use a candidate-specific copy of the runner that maps only the approved test functions, with decode/merge used for its sanitizer selection and the candidate's actual logits fixture used for L4.

1. On Acer, finish the locked host check with `--tests` and run each new CPU test by its full name with `--exact`. Build release test artifacts with `RUSTFLAGS="-C target-cpu=x86-64-v3"` and record the build command, toolchain and SHA-256 sums. Freeze the source SHA. On Lenovo, verify the checksums and executable/library compatibility, or use the approved local compiler to build that same SHA as in RS09-C.
2. On Lenovo, record `nvidia-smi -q`, `rustc -Vv`, `compute-sanitizer --version`, the full NVRTC library and builtins paths and hashes, model hash, power profile, idle VRAM and free memory. Start from the RS09-C environment (GTX 1050 Mobile SM 6.1, driver 580.196.07, NVRTC 12.4.131) and record any differences. The archived Bonsai 2B Q2_0 SHA-256 is `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`.
3. Set `STRATA_EXPERIMENTAL_PASCAL=1`, `STRATA_NO_GRAPH=1`, `CUDA_VISIBLE_DEVICES` to the target GPU, `STRATA_NVRTC` to the absolute NVRTC path and `RS05_B_GGUF` to the verified model. Set `XDG_CACHE_HOME` to a new absolute cache directory for the frozen revision. Use the same directory for all positive cases. Run the module fixture first, with an asserted cold cubin compile and warm cache hit, SM 6.1 binary checks, function resolution, and measured launch-resource attributes.
4. With the adjusted runner and verified library test binary, run the groups below. Check `--list` and `LIB_TEST --list` before execution. The selected kernel names must match actual exact test names in the candidate, and each invocation must report one test run. L2 `kv` covers both store and decode/merge. L2 `dequant`, `hadamard`, `conv`, and `state` cover the inherited kernels reached by Bonsai if that model is admitted. `gemm` applies only if a later reviewed scope admits it.

   ```bash
   "$runner" L2 --group module --lib-bin "$lib_test" --timeout 1800s --out "$results/L2-module"
   for group in gemv kv dequant hadamard conv state; do
     "$runner" L2 --group "$group" --lib-bin "$lib_test" --timeout 600s --out "$results/L2-$group"
   done
   for tool in memcheck initcheck racecheck synccheck; do
     for group in gemv kv hadamard state; do
       "$runner" L3 --group "$group" --sanitizer "$tool" --lib-bin "$lib_test" \
         --timeout 600s --out "$results/L3-$group-$tool"
     done
   done
   for tool in memcheck initcheck; do
     for group in dequant conv; do
       "$runner" L3 --group "$group" --sanitizer "$tool" --lib-bin "$lib_test" \
         --timeout 600s --out "$results/L3-$group-$tool"
     done
   done
   "$runner" L4 --lib-bin "$lib_test" --timeout 900s --out "$results/L4"
   ```

5. Run the following positive and no-opt-in cases with the frozen release binary. Verify actual CUDA dispatch, token-by-token ingestion, logits parity in L4 and bounded peak memory. With opt-in enabled, repeat with `--kv q8`, with `--chunk 32`, and with a pinned MoE fixture, changing one setting or model at a time. Also exercise the internal bare-launch CPU fallback path in a CLI contract test. Upstream sets `cpu_fallback` internally and exposes no corresponding CLI flag. Each negative case must produce the specific refusal before a CPU or Vulkan run. Retain commands, stdout and stderr, elapsed time, exit status, VRAM and host RSS, and sanitizer summaries.

   ```bash
   args=(generate --model "$RS05_B_GGUF" --prompt "Why is the sky blue?" -n 32
         --gpu --backend cuda --device 0 --kv f16 --ctx 256 --chunk 0 --mtp 0 --vram-margin 512)
   STRATA_EXPERIMENTAL_PASCAL=1 "$binary" "${args[@]}"
   env -u STRATA_EXPERIMENTAL_PASCAL "$binary" "${args[@]}"
   ```

6. Review the host policy and full-source NVRTC compile probes for SM70+ against the pinned upstream base with a compatible toolkit. Record any hardware test run on those cards separately. Reopen full-model instrumentation if isolated results leave the production path unresolved. L5 requires a separately planned acceptance run.

The Phase 4 commands are a proposed runner contract. Candidate executable, exact fixture names, and L4 logits thresholds remain prerequisites. RS09's logs and integration revision stay the historical baseline.
