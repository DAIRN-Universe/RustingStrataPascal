# RS08-A — Upstream Synchronization & Minimal CUDA Pascal Patch

**Completion Status:**
- **BASELINE SYNCHRONIZED** (`62451991d34c1a32032168ef4eae0e4a8c4f6a81`)
- **PATCH PREPARED** (`local/cuda-pascal` + reproducible series in `patches/rustingstrata/`)
- **HOST VALIDATED** (Acer x86_64 host/mock/policy/CPU tests + portable `x86-64-v3` release build)
- **HARDWARE VALIDATION PENDING** (Lenovo GTX 1050 Mobile SM 6.1 not executed in RS08-A; **CONDITIONAL GO** for Lenovo hardware acceptance)

---

## 1. Repository State Before and After Synchronization

### Verified Before Synchronization (2026-12-13)
| Reference | SHA | Notes |
| --- | --- | --- |
| `upstream/main` (`RustingStudio/RustingStrata`) | `ca1ec6f62bf5f8623d67531ed8e1d572570932ba` | Official upstream HEAD (Merge PR #364) |
| Original fork `origin/main` (`DAIRN-Universe/RustingStrata`) | `88c7ec0b00d6fbedc8f7900dba0661735db84b38` | Diverged from upstream |
| Common ancestor (`v1.8.1`) | `02322fccfd09a2e841cc6b982864d7524eced4d9` | Merge base of `upstream/main` and `origin/main` |
| Upstream release `v1.8.2` | `441c65b1843118e764216cf3af4af5eb82ee3f31` | 104 commits behind `upstream/main` |
| Divergence counts | `161` upstream commits / `3` fork commits | Fork-only cumulative tree diff: `docs/GENTOO.md` (+155 lines) |

### Preserved Historical Checkpoints (Unmodified, Non-Rewritten)
| Checkpoint | SHA | Notes |
| --- | --- | --- |
| `experimental/cuda-pascal` HEAD | `444e34de6965226d079f5c34b7cf28068efea298` | Plus uncommitted RS07-G working tree changes preserved in primary workspace `/home/svininykh-av/DAIRN/RustingStrata` |
| `experimental/cuda-pascal-dense-streaming` | `dfccdaec244a1949a609173e55b52f9d35f102ad` | Dense streaming prototype branch |
| `pascal-rs04-b2-v1.6.1` (tag) | `977857ade4916a3e0997e4992137ad92f87f2e0f` | RS04-B2 hardware checkpoint |
| `pascal-rs04-c-v1.7.0` (tag) | `5d0df7d19a4e650a932aaea4216d80afb4c06bf1` | RS04-C hardware checkpoint |
| RS05 validated Bonsai 2B candidate | `1f4cf2ae8efc0e929ba13914f6c289de90a43ec0` | RS05-B hardware baseline |
| RS05-U3 final Racecheck GO candidate | `fdda7373f11798ab37d183efc90b53e574f6fa33` | Last full Racecheck-validated Lenovo revision (`RS05-FINAL.md`) |

### After Synchronization (`main`)
- Fork `main` was synchronized via non-destructive `--no-ff` merge of `upstream/main` (`ca1ec6f62bf5f8623d67531ed8e1d572570932ba`) in isolated worktree `/home/svininykh-av/DAIRN/RustingStrata-main`, yielding synchronized fork `main` SHA **`62451991d34c1a32032168ef4eae0e4a8c4f6a81`**.
- `git diff --stat upstream/main..main` confirms **only `docs/GENTOO.md | 155 +++++`** differs from `upstream/main`. Zero Pascal source changes exist in `main`. Neither `origin/main` nor `local/cuda-pascal` was pushed.

---

## 2. Mandatory Upstream Review & Overlap Analysis

All listed upstream PRs were reconfirmed against GitHub:

### Merged Upstream PRs (Included in `62451991`)
- **#359 (Bonsai 2.5 27B / Dense Hadamard / MTP):** Upstream added `Hadamard::from_gguf` dense 3-slot support (`[n_embd, n_ff, wide]`), `ssm_out_perm`, `dense_head` (`output.weight`), and `PTQ1_0` CUDA dequant/GEMV/GEMM kernels directly in `src/config.rs`, `src/gpu_model.rs`, and `src/cuda/kernels.cu`. **Overlap result:** Eliminated custom `HashMap<usize, Buf>` Hadamard tables and custom `kernels.cu` `PTQ1_0` forks from `experimental/cuda-pascal`.
- **#362 (Prompt cache & recurrent state buffer sizing):** Hardened prompt-cache binding/validation (`load_prompt_cache` / `sync_saved_to_prompt_cache`) and recurrent state sizing. Reused directly; `cache_begin()` truncation & prefix-miss verified under Issue #4 §12.1.
- **#363 (MTP catch-up):** MTP execution paths remain cleanly gated off on Pascal (`c.n_nextn == 0` / `--drafts` rejected in `check_model_profile` and CLI gate).
- **#364 (HIP runtime lifetime, shared memory & numerical consistency):** Updated `src/hip/mod.rs` and shared numerical paths; preserved intact (minimal `attn_prefill_m_at` default signature compatibility in `src/hip/mod.rs` and `src/backend.rs`).
- **#370 (CPU worker recovery after failed GPU execution):** Hardened hybrid MoE CPU worker error recovery (`cpu_worker.rs`); unaffected by Pascal Dense paths (MoE remains rejected on Pascal).
- **#372 (Vulkan host-visible KV cache):** Updated `src/vulkan/` only; completely untouched.
- **#374 (Model unloading through web interface):** Server lifecycle updates preserved; model unload drops `GpuModel` cleanly (note `cuda::Gpu::drop` pinned-host finding in §5).

### Open Unmerged Upstream PRs (Excluded per §6/§17, Conflict Assessment)
- **#400 (Dynamic KV growth budgeting and expert restoration):** Touches `src/gpu_model.rs` (`kv_resize`, `kv_reserve`). `STRATA_KV_GROW_MOE` is explicitly rejected on Pascal. Low merge conflict risk with `local/cuda-pascal`.
- **#406 (Dynamic prefill chunk and VRAM margin):** Touches `--chunk dynamic` / `vram_margin` in `src/main.rs` and `src/gpu_model.rs`. `--chunk dynamic` is rejected on Pascal; monitor `load_part_with_stream` / `margin` lines during future rebases.
- **#407 (CUDA kernel optimization and SM 7.5 launch bounds):** Modifies `src/cuda/kernels.cu` around Turing launch bounds and `__CUDA_ARCH__` guards. Keep Pascal `#if __CUDA_ARCH__ < 700` / `< 610` guards localized when syncing future upstream updates.
- **#408 (CPU AVX2 DeltaNet optimizations):** Touches `src/model.rs` / CPU DeltaNet; zero overlap with Pascal CUDA path.
- **#413 (Vulkan TurboQuant KV corrections):** Touches `src/vulkan/` only; zero overlap.

---

## 3. Extraction Decisions: Retained, Replaced by Upstream, and Excluded

### Retained (Minimal Adaptation on `local/cuda-pascal`)
- **SM 6.1 admission & NVRTC policy** (`src/backend.rs`, `src/cuda/mod.rs`, `src/cuda/nvrtc.rs`): Explicit `STRATA_EXPERIMENTAL_PASCAL=1` gate in `Gpu::open_device(..., true)`, `KernelPolicy` (`Fp32Fma`, `int8_mma: false`, `dp4a_prefill: false`, `attention_f16x2: false`, `pascal_prefill: true`), `arch_support_error` checking NVRTC >= 12.0 & <= 12.9 for `sm_61`, cubin cache key incorporating NVRTC tag and Pascal policy, and CUDA Graph capture bypass for Pascal. `KernelPolicy::device_source` keeps SM 70+ generated source byte-for-byte identical to upstream.
- **CUDA kernel guards & tiled SM 6.1 attention** (`src/cuda/kernels.cu`, `src/cuda/pascal_prefill.cu`, `src/cuda/pascal_prefill.rs`, `src/backend.rs`, `src/gpu_model/prefill.rs`): `#if __CUDA_ARCH__ < 700` / `< 610` guards for `fma_f16x2`, `VOLTA_MMA884` (`mma_884`), and `__nanosleep` (`wait_cpu_mailbox` covering all 3 `__nanosleep` sites including `minicpm5_moe_route`), FP32 FMA GEMM, `DP4A` GEMV (`Q2_0`, `PTQ1_0`), `attn_prefill_pascal_{64,128,256}` (+ optional segmented `s64`/`s128` for `16/4/256` under geometry validation), `attn_decode_{64,128,256}` / `attn_decode_gqa_{64,128,256}`, and `PascalPtqUnpacker` (`src/cuda/pascal_ptq_unpack.cu`).
- **Capability-based model admission & VRAM budget** (`src/gpu_model/pascal.rs`, `src/gpu_model.rs`, `src/main.rs`): Admits any non-MoE Dense model satisfying computational contracts (`LayerKind::{Attn, Delta}`, `q_gate`, `!k_interleave`, valid text RoPE on all attention layers, `head_dim in {64, 128, 256}`, integer GQA `1..=8`, DeltaNet `d_state == 128`, `conv == 4`, upstream Hadamard compatibility, exact tensor type/dimension/file-0 inventory, `STRATA_KV_WINDOW` & `STRATA_KV_GROW_MOE` disabled, context `4..=4096`, chunk `4..=min(256, ctx)` divisible by 4, no adapters/drafts/vision/MTP/split-GPU). Generalized RS07-G geometry (`24/4/256`, `16/48` DeltaNet, `hadamard.block <= 4096`) requires `STRATA_PASCAL_VALIDATE_GEOMETRY=1`; `--pascal-ptq-unpack` gates GPU-side `PTQ1_0 -> Q2_0` unpacking.
- **Synchronous Dense Layer Streaming** (`src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/main.rs`): `--pascal-resident-layers N` separates resident layers (`0..N`) from 256-byte-aligned packed host layers (`N..n_layer`), reusing a single GPU staging buffer and optional compressed `PTQ1_0` staging buffer via `htod_to` (64 MiB pinned ring) + optional `PascalPtqUnpacker` in `stage_stream_layer(il)`, while keeping FP16 KV and DeltaNet recurrent states resident in VRAM.
- **Issue #4 Stream Health & Safety Lifecycle** (`src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/cuda/mod.rs`): `htod_to` sync-on-event-failure fix, `saved_valid` on `GpuModel` & `Seq` cleared on `reset()`, `StreamHealth::{Ready, ResetRequired, ReloadRequired}`, `stream_operation` wrapper across all public decode/prefill/state entrypoints, and double `sync_freed()` across `reset()`.

### Replaced by Upstream (`62451991`)
- Custom `HashMap<usize, Buf>` Hadamard infrastructure -> reused upstream PR #359 3-slot Dense `hada: [n_embd, n_ff, wide]` and `ssm_out_perm` in `src/config.rs` & `src/gpu_model.rs`.
- Experimental `PTQ1_0` modifications inside `src/cuda/kernels.cu` -> reused upstream `PTQ1_0` kernels (only `pascal_ptq_unpack.cu` added for GPU staging unpack).
- Experimental `load_prompt_cache` / `mtp` / `term.rs` UTF-8 tweaks -> reused upstream PR #362 / #363 / current CLI code.

### Excluded (Out of Scope for RS08-A)
- Unrelated `term.rs` UTF-8 helper edits and `examples/rs07_ptq/*` standalone example binaries.
- Uncommitted RS07 `info` / `gguf` exploratory edits in the historical workspace.
- MoE, MTP, multi-GPU, CUDA Graphs on Pascal, sliding KV windows, dynamic prefill chunks, image/video multimodal on Pascal, async prefetch streaming optimizations.

---

## 4. Compatibility vs Validation Classification (Model Admission Policy)

- **Validated (Prior Hardware Evidence on Lenovo SM 6.1, pending re-validation on `local/cuda-pascal`):**
  - `Ternary-Bonsai-2-2B-Q2_0` (`8 Q / 2 KV`, `HD=256`, 24 layers, DeltaNet `16/16/128/2048`, Hadamard v2 block `512`, `ctx=256`, `chunk=32`): hardware-accepted at RS05-U3 (`fdda7373`).
- **Compatible (Host-Verified Contracts, Requires Lenovo Hardware Acceptance):**
  - Resident Dense `qwen35` / `attn_only` models matching default contracts (`ctx 512..4096`) and `Ternary-Bonsai-2-2B-PTQ1_0` (`--pascal-ptq-unpack`).
  - Streamed Dense models (`--pascal-resident-layers N < n_layer`), including `Ternary-Bonsai-2-9B-Q2_0` (`16/4/256`, 32 layers, DeltaNet `16/32`, Hadamard block `4096`, `STRATA_PASCAL_VALIDATE_GEOMETRY=1`).
  - Generalized `STRATA_PASCAL_VALIDATE_GEOMETRY=1` geometries (`nkv 1..=8`, `G 1..=8`, `HD in {64, 128, 256}`, `ssm_dt_rank % ssm_n_group == 0`, e.g., `24/4/256`, `16/48` experimental candidate geometry).
- **Unsupported (Explicitly Rejected without Silent Fallback):**
  - Any MoE model, MTP / draft models, LoRA adapters, hyper-connections (`hc_n > 0` / `mhc_streams > 0`), PLE (`n_embd_ple > 0`), `attn_sinks`, SWA / `STRATA_KV_WINDOW != 0`, `STRATA_KV_GROW_MOE`, `k_interleave == true`, Q/V head mismatch, `--chunk dynamic`, image/video prompts during streaming, multi-GPU device split, SM < 6.1, and SM >= 6.2 without `experimental` opt-in (`<7.0` rejected).

---

## 5. Issue #4 Mandatory Safety Review & Classification Matrix

Every finding from Issue #4 and the upstream PR/safety audit was re-evaluated against synchronized upstream (`62451991`) and `local/cuda-pascal`:

| # | Finding & Source Location | Classification | Resolution / Evidence |
| --- | --- | --- | --- |
| 1 | `cuda::Gpu::htod_to()` event-recording race leaving ring slot untracked on `record_event` error (`src/cuda/mod.rs`) | **Applicable to shared code required by Pascal** | Fixed in Commit 0 (`c849db87`): synchronizes `busy.front()` before `pop_front()` and synchronizes stream `st` if `record_event` fails. |
| 2 | Non-streaming `reset()` leaving `saved_pos` / `saved_valid` stale and lacking per-slot `Seq::saved_valid` (`src/gpu_model.rs`) | **Applicable to Pascal & upstream shared code** | Fixed in Commit 5 (`2d1b9ab7`): added `saved_valid: bool` on both `GpuModel` & `Seq` (swapped in `use_slot`, set on `save_state`/`unstash_inner`, cleared on `reset_inner`/`invalidate_stream`, enforced in `restore_state_inner`). Verified on host by `issue4_saved_valid_and_stream_fault_recovery`. |
| 3 | Streaming partial forward / H2D / unpack failure leaving mutated DeltaNet state or overwritten staging buffer (`src/gpu_model.rs`, `src/gpu_model/prefill.rs`) | **Applicable to Pascal patch** | Fixed in Commit 5: `StreamHealth::{Ready, ResetRequired, ReloadRequired}`, `stream_operation` wrapping all decode/prefill/state entrypoints, double `sync_freed()` across `reset()`, `prefill_image_with` / `prefill_slots` streaming guards, and `check_kv` in `pass()` & `prefill_chunk()`. Verified on host by `issue4_saved_valid_and_stream_fault_recovery`; Lenovo hardware fault-injection ready (`rs07_partial_forward_requires_reset`). |
| 4 | Multi-turn context truncation / prefix-cache miss leaving incompatible recurrent state (`src/gpu_model/prefill.rs` `cache_begin`, `src/main.rs`) | **Fixed by upstream + requires hardware validation** | Audited `cache_begin()`/`keep_reply()`/`unstash()`/`reset()`: dropping last reply unstashes `self.sys` cleanly; truncating past `self.sys` or changing system prefix hits `reused == 0`, executes `reset()`, clears incompatible stash/saved state, and replays retained tokens from pos 0. Host test `issue4_context_truncation_cache_begin_and_cpu_logits` PASS; Lenovo full-logit parity test `issue4_context_truncation_and_prefix_miss_hardware` ready. |
| 5 | `beside_active()` staging safety & synchronous stream ordering in `stage_stream_layer()` / `PascalPtqUpload` (`src/gpu_model.rs`) | **Applicable to Pascal patch (safe by construction; requires L3/L4 validation)** | Streaming forces `graph_allowed() == false`, executes sequentially on single primary stream (`beside` side stream never spawned in Dense layers), and `htod_to` completes synchronous wait on stream before unpack/compute reads staging buffer. |
| 6 | `cuda::Gpu::drop()` calling `cuMemHostUnregister` without `sync_freed()` (`src/cuda/mod.rs`) | **Upstream-only (latent unconfirmed risk)** | Verified at `src/cuda/mod.rs`: Pascal Dense path does not populate `pinned`/`PINNED_FILE` (`pin_host`/`pin_host_rw` are MoE-only). Preserved untouched upstream; documented as unresolved risk if `Gpu::drop` runs on MoE hosts with in-flight transfers. |
| 7 | `kv_resize()` calling `ExpertCache::resize()` before `sync()`, `ExpertCache::resize()` clearing `pools` before `sync_freed()`, `pf_set()` arena drop before `sync_freed()` (`src/gpu_model.rs`, `src/expert_cache.rs`) | **Upstream-only / no longer applicable to Pascal** | MoE (`ExpertCache`), `--kv` resizing, and `--chunk dynamic` (`pf_arena`) are explicitly rejected on Pascal. Untouched upstream; documented as upstream-only. |
| 8 | Multi-GPU `cache_begin()` setting `self.sys = None` only on `part 0` (`src/gpu_model/prefill.rs`) | **Upstream-only** | Multi-GPU device splits are rejected on Pascal. Untouched upstream. |
| 9 | Sliding KV window (`STRATA_KV_WINDOW` / `kv_shift`) in hybrid recurrent models | **No longer applicable to Pascal (guarded)** | `check_model_profile` explicitly rejects `STRATA_KV_WINDOW` (when set != `0`) and SWA models (`n_swa == 0`, `!c.swa.any()`), preserving the existing Pascal sliding-window restriction. |

---

## 6. Commit Series Structure (`62451991..local/cuda-pascal`)

| # | SHA | Subject | Scope |
| --- | --- | --- | --- |
| 0 | `c849db87` | `fix(cuda): synchronize stream if htod_to event recording fails` | Shared Issue #4 prerequisite fix in `src/cuda/mod.rs` |
| 1 | `0f49bb54` | `feat(pascal): add SM 6.1 architecture admission and capability policy` | `src/backend.rs`, `src/cuda/mod.rs`, `src/cuda/nvrtc.rs` |
| 2 | `52fc544c` | `feat(pascal): add SM 6.1 CUDA kernel guards, tiled attention and PTQ unpacker` | `src/backend.rs`, `src/hip/mod.rs`, `src/gpu_model/prefill.rs`, `src/cuda/{kernels.cu,mod.rs,pascal_prefill.*,pascal_ptq_unpack.cu}` |
| 3 | `27356903` | `feat(pascal): add runtime, model capability admission and PTQ unpack loading` | `src/gguf.rs`, `src/gpu_model.rs`, `src/gpu_model/pascal.rs`, `src/main.rs` |
| 4 | `d377fe8f` | `feat(pascal): add synchronous dense layer streaming with reusable staging` | `src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/gpu_model/pascal.rs`, `src/main.rs` |
| 5 | `2d1b9ab7` | `fix(pascal,issue4): harden stream lifecycle, saved_valid and fault recovery` | `src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/gpu_model/pascal.rs` |
| 6 | *HEAD* | `test,docs(pascal): add RS08-A regression tests, validation script and report` | Isolated CUDA kernel tests (`src/cuda/{pascal_test_ref,pascal_attention_test,pascal_kernel_test}.rs`, `pascal_prefill/hardware.rs`), Issue #4 truncation/miss tests, `tools/pascal-test.sh`, `docs/pascal/{ROADMAP,RS08-A}.md` |

Reproducible patch bundle exported outside `main` and outside `local/cuda-pascal` in `/home/svininykh-av/DAIRN/patches/rustingstrata/`.

---

## 7. Host Build Environment & Acer Host-Side Validation Results

*Note: Acer has no NVIDIA GPU or `nvcc`/`hipcc`; compilation and CPU/stub tests do **NOT** constitute Pascal hardware execution.*

### Build Environment (Acer)
- Host: `Linux Aspire-A515-58P 6.8.0-151-generic #151-Ubuntu SMP PREEMPT_DYNAMIC x86_64`
- Rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)` (`LLVM 23.1.5`)
- Cargo: `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- `cudarc`: `0.19.10` (`cuda-13010` dynamic loading)
- `glslc`: `shaderc 2023.8-1build1` / `glslang 14.0.0-2`
- `hipcc` / `nvcc` / `nvidia-smi` / `libnvrtc.so`: Not installed on Acer (CUDA runtime & HIP hardware tests unavailable on Acer).
- Portable transfer build flags: `RUSTFLAGS="-C target-cpu=x86-64-v3"` (`--release --locked --bin rustingstrata`).
- Release binary SHA256: `493d5e038a9cf8025af4d9ce03807e0aec462d2b80f1c8c574ee9ed2df17a089  /home/svininykh-av/rust/target/RustingStrata/release/rustingstrata`
- Host model checked: `/opt/models/Ternary-Bonsai-2-2B/Ternary-Bonsai-2-2B-PTQ1_0.gguf` (`429,183,456` B, SHA256 `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`).

### Host-Side Test Summary (Unmodified `main` vs `local/cuda-pascal`)
- `cargo check --locked --tests -j 2`: **PASS** (0 errors; compile-checked all lib, bin, and 43 integration test targets including CUDA/HIP/Vulkan codepaths).
- `cargo test --locked -j 2 --lib`:
  - Baseline `main` (`62451991`): `350 passed; 0 failed; 7 ignored` (1.95s).
  - `local/cuda-pascal`: **`369 passed; 0 failed; 39 ignored`** (1.40s) — includes all 14 host tests in `gpu_model::pascal::tests` (`issue4_saved_valid_and_stream_fault_recovery`, `issue4_context_truncation_cache_begin_and_cpu_logits`, capability/budget/PTQ/streaming/64L tests), all 4 launch contract tests in `cuda::pascal_prefill::launch`, and `cuda::tests::pascal_kernel_policy_and_admission_bounds`. The 39 `ignored` tests require NVIDIA GPU hardware (7 baseline GPU tests + 32 SM 6.1 tests).
- `cargo test --locked -j 2 --bin rustingstrata`:
  - Baseline `main`: `90 passed; 0 failed`.
  - `local/cuda-pascal`: **`94 passed; 0 failed; 0 ignored`** (0.05s; +4 Pascal CLI gate tests in `flag_tests::*`).
- `tools/pascal-test.sh L1`: **30 / 30 selected host checks PASS** (0 failed).
- Integration tests (`--test bench_script`, `cpu_moe`, `deepseek_forward`, `deepseek_synthetic`, `flint`, `gguf`, `hy4_forward`, `inkling2_forward`, `kolibri_forward`, `mcp`, `ops`, `preload`, `quant`, `quant_ggml`, `raon_forward`, `sandbox`, `serve`, `tokenizer`, `video`, `vision`): All **20 binaries PASS** on `local/cuda-pascal`, matching baseline counts (`cpu_moe` has 1 `#[ignore]` `expert_rows_speed`). Note: under concurrent post-link CPU contention `mcp::a_hung_call_times_out_and_the_server_restarts` timed out once (1s init SLA) and passed 10/10 when run without `-n 15` contention.
- `--test backend`: **11 passed; 1 failed (`spirv_is_fresh` — host `glslc` error on upstream `attn_prefill.glsl:158`); 1 ignored (`gemm_speed`)** (0.86s) — identical to unmodified `main` baseline (`11 passed; 1 failed; 1 ignored`).

---

## 8. Lenovo SM 6.1 Hardware Acceptance Plan

**Target Hardware (Verified in `RS05-FINAL.md` & `RS07.md`):**
- NVIDIA GeForce GTX 1050 Mobile, SM 6.1, 2 GiB VRAM, driver `580.196.07`, NVRTC `12.9.86`.
- Frozen baseline artifacts on Lenovo (preserve existing Lenovo installation untouched; deploy into an isolated temp directory):
  - `RS05_B_GGUF`: `Ternary-Bonsai-2-2B-Q2_0.gguf` (`521 MB`, SHA256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`)
  - `RS05_CONTROL_LOGITS`: `4,966,400 B`, SHA256 `2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b`
  - `RS07_9B_GGUF`: `Ternary-Bonsai-2-9B-Q2_0.gguf` (`2,556,640,128 B`, SHA256 `1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d`)
  - Optional PTQ1_0 test model: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (`429,183,456 B`, SHA256 `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`)

### Step-by-Step Lenovo Execution Sequence (Only After Approval)
1. **Verify binaries, models & clean environment in an isolated directory (preserving existing install):**
   ```bash
   set -euo pipefail
   export STRATA_NVRTC=/path/to/libnvrtc.so.12
   export RS05_B_GGUF=/path/to/Ternary-Bonsai-2-2B-Q2_0.gguf
   export RS05_CONTROL_LOGITS=/path/to/cuda-logits.f32
   export RS07_9B_GGUF=/path/to/Ternary-Bonsai-2-9B-Q2_0.gguf
   export STRATA_EXPERIMENTAL_PASCAL=1 STRATA_NO_GRAPH=1
   run_dir=$(mktemp -d /tmp/rs08a-lenovo.XXXXXXXX)
   export XDG_CACHE_HOME="$run_dir/cache"
   sha256sum "$RS05_B_GGUF" "$RS05_CONTROL_LOGITS" "$RS07_9B_GGUF"
   nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
   ```
2. **L1 Host & L2 Module Compilation (fresh `XDG_CACHE_HOME`):**
   ```bash
   tools/pascal-test.sh L1 --out "$run_dir/L1"
   tools/pascal-test.sh L2 --group module --timeout 1800s --out "$run_dir/L2-module"
   ```
3. **L2 Isolated Kernel & Attention Geometry Suites (reusing `$run_dir/cache`):**
   ```bash
   for g in add gemv gemm dequant hadamard conv state kv decode prefill attention; do
     tools/pascal-test.sh L2 --group "$g" --timeout 1800s --out "$run_dir/L2-$g"
   done
   tools/pascal-test.sh L2 --group rs07-ptq-integration --timeout 1800s --out "$run_dir/L2-ptq"
   ```
4. **L3 Targeted Compute Sanitizers (`memcheck`, `initcheck`, `racecheck`, `synccheck`):**
   ```bash
   tools/pascal-test.sh L3 --timeout 1800s --out "$run_dir/L3"
   tools/pascal-test.sh L3 --group rs07-ptq-integration --timeout 1800s --out "$run_dir/L3-ptq"
   ```
5. **L4 Resident + Streaming Bonsai 2B Regression, Context Truncation (§12.1) & Fault Injection (§12.2):**
   ```bash
   tools/pascal-test.sh L4 --out "$run_dir/L4-bonsai"
   cmp "$RS05_CONTROL_LOGITS" "$run_dir/L4-bonsai/bonsai-plain.f32"
   ```
6. **L4 Dense Streaming Bonsai 9B (`N=12` resident, `STRATA_PASCAL_VALIDATE_GEOMETRY=1`):**
   ```bash
   STRATA_PASCAL_VALIDATE_GEOMETRY=1 RS07_RESIDENT_LAYERS=12 \
     RS07_9B_LOGITS="$run_dir/bonsai9b.f32" \
     tools/pascal-test.sh L4 --group bonsai-9b --timeout 1800s --out "$run_dir/L4-9b"
   ```
7. **CLI Resident / Streamed / PTQ Smoke, VRAM, RAM, Throughput & Negative Error-Recovery Probes:**
   ```bash
   # Negative rejection without STRATA_EXPERIMENTAL_PASCAL=1 (must fail explicitly, no CPU/Vulkan fallback)
   env -u STRATA_EXPERIMENTAL_PASCAL ./rustingstrata generate -m "$RS05_B_GGUF" --gpu --backend cuda -p "Hello" -n 8 || true
   # Resident Bonsai 2B prefill/decode + VRAM/RAM timing
   /usr/bin/time -v ./rustingstrata generate -m "$RS05_B_GGUF" --gpu --backend cuda --kv f16 -c 256 --chunk 32 -p "Why is the sky blue?" -n 64
   # Streamed Bonsai 2B (12 resident) & Streamed Bonsai 9B (12 resident)
   /usr/bin/time -v ./rustingstrata generate -m "$RS05_B_GGUF" --gpu --backend cuda --kv f16 -c 256 --chunk 32 --pascal-resident-layers 12 -p "Why is the sky blue?" -n 64
   STRATA_PASCAL_VALIDATE_GEOMETRY=1 /usr/bin/time -v ./rustingstrata generate -m "$RS07_9B_GGUF" --gpu --backend cuda --kv f16 -c 256 --chunk 32 --pascal-resident-layers 12 -p "Why is the sky blue?" -n 32
   ```

---

## 9. Known Limitations, Remaining Blockers & Recommendation

### Known Limitations
- **VRAM Ceiling (2 GiB GTX 1050 Mobile):** Full-weight execution is limited to compact models (e.g., Bonsai 2B); larger Dense models (9B) require synchronous layer streaming (`--pascal-resident-layers N`) with host-to-device transfer overhead per forward pass.
- **Architectural & Runtime Exclusions:** No MoE, MTP/drafts, multi-GPU, LoRA, SWA/windowed KV (`STRATA_KV_WINDOW`), dynamic prefill chunking, CUDA Graph capture, or Q8/TurboQuant KV cache on Pascal.
- **Unresolved Upstream Finding (#6 in §5):** `cuda::Gpu::drop()` unregisters pinned host memory (`pinned`/`PINNED_FILE`) without explicit stream synchronization in `Drop`; not triggered by Pascal Dense paths, retained untouched upstream.
- **Host Build Environment Limitations:** Acer lacks CUDA runtime/NVRTC/HIP GPUs, and host `glslc` fails upstream's `spirv_is_fresh` check (`attn_prefill.glsl:158`).

### Remaining Blockers Before Declaring `HARDWARE VALIDATED`
1. No Lenovo SM 6.1 hardware execution has been run on `local/cuda-pascal` yet (NVRTC 12.9 cubin compilation, isolated kernel suites, Compute Sanitizer L3, Bonsai 2B `cmp` control check, Bonsai 9B streaming, Issue #4 §12.1 GPU full-logit truncation parity, and §12.2 fault-injection recovery all require Lenovo execution).

### Recommendation
- **CONDITIONAL GO** for Lenovo hardware acceptance (`BASELINE SYNCHRONIZED`, `PATCH PREPARED`, `HOST VALIDATED`, `HARDWARE VALIDATION PENDING`). Do not overwrite the working Lenovo installation or merge into `main`; execute the §8 plan in an isolated temp directory on Lenovo and promote to `HARDWARE VALIDATED` only after L1–L4 pass without errors.
