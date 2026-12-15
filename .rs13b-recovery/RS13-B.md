# RS13-B — Upstream-Based Pascal Integration Candidate (`integration/pascal-pr437`)

## 1. Revisions & Artifacts

| Item | Value |
| --- | --- |
| **Worktree** | `/home/svininykh-av/DAIRN/RustingStrata-pascal-pr437` |
| **Branch** | `integration/pascal-pr437` |
| **PR #437 upstream base** | `ea248e2a7dfd41cace487639f9b270fa32245344` |
| **PR #437 HEAD** | `370e601f338cf3b86a7b875167dd64e8fe88d9b0` |
| **Commit 1 (Minimal production patch)** | `932bb7a50f5a0e7e4fb4839fe85771da66fcae6b` |
| **Commit 2 (Validation test fixtures)** | `d1493c8e4dfa299f55670fd7829c8b4a4b1d9ed8` |
| **Production patch (`370e601f..932bb7a5`)** | `.rs13b-recovery/rs13b-production.patch` (`e6ef4b88239626d87d45afb7e9bc6c077b1d4cf08cbd74ff498a83127c9a9ee0`) |
| **Validation test patch (`932bb7a5..d1493c8e`)** | `.rs13b-recovery/rs13b-validation-tests.patch` (`30fde04269b86660d00f780341221e340eaef4c4d1d64cc9515bbbba2b930779`) |
| **Cumulative production (`ea248e2a..932bb7a5`)** | `.rs13b-recovery/rs13b-cumulative-vs-upstream.patch` (`10f3b1e7946ea3bffa31620100173f7236ca5dcec786720ae19a05d707cb6c12`) |

---

## 2. Adopted PR #437 Mechanisms vs. Ported RS11-A Improvements

### Adopted directly from PR #437 (`370e601f`)
- `STRATA_PASCAL` macro (`src/cuda/kernels.cu:11-15`)
- `strata_nanosleep()` `clock64()` mailbox wait (`src/cuda/kernels.cu:17-24, 4375, 7491, 8966`)
- `turing_fma()` CUDA-core + DP4A selection (`src/cuda/mod.rs:522-524`)
- `Gpu.pascal` capability field & `share()` propagation (`src/cuda/mod.rs:181, 880, 1604`)
- Volta-only carveout `maj == 7` (`src/cuda/mod.rs:920`)
- Integrated SM 6.1 NVRTC test `nvrtc_compiles_full_source_for_sm61` & `pascal_takes_the_cuda_core_path` (`src/cuda/mod.rs:2979-3005`)
- Architecture-gated `tests/inkling2_attn_tc.rs:121-125`

### Ported RS11-A Improvements (`932bb7a5` + `d1493c8e`)
- **`32×16 / 64-thread` HD=256 prefill geometry** (`FA_BQ_FOR`, `FA_BK_FOR`, `FA_THREADS_FOR`, `attn_prefill_smem_bq_bk`, `attn_prefill_geom`): `35,328 B` dynamic + `128 B` static = `35,456 B` (`<= 48 KiB`).
- **Row padding (`PQ = HD + 8`) & QSA tile skipping (`su[32]`)** restored in `attn_prefill_t`.
- **TurboQuant HD=256 geometry** (`tro[2][FA_WARPS][128]`, `+2,048 B`, total `37,504 B <= 48 KiB`).
- **SM 6.1 FP32 PV fallback:** `mma884` guarded `>= 700`; `fma_f16x2` and both `MMA_FMA` branches of `attn_prefill_t` guarded `!STRATA_PASCAL`.
- **Static + dynamic smem admission guards & GQA fallback:** `dyn_shmem_optin` skips opt-in when `optin <= 48 KiB`; `Gpu::new` queries `MAX_SHARED_MEMORY_PER_BLOCK` when `pascal`; `attn_prefill_m` rejects `stat + smem > max_smem` (e.g. `--llama-numerics` HD=256); `attn` falls back to `attn_decode_{hd}` if GQA exceeds `max_smem`.
- **Experimental Pascal opt-in & NVRTC <12 diagnostic:** `pascal_requested()`, `min_arch_error_with`, `arch_support_error` (`cc == (6, 1) && nvrtc.0 < 12`).
- **Separate validation fixtures (`d1493c8e`):** `src/cuda/pascal_tests.rs` (unit policy tests + ignored Lenovo hardware tests for module/mailbox, DP4A GEMV/GEMM, KV/GQA/prefill, HD=256 boundaries, MoE mailbox coherence, and full-model parity).

---

## 3. Diff Statistics & Remaining Duplication

- **Commit 1 (Production vs PR #437 `370e601f..932bb7a5`):** `2 files` (`src/cuda/kernels.cu`, `src/cuda/mod.rs`), `+131 / -71`.
- **Commit 2 (Validation tests `932bb7a5..d1493c8e`):** `2 files` (`src/cuda/mod.rs` `+3`, `src/cuda/pascal_tests.rs` `+358`).
- **Remaining duplication:** None in production code (`nvrtc_compiles_full_source_for_sm61` in `mod.rs` is reused rather than duplicated in `pascal_tests.rs`). `pascal_shared_memory_policy` in `pascal_tests.rs` complements `pascal_takes_the_cuda_core_path` in `mod.rs` by covering `attn_prefill_geom` across all 4 `(pascal, turing, llama)` combinations and `dyn_shmem_optin` 48 KiB clamping.

---

## 4. Unresolved Compatibility & Correctness Risks

1. **Not yet compiled or tested:** Per RS13-B scope restrictions, no `cargo check`, `cargo test`, NVRTC compilation, or Lenovo hardware run has been executed on `integration/pascal-pr437` yet.
2. **GTX 1050 Mobile (2 GiB VRAM) hardware validation pending:**
   - Bonsai 2B Q2_0 parity (`--chunk 0/32/64/128`), peak VRAM `< 2 GiB`, and `compute-sanitizer`.
   - Hybrid CPU/GPU MoE (`mb != 0`, `strata_nanosleep`, `ExpertCache`, `CpuWorker` over mobile PCIe).
   - `tests/kv_turbo.rs::turboquant_kv_modes` (`turbo4` HD=256) on real SM 6.1 hardware.

---

## 5. Proposed Acer Compilation & Lenovo Acceptance Procedure (RS13-C)

1. **Acer (build & offline NVRTC):**
   - `CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata" nice -n 15 cargo check --locked -j 2 --tests`
   - `STRATA_NVRTC=/opt/cuda/nvrtc-12.4/lib/libnvrtc.so.12` -> run `cuda::`, `expert_cache::`, `cpu_worker::` (including `nvrtc_compiles_full_source_for_sm61`) + 7-arch NVRTC matrix (`sm_61..sm_90`, verifying 0 resource diffs on `sm_70..sm_90` vs `ea248e2a`).
   - Package portable `x86-64-v3` `rustingstrata` + `lib-tests` + `SHA256SUMS`.
2. **Lenovo (GTX 1050 Mobile, `STRATA_EXPERIMENTAL_PASCAL=1`):**
   - L2: `pascal_loads_module_and_host_mailbox`, `pascal_dp4a_gemv_and_gemm_match_cpu`, `pascal_kv_decode_gqa_and_prefill_match_cpu`, `pascal_hd256_batched_prefill_boundaries`, `pascal_moe_mailbox_coherence_matches_cpu`, `tests/kv_turbo.rs`, `tests/inkling2_attn_tc.rs`.
   - L3: `compute-sanitizer --tool memcheck` on HD=256 boundaries and MoE mailbox coherence.
   - L4: Bonsai 2B Q2_0 (`--chunk 0, 32, 64, 128`, `rel L2 <= 0.05`, peak VRAM `< 2,048 MiB`) and Huihui MoE (resident, partial `STRATA_EXPERT_MB=200`, forced CPU `STRATA_EXPERT_MB=0`, `--kv q8`, `4096 MiB` refusal).

**Recommendation for RS13-C:** **GO** — proceed to Acer compilation, NVRTC 7-arch check, and Lenovo hardware packaging on `integration/pascal-pr437` (`d1493c8e`).
