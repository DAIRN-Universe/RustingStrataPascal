# RS11-A — Native Pascal HD=256 Batched Prefill Support

## 1. Revisions & Artifacts

| Item | Value |
| --- | --- |
| **Worktree** | `/home/svininykh-av/DAIRN/RustingStrata-pascal-native` |
| **Branch** | `contrib/pascal-native` |
| **Upstream base (`upstream/main`)** | `cf011c88759baa8a23aa0a2791898b67e5d4d7ea` |
| **RS11 baseline commit** | `b607afa38d12ef17d0e8c4808517402e89ee072c` |
| **RS11-A incremental commit** | `e030514cb83a89c0027175b5f0adde14fdc35a58` |
| **Incremental patch (`b607afa3..e030514c`)** | `.rs11a-recovery/rs11a-incremental.patch` (`dcf61f2b408b01d2c2286aab6f68312ef67c7e5a4b71034f14718be0019c04fe`) |
| **Cumulative patch (`cf011c88..e030514c`)** | `.rs11a-recovery/rs11a-cumulative.patch` (`2ce9cc588d773b3c5915090072b0607b5655bcc68532a5cd17aeb29620cafead`) |
| **Portable Lenovo bundle (58 MiB)** | `.rs11a-recovery/rs11a-pascal-native.tar.gz` (`b836231af679d862661b6a433d0b954dccd1e84e506011737bf72a559d44b01f`) |
| **Lenovo instructions & runner** | `.rs11a-recovery/stage/LENOVO.md`, `.rs11a-recovery/stage/lenovo-validate.sh` |

Status of HD=256 batched prefill on SM 6.1: **IMPLEMENTED — HARDWARE VALIDATION PENDING**.

---

## 2. Final Tile Geometry & Shared-Memory Justification

Adapted directly inside upstream `attn_prefill_t<HD>` using `FA_BQ_FOR(HD)`, `FA_BK_FOR(HD)`, and `FA_THREADS_FOR(HD)`:

| Parameter | SM 8.0+ / Volta (HD=256) | Turing (HD=256) | **Pascal SM 6.1 (HD=256, default)** | Pascal SM 6.1 (HD=64 / HD=128) |
| --- | ---: | ---: | ---: | ---: |
| `FA_BQL` (Q rows / block) | 64 | 64 | **32** | 64 / 64 |
| `FA_BKL` (K/V rows / tile) | 32 | 16 | **16** | 32 / 32 |
| `FA_WARPS` / `FA_THREADS` | 4 / 128 | 4 / 128 | **2 / 64** | 4 / 128 |
| `N = FA_BKL * HD / 8 / FA_THREADS` | 8 | 4 | **8** (exact) | 2 / 4 |
| Dynamic smem (`qs + ks + vs` + `ps` headroom) | 72,704 B | 53,760 B | **35,328 B** | 23,552 B / 39,936 B |
| Static smem (`su[32]`) | 128 B | 128 B | **128 B** | 128 B |
| Static smem (`V_MODE >= 4` TurboQuant `tro`) | +4,096 B | +4,096 B | **+2,048 B** (`2 * FA_WARPS * 128 * 4`) | +4,096 B |
| **Total smem (f16/q8/q4/q2 KV)** | 72,832 B | 53,888 B | **35,456 B** (13,696 B below 48 KiB) | 23,680 B / 40,064 B |
| **Total smem (TurboQuant KV)** | 76,928 B | 57,984 B | **37,504 B** (11,648 B below 48 KiB) | 27,776 B / 44,160 B |

Why `(FA_BQL = 32, FA_BKL = 16, FA_THREADS = 64)` is optimal and safe:
- Preserves the exact 16-query-row-per-warp invariant (`warp * 16 + g + 8 * r`), online softmax warp shuffles, `mma16816` FP32 FMA fallback, `FA_BKL / 8 = 2` QK loop, `FA_BKL / 16 = 1` PV loop, QSA `next_on` warp reduction (`r0 = (tid >> 5) * 16`), and incomplete Q/K/V tail handling (`q0 + r < T`, `k0 + r <= last`).
- Cooperative loads divide evenly (`FA_BQL * HD / 4 = 2048` by 64 = 32; `FA_BKL * HD / 8 = 512` by 64 = 8, guarded by `static_assert`).
- Leaves SM 7.0+ (Volta, Turing, Ampere+) and HIP 100% unchanged.

---

## 3. Changes Relative to RS11 & Diff Statistics

- **`src/cuda/kernels.cu`** (`+25 / -13` incremental; `+43 / -21` cumulative):
  - Parameterized `FA_BQ_FOR(HD)`, `FA_BK_FOR(HD)`, `FA_THREADS_FOR(HD)` for `(__CUDA_ARCH__ < 700 && !STRATA_HIP && !LLAMA_Q8)` at `HD == 256` (`32 / 16 / 64`).
  - Parameterized `attn_prefill_t` (`FA_BQL`, `FA_WARPS`, `FA_THREADS`, `tro[2][FA_WARPS][128]`, cooperative Q/K/V load strides) and `DEF_FA(HD)` `__launch_bounds__(FA_THREADS_FOR(HD))`.
- **`src/cuda/mod.rs`** (`+37 / -12` incremental; `+115 / -43` cumulative):
  - Added `pascal: bool` to `Gpu` (propagated in `share()`).
  - Added `attn_prefill_smem_bq_bk` and `attn_prefill_geom(hd, pascal, turing, llama)` so host grid/block/smem matches `kernels.cu` exactly.
  - Updated `Gpu::new` `attn_prefill_256` smem accounting and `attn_prefill_m` launch (`t.div_ceil(bq)`, `threads`, `smem`, with explicit rejection when `stat + smem > self.max_smem`, including `--llama-numerics` at HD=256).
- **`src/cuda/pascal_tests.rs`** (`+49 / -9` incremental; `+381 / -0` cumulative):
  - Added host unit tests for Pascal default, Pascal `--llama-numerics`, Turing, and SM 8.0+ `attn_prefill_geom` values and 48 KiB headroom.
  - Added `pascal_hd256_batched_prefill_boundaries` hardware test covering `T = 1, 15, 16, 17, 31, 32, 33, 64` and `(pos0=19, T=49)`.

| Scope | Files | Insertions / Deletions |
| --- | ---: | ---: |
| Incremental RS11-A (`b607afa3..e030514c`) | 3 (`kernels.cu`, `mod.rs`, `pascal_tests.rs`) | `+111 / -34` |
| Cumulative Option C (`cf011c88..e030514c`) | 3 (`kernels.cu`, `mod.rs`, `pascal_tests.rs`) | `+533 / -58` (production: 2 files, `+152 / -58`) |

---

## 4. Acer Verification Results

- `cargo check --locked -j 2 --tests`: **PASS** (0 warnings, 0 errors).
- `cargo test --locked -j 2 --lib -- cuda:: expert_cache:: cpu_worker::`: **PASS** (`61 passed; 0 failed; 8 ignored`).
- Portable `x86-64-v3` release builds (`rustingstrata` + `lib-tests`) and L1 run: **PASS** (`61 passed; 0 failed; 8 ignored`).
- SM 6.1 preprocessing (`g++ -E` across `arch=610 llama=0/1 kv=(0,0),(1,1),(4,4)` and `arch=750,860`): **PASS** (0 forbidden PTX on `610`; exact 64-thread launch bounds for `610 llama=0 HD=256`, 128-thread preserved for `HD=64/128`, `llama=1`, and SM 7.0+).
- Fresh-extraction verification of `rs11a-pascal-native.tar.gz` and integrity of `.rs11-recovery/` & `.rs10-recovery/`: **PASS**.

### NVRTC 12.4.127 Installation & Offline CUBIN Regression Matrix

- **Installed package:** `nvidia-cuda-nvrtc-cu12==12.4.127` under `/opt/cuda/nvrtc-12.4` (`libnvrtc.so.12`, `libnvrtc.so` symlink, `libnvrtc-builtins.so.12.4`; no NVIDIA driver, full CUDA Toolkit, or Vulkan changes).
- **Verified NVRTC API:** `nvrtcVersion = 12.4`, 14 supported architectures `[50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90]`.
- **Rust NVRTC offline tests (`STRATA_NVRTC=/opt/cuda/nvrtc-12.4/lib/libnvrtc.so.12`):**
  - `cuda::tests::nvrtc_*`: **4 passed; 0 failed** (`nvrtc_version_is_detected`, `nvrtc_compiles_trivial_kernel_for_sm70`, `nvrtc_compiles_full_source_for_sm70`, `nvrtc_compiles_full_source_for_sm75`).
  - `cuda::pascal_tests::pascal_nvrtc_compiles_sm61`: **1 passed; 0 failed** (`sm_61` `kv=(0,0)`: 18,284,368 B; `kv=(1,1)`: 18,404,016 B; 345.60 s).
- **Cross-architecture matrix (`.rs11a-recovery/nvrtc-matrix.json`, `-std=c++17`, `K_MODE=0, V_MODE=0`):**

| Arch | Flags (`GEMM_TC`, `MMA_FMA`) | Upstream `cf011c88` | RS11-A `e030514c` | Resource / Size Diff |
| --- | --- | --- | --- | --- |
| `sm_61` | `(0, 1)` | N/A | **PASS** (18,952,384 B, 575 kernels, 165.6 s) | N/A |
| `sm_70` | `(1, 0)` | **PASS** (20,041,760 B, 527 kernels) | **PASS** (20,041,760 B, 527 kernels) | **0 diffs** |
| `sm_75` | `(0, 0)` | **PASS** (15,426,848 B, 527 kernels) | **PASS** (15,426,848 B, 527 kernels) | **0 diffs** |
| `sm_80` | `(0, 0)` | **PASS** (26,718,688 B, 599 kernels) | **PASS** (26,718,688 B, 599 kernels) | **0 diffs** |
| `sm_86` | `(0, 0)` | **PASS** (26,508,640 B, 599 kernels) | **PASS** (26,508,640 B, 599 kernels) | **0 diffs** |
| `sm_89` | `(0, 0)` | **PASS** (26,506,592 B, 599 kernels) | **PASS** (26,506,592 B, 599 kernels) | **0 diffs** |
| `sm_90` | `(0, 0)` | **PASS** (27,711,616 B, 599 kernels) | **PASS** (27,711,616 B, 599 kernels) | **0 diffs** |

- **SM 6.1 ELF kernel resources (`nvrtc-matrix.json`, zero local-memory spill across all key kernels):**
  - `attn_prefill_64`: `.text` 76,864 B, static smem 128 B, local 0 B.
  - `attn_prefill_128`: `.text` 133,824 B, static smem 128 B, local 0 B.
  - `attn_prefill_256`: `.text` 162,688 B, static smem 128 B, local 0 B (total smem with dynamic 35,328 B = 35,456 B <= 49,152 B).
  - `attn_decode_128` / `attn_decode_256`: `.text` 11,200 B / 12,416 B, static smem 144 B, local 0 B.
  - `attn_decode_gqa_128`: `.text` 68,864 B, static smem 2,112 B, local 0 B (total smem with dynamic 36,864 B = 38,976 B <= 49,152 B).
  - `gemv_q4_k` / `moe_gemv_q4_k` / `moe_route` / `moe_combine`: `.text` 11,776 B / 15,488 B / 16,064 B / 6,080 B, static smem 0/0/16/16 B, local 0 B.

---

## 5. Remaining Limitations & Trade-offs

- **`--llama-numerics` with HD=256 on SM 6.1 (`HARDWARE UNSUPPORTED` for batched prefill):** `attn_prefill_llama<256>` requires 53,376 B dynamic shared memory (> 48 KiB) and 128 threads; it is explicitly rejected with `use --chunk 0` rather than silently substituting `attn_prefill_t`.
- **Performance trade-off:** Shrinking the HD=256 tile from 64×32 to 32×16 doubles the number of K/V tile iterations and Q blocks per head compared to Ampere, but eliminates the mandatory `--chunk 0` token-by-token prefill bottleneck on HD=256 models (e.g., Bonsai 2B) where GEMM weight reuse dominates prefill time.
- **Hardware validation pending:** Offline NVRTC 12.4 `sm_61` compilation is now verified on Acer; runtime kernel launch, HD=256 batched prefill numerical parity, `compute-sanitizer`, throughput, peak VRAM, and thermal logs must be collected on Lenovo via `lenovo-validate.sh`.

**Recommendation:** **GO for Lenovo hardware validation** using `.rs11a-recovery/rs11a-pascal-native.tar.gz`. **NO-GO for upstream PR submission** until Lenovo hardware acceptance completes.
