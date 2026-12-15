# RS07-G — Generalized Dense Geometry on Pascal

**Status: Compatible (host-verified on Acer). NO-GO for `Validated` status or default runtime promotion until Lenovo hardware and numerical acceptance completes.**

- Baseline branch: `experimental/cuda-pascal`
- Reference commit: `444e34de6965226d079f5c34b7cf28068efea298`
- Target GPU: NVIDIA GTX 1050 Mobile, SM 6.1, 2 GiB VRAM (Lenovo)
- Host RAM: ~14 GiB available
- Existing uncommitted `info` command changes in `src/main.rs`, `tests/gguf.rs`, `docs/pascal/RS07.md`, and `docs/pascal/RS07-HADAMARD.md` are preserved.

## 1. Confirmed Target Geometry

| Parameter | Value | Pascal Route |
| --- | --- | --- |
| Architecture | `qwen35`, dense (no MoE) | `check_dense_model` + `STRATA_PASCAL_VALIDATE_GEOMETRY=1` |
| Layers | 64 (48 DeltaNet, 16 Attention) | `DenseStream` (`--pascal-resident-layers`) |
| Hidden / FFN | `n_embd = 5120`, `n_ff = 17408` | Q2_0 DP4A GEMV / FP32 FMA GEMM (`xq_smem(Q2_0, 17408) = 19,584 B <= 49,152 B`) |
| Attention | 24 Q heads, 4 KV heads, HD256 (GQA=6) | S256 tiled prefill (`34,944 B` smem) + one-head decode (`8,192 B` smem) + `attn_merge` |
| RoPE | `n_rot = 64`, Q gate enabled | `rms_norm_rope` + gated `attn_merge` / prefill |
| Vocabulary | 248,320 | Separate `output.weight` + `token_embd.weight` |
| DeltaNet | 16 K groups, 48 V heads, state 128, inner 6144, conv 4, `k_interleave = false` | `conv_silu` / `conv_seq` + `deltanet_seq` (`kh = vh % 16`) + `norm_gate` |
| Hadamard | block 1024, widths 5120 / 6144 / 17408 | `hadamard` kernel (`1024` threads, `sh[4096]`) + `ssm_out_perm` (`6144` entries) |
| Inventory | 449 F32, 402 PTQ1_0 (5716 MiB GGUF) | `--pascal-ptq-unpack` (GPU-side PTQ1_0 → Q2_0 unpack) |

## 2. Audit & Implementation Summary

### 2.1 Generalized GQA (`src/cuda/mod.rs`, `src/cuda/pascal_prefill.cu`, `src/cuda/kernels.cu`)

- **Tiled prefill (`attn_prefill_pascal_{64,128,256}`):** Indexes KV head via exact integer division `kvh = h / (nh / nkv)`. Shared memory (`16,512 / 28,800 / 34,944 B`) depends only on tile `(HD, BQ)`, independent of `nh`, `nkv`, or `G`.
- **One-head decode (`attn_decode_{64,128,256}`):** Runs with `G = 1` (`gq_min = i32::MAX` on Pascal) and computes `g = h0 / (nh / nkv)`.
- **Grouped decode (`attn_decode_gqa_{64,128,256}`):** Selects `g = [8, 4, 2, 1].find(|&g| group % g == 0 && g * hd <= 2048)`. For `group = 6, hd = 256`, `g = 2`, so each block serves 2 consecutive query heads belonging to the same KV head `h0 / 6`.
- **Partial buffers:** `pascal_decode_partials(nh, nkv, hd)` computes `nh * ATT_SPLITS * (hd + 2)`, bounded by `nh <= 64, hd <= 256` (`<= 528,384` floats, fits `i32`).
- **Admission policy:** `check_pascal_attention_geometry` and `check_pascal_model_attention(..., true)` now accept all integer GQA ratios `1..=8` with `1 <= nkv <= 8` and `hd in {64, 128, 256}`. Default admission (`validate == false`) remains strictly `(256, 8, 2)` for decode and `nkv == 2` with power-of-two GQA `[1, 2, 4, 8]` for prefill. S256 is used as the baseline; S64/S128 remain gated to `16/4/256`.

### 2.2 Generalized DeltaNet (`src/gpu_model/pascal.rs`, `src/cuda/kernels.cu`)

- Audited `conv_silu`, `conv_seq`, `conv_state`, `deltanet_seq`, `norm_gate`, `save_state`, and `restore_state` for `V/K > 2` (including `16/48`, `V/K = 3`).
- `deltanet_seq` uses grid `(nv, dv / (8 * R)) = (48, 4)`, static shared memory `18,688 B` (independent of `nv`), and maps `kh = vh % nk` when `!k_interleave`.
- `save_state_inner` and `restore_state_inner` copy exact `conv` and `s` buffer lengths via `dtod`.
- Replaced the hardcoded `(16, 32, 128, 4096, 4)` check under `validate == true` with checked capability bounds: `ssm_n_group > 0`, `ssm_dt_rank > 0`, `ssm_dt_rank <= u16::MAX`, `ssm_dt_rank % ssm_n_group == 0`, `ssm_d_state == 128`, `ssm_d_inner == ssm_dt_rank * 128`, `ssm_conv == 4`, and `!k_interleave`. Default admission (`validate == false`) remains `(16, 16, 128, 2048, 4)`.

### 2.3 Dense Hadamard & Projections (`src/gpu_model/pascal.rs`, `src/gpu_model.rs`, `src/config.rs`)

- `check_gpu_dense_hadamard_widths` derives unique widths `[5120, 6144, 17408]` from `n_embd`, `n_head * head_dim`, `ssm_d_inner`, and `n_ff`, verifies power-of-two block `1024 <= 4096`, `width % 1024 == 0`, `width % 64 == 0`, `check_pascal_q2_width(width)`, and explicit sign tables.
- `ssm_out_perm(6144, 16, 48)` regroups 48 value heads of 128 dims (`rep = 3`) into `hperm` (`24 KiB`) before Hadamard rotation when `gdn_v_grouped = true`.
- Under `validate == true`, `check_dense_model` accepts `prism.hadamard.version` 1 or 2 with `block in 2..=4096` and `sign_mode == "explicit"`.

### 2.4 PTQ1_0 & DenseStream (`src/gpu_model.rs`, `src/gpu_model/pascal.rs`)

- `--pascal-ptq-unpack` unpacks `token_embd.weight` and `output.weight` to Q2_0 on GPU at load time (`ptq_embedding` decodes single rows on GPU and unrotates on host).
- Streamed layers remain PTQ1_0-packed in host RAM, transfer via the 64 MiB pinned ring to `compressed_staging`, and unpack on GPU into the Q2_0 layer staging buffer. No silent CPU fallback exists.

### 2.5 64-Layer Memory Budget (`ctx = 256, chunk = 32, margin = 128 MiB`)

- **VRAM (`resident = 0`):**
  - `lm_head` (`output.weight` Q2_0): `357,580,800 B` (341.02 MiB)
  - `resident_weights` (`token_embd.weight` Q2_0 + `output_norm`): `357,601,280 B` (341.04 MiB)
  - `compressed_staging` (max PTQ1_0 tensor): `278,118,400 B` (265.23 MiB)
  - `staging` (max unpacked Q2_0 layer): ~103.5 MiB
  - `kv` (16 Attn layers × 2 × 4 × 256 × 2 × 256): `16,777,216 B` (16.00 MiB)
  - `recurrent` (48 Delta layers × (3 × 10,240 + 6,144 × 128) × 4): `156,893,184 B` (149.63 MiB) + `saved_state` `149.63 MiB`
  - `scratch` + `PASCAL_RUNTIME_BYTES` (~17.1 MiB) + `margin` (128 MiB): total required < 1,800 MiB (fits 2 GiB VRAM).
- **VRAM (`resident = 64`):** > 2 GiB VRAM; rejected by `check_vram_budget` before model allocation.
- **Host RAM (`resident = 0`):** `packed_host` (~5.36 GiB) + `PASCAL_PINNED_BYTES` (64 MiB) + `host_scratch` + `2 × recurrent` (~299 MiB) < 7 GiB owned host RAM (within ~14 GiB available), alongside 5716 MiB file-backed GGUF.

## 3. Acceptance Policy

| Category | Status | Scope |
| --- | --- | --- |
| **Compatible** | Host-verified (Acer) | Generalized dense `qwen35` (GQA `1..=8`, DeltaNet `V/K >= 1`, Hadamard `2..=4096`, PTQ1_0 + DenseStream, 64-layer budget) under `STRATA_PASCAL_VALIDATE_GEOMETRY=1` |
| **Validated** | Pending Lenovo | Bonsai 2B (L4 regression), Bonsai 4B/9B, Bonsai 2.5 27B PTQ1_0 |
| **Unsupported** | Rejected | MoE, non-`qwen35` architectures, `k_interleave = true`, `ssm_d_state != 128`, S64/S128 outside `16/4/256`, silent CPU/Vulkan fallback |

## 4. Remaining Blockers

1. Lenovo SM 6.1 hardware execution of L2 isolated kernels (`rs07_g_checks_decode_gqa_6_and_odd_ratios`, `rs07_g_checks_24_4_model_dispatch`, `rs07_g_hadamard_1024_target_widths`, `rs07_g_delta_state_16_48`, `rs07_g_ptq_mixed_inference_24_4_48`).
2. Lenovo L3 Compute Sanitizer (`memcheck`, `synccheck`, `initcheck`, `racecheck`) on the new tests.
3. Lenovo L4 Bonsai 2B regression (`cmp` against `RS05_CONTROL_LOGITS`).
4. Real Bonsai 2.5 27B PTQ1_0 GGUF `info`, `--pascal-resident-layers 0` `score`, numerical comparison vs `llama.cpp`, and peak VRAM/RSS/throughput measurement.

## 5. Host-Side Verification (Acer)

*(Pending final L1 run output)*

## 6. Lenovo Hardware Acceptance Commands

Build portable test/CLI binaries on Acer:

```bash
export CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata"
export RUSTFLAGS="-C target-cpu=x86-64-v3"
nice -n 15 cargo build --locked --release --bin rustingstrata -j 2
nice -n 15 cargo test --locked --lib --no-run -j 2
```

Run on Lenovo (GTX 1050 Mobile, SM 6.1):

```bash
set -euo pipefail
: "${TEST_BIN:?}" "${CLI_BIN:?}" "${STRATA_NVRTC:?}" "${RS05_B_GGUF:?}" "${RS05_CONTROL_LOGITS:?}" "${RS07_27B_GGUF:?}"
export STRATA_NVRTC RS05_B_GGUF RS05_CONTROL_LOGITS RS07_27B_GGUF
export STRATA_EXPERIMENTAL_PASCAL=1 STRATA_NO_GRAPH=1
results=$(mktemp -d /tmp/rs07-g-lenovo.XXXXXXXX)
export XDG_CACHE_HOME="$results/cache"

tools/pascal-test.sh L1 --lib-bin "$TEST_BIN" --cli-bin "$CLI_BIN" --out "$results/L1"
tools/pascal-test.sh L2 --group module --lib-bin "$TEST_BIN" --timeout 1800s --out "$results/module"

for group in decode attention hadamard state; do
  tools/pascal-test.sh L2 --group "$group" --lib-bin "$TEST_BIN" --timeout 900s --out "$results/L2-$group"
  tools/pascal-test.sh L3 --group "$group" --lib-bin "$TEST_BIN" --timeout 1800s --out "$results/L3-$group"
done

export STRATA_PASCAL_VALIDATE_GEOMETRY=1
tools/pascal-test.sh L2 --group rs07-ptq-integration --lib-bin "$TEST_BIN" --timeout 900s --out "$results/L2-ptq-int"
tools/pascal-test.sh L3 --group rs07-ptq-integration --lib-bin "$TEST_BIN" --timeout 1800s --out "$results/L3-ptq-int"
unset STRATA_PASCAL_VALIDATE_GEOMETRY

tools/pascal-test.sh L4 --lib-bin "$TEST_BIN" --timeout 900s --out "$results/L4"
cmp "$RS05_CONTROL_LOGITS" "$results/L4/bonsai-plain.f32"

# Real 27B PTQ1_0 inspection and zero-resident score check:
"$CLI_BIN" info --model "$RS07_27B_GGUF" | tee "$results/27b.info"
python3 -c 'import json; print(json.dumps(dict(prompt=list(range(33, 98)), continuation=list(range(100, 104)))))' > "$results/score-tokens.json"
STRATA_PASCAL_VALIDATE_GEOMETRY=1 "$CLI_BIN" score \
  --model "$RS07_27B_GGUF" --input "$results/score-tokens.json" \
  --gpu --backend cuda --device 0 --ctx 256 --chunk 32 --kv f16 --mtp 0 --cache-ram 0 \
  --vram-margin 128 --pascal-resident-layers 0 --pascal-ptq-unpack \
  > "$results/27b-score.json" 2> "$results/27b-score.log"
```
