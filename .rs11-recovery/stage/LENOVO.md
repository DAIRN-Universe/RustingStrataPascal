# RS11 — Lenovo SM 6.1 Hardware Acceptance Instructions

Target hardware: Lenovo GTX 1050 Mobile (SM 6.1, 2 GiB VRAM, NVRTC 12.x).

## 1. Extract & Verify Bundle

```bash
sha256sum -c rs11-pascal-native.tar.gz.sha256
mkdir -p ~/rs11-validate && tar -xzf rs11-pascal-native.tar.gz -C ~/rs11-validate
cd ~/rs11-validate
sha256sum -c SHA256SUMS
chmod +x lenovo-validate.sh rustingstrata lib-tests
```

## 2. Run Hardware Acceptance Suite

```bash
BONSAI_GGUF=/path/to/bonsai-2b-q2_0.gguf \
HUIHUI_GGUF=/path/to/huihui-moe-1b-a0.6b-q4_k_m.gguf \
./lenovo-validate.sh
```

Optional >2 GiB MoE hybrid test (partial VRAM residency + CPU expert execution + adaptive caching):

```bash
LARGE_MOE_GGUF=/path/to/large-moe.gguf \
BONSAI_GGUF=/path/to/bonsai-2b-q2_0.gguf \
HUIHUI_GGUF=/path/to/huihui-moe-1b-a0.6b-q4_k_m.gguf \
./lenovo-validate.sh
```

## 3. Acceptance Criteria (GO / NO-GO)

1. `L2-nvrtc-sm61` compiles `sm_61` cubins cleanly with NVRTC 12.x for both FP16 (`0,0`) and Q8 (`1,1`) KV modes.
2. `L2-module-cold` and `L2-module-warm` load all kernels, report `max_smem == 49152` (48 KiB), allocate `host_mailbox`, and succeed `share()`.
3. `L2-dp4a-gemv-gemm` passes CPU parity for `Q2_0`, `Q4_K`, `Q6_K` both for decode `gemv` and batched `gemm_dense` (DP4A).
4. `L2-kv-gqa-prefill` passes CPU parity for `hd=128` and `hd=256` (`gq_min=i32::MAX` and `gq_min=0`), passes `attn_prefill_128`, and explicitly rejects `attn_prefill_256` (> 48 KiB smem).
5. `L2-moe-mailbox` passes CPU parity for GPU `moe_route` -> host-mapped mailbox -> CPU thread -> GPU `moe_combine` (`mailbox_pause` spin-wait without `__nanosleep`).
6. `L3-sanitizer-*` report zero `compute-sanitizer` memcheck errors.
7. `L4-bonsai-dense` passes CPU logits parity (`rel L2 <= 0.05`).
8. `L4-huihui-resident` passes CPU logits parity with `misses == 0, mb_writes == 0, mb_reads == 0`.
9. `L4-huihui-prefill-chunk32` passes CPU logits parity with batched prefill (`chunk=32`).
10. `L4-huihui-partial-200mb` passes CPU logits parity with `0 < resident_count < total_experts` and observed `misses > 0`.
11. `L4-huihui-forced-cpu` (`STRATA_EXPERT_MB=0`) passes CPU logits parity with `resident_count == 0, misses > 0, mb_writes > 0`.
12. `L4-huihui-cli-q8kv` generates valid text with `--kv q8 --chunk 32`.
13. `L4-vram-refusal` fails cleanly on impossible VRAM margin.
