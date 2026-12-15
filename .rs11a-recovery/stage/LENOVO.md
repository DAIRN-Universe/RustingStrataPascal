# RS11-A — Lenovo SM 6.1 Hardware Acceptance Instructions

Target hardware: Lenovo GTX 1050 Mobile (SM 6.1, 2 GiB VRAM, NVRTC 12.x).

## 1. Extract & Verify Bundle

```bash
sha256sum -c rs11a-pascal-native.tar.gz.sha256
mkdir -p ~/rs11a-validate && tar -xzf rs11a-pascal-native.tar.gz -C ~/rs11a-validate
cd ~/rs11a-validate
sha256sum -c SHA256SUMS
chmod +x lenovo-validate.sh rustingstrata lib-tests
```

## 2. Run Hardware Acceptance Suite

```bash
BONSAI_GGUF=/path/to/bonsai-2b-q2_0.gguf \
HUIHUI_GGUF=/path/to/huihui-moe-1b-a0.6b-q4_k_m.gguf \
./lenovo-validate.sh
```

`lenovo-validate.sh` records GPU/CPU thermals and VRAM usage into `thermals.log` before and after every step and preserves/restores the host CPU Turbo Boost state on exit.

## 3. Acceptance Criteria (GO / NO-GO)

1. `L2-nvrtc-sm61` compiles `sm_61` cubins cleanly with NVRTC 12.x for both `f16` (`0,0`) and `q8` (`1,1`) KV modes.
2. `L2-module-cold` and `L2-module-warm` load all kernels within 48 KiB block shared memory (`max_smem == 49152`).
3. `L2-hd256-prefill-boundaries` passes CPU parity (`rel L2 <= 2e-3`, matching FP16 Q/K/V rounding) across partial, exact, and multi-tile sequence lengths (`T = 1, 15, 16, 17, 31, 32, 33, 64` and `pos0=19, T=49`).
4. `L3-sanitizer-hd256` and `L3-sanitizer-mailbox` report zero `compute-sanitizer` memcheck errors.
5. `L4-bonsai-chunk0`, `L4-bonsai-chunk32`, `L4-bonsai-chunk64`, and `L4-bonsai-chunk128` all pass CPU logits parity (`rel L2 <= 0.05`) without `--chunk 0` required for batched prefill.
6. `L4-bonsai-cli-chunk64` generates valid text and reports prefill/decode throughput and peak VRAM within 2 GiB.
7. All RS11 MoE regressions (`L4-huihui-resident`, `L4-huihui-prefill-chunk32`, `L4-huihui-partial-200mb`, `L4-huihui-forced-cpu`, `L4-huihui-cli-q8kv`, `L4-vram-refusal`) pass.
