use anyhow::{Context, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, PushKernelArg, sys};
use std::collections::HashMap;
use std::sync::Arc;

use super::attention_reference::{DECODE_REL_L2_TOLERANCE, decode_f64, fp16_bits};
use super::quant_reference::{rel_l2, xs};
use super::{ATT_SPLITS, ATT_SPLITS_1, Gpu, cfg, check_pascal_decode_kernel, decode_shared, grouped_decode_kernel, load_pascal_module};

pub(super) const KV_LENGTHS: [usize; 9] = [1, 31, 32, 33, 128, 256, 512, 1024, 4096];

#[test]
#[ignore = "requires real SM 6.1 hardware and the RS03-A cubin cache"]
fn rs03_e_checks_fp16_kv_and_decode() -> anyhow::Result<()> {
    const HD: usize = 256;
    const NKV: usize = 2;
    const POSITIONS: usize = 1061;
    const STRIDE: usize = NKV * HD;
    const DECODE_DYNAMIC: u32 = (8 * HD * 4) as u32;
    const SCALE: f32 = 0.0625;
    const CANARY: u16 = 0x7e00;
    let (ctx, fns, cache_hit) = load_pascal_module(0)?;
    anyhow::ensure!(cache_hit, "RS03-E requires a cache hit on the RS03-A cubin");
    let stream = ctx.new_stream().context("create KV/decode CUDA stream")?;
    let limit = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
    for (name, dynamic) in [
        ("kv_store", 0), ("attn_decode_256", DECODE_DYNAMIC),
        ("attn_decode_gqa_256", DECODE_DYNAMIC), ("attn_merge", 0),
    ] {
        let fun = fns.get(name).with_context(|| format!("missing {name}"))?;
        let stat = fun.shared_size_bytes()?;
        let max_dynamic = fun.get_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)?;
        anyhow::ensure!(stat + dynamic as i32 <= limit && dynamic as i32 <= max_dynamic,
            "{name}: {stat} B static + {dynamic} B dynamic (max dynamic {max_dynamic}, block limit {limit})");
        eprintln!("RS03-E: {name} shared memory: {stat} B static, {dynamic} B dynamic, {max_dynamic} B max dynamic");
    }
    let store = &fns["kv_store"];
    let hd = HD as i32;
    let row_width = STRIDE as i32;

    for extreme in [false, true] {
        let count = POSITIONS * STRIDE;
        let mut k = xs(count);
        let mut v = xs(count + 5).split_off(5);
        // Round-to-nearest-even ties, negative zero and the minimum FP16 subnormal.
        k[1..5].copy_from_slice(&[1.00048828125, -1.00146484375, -0.0, 2f32.powi(-24)]);
        if extreme {
            for (p, value) in [(0, 4096.0), (1, -4096.0)] {
                for head in 0..NKV {
                    k[p * STRIDE + head * HD] = value;
                    v[p * STRIDE + head * HD] = if p == 0 { 64.0 } else { -64.0 };
                }
            }
            v[count - 2..].copy_from_slice(&[65504.0, -65504.0]);
        }
        let (mut kh, mut vh) = (fp16_bits(&k), fp16_bits(&v));
        kh.resize(count + STRIDE, CANARY);
        vh.resize(count + STRIDE, CANARY);
        let unwritten = vec![CANARY; count + STRIDE];
        let mut dk = stream.clone_htod(unwritten.as_slice())?;
        let mut dv = stream.clone_htod(unwritten.as_slice())?;
        for (start, end) in [(0usize, 17usize), (17, POSITIONS)] {
            let range = start * STRIDE..end * STRIDE;
            let dxk = stream.clone_htod(&k[range.clone()])?;
            let dxv = stream.clone_htod(&v[range.clone()])?;
            let start_pos = [start as i32];
            let dst = stream.clone_htod(&start_pos[..])?;
            let total = range.len() as i32;
            let mut launch = stream.launch_builder(store);
            launch.arg(&dxk).arg(&dxv).arg(&mut dk).arg(&mut dv)
                .arg(&row_width).arg(&total).arg(&dst).arg(&hd);
            // SAFETY: the sources cover total values and the destination range fits both caches.
            unsafe { launch.launch(Gpu::grid(range.len())) }.context("launch kv_store")?;
            stream.synchronize().context("synchronize kv_store")?;
        }
        for (what, device, want) in [("K", &dk, &kh), ("V", &dv, &vh)] {
            let got = stream.clone_dtoh(device)?;
            if let Some(index) = got.iter().zip(want).position(|(a, b)| a != b) {
                anyhow::bail!("kv_store {what} index {index}: got {:#06x}, expected {:#06x}", got[index], want[index]);
            }
        }
        eprintln!("RS03-E: kv_store {POSITIONS} positions bit-exact, trailing canary intact, extreme={extreme}");

        for (nh, grouped) in [(NKV, false), (16, true)] {
            let probe = DecodeProbe { hd: HD, nh, nkv: NKV, scale: SCALE };
            let mut q = xs(nh * HD + 3).split_off(3);
            if extreme {
                for (h, qh) in q.chunks_exact_mut(HD).enumerate() {
                    qh[0] = if h % 2 == 0 { -32.0 } else { 32.0 };
                }
            }
            let dq = stream.clone_htod(q.as_slice())?;
            for n in [1usize, 17, 33, 529, POSITIONS] {
                let got = probe.run(&stream, &fns, n, grouped, &dq, &dk, &dv, None)?;
                let want = decode_f64(&q, &kh[..n * STRIDE], &vh[..n * STRIDE], NKV, HD, SCALE);
                anyhow::ensure!(got.iter().chain(&want).all(|x| x.is_finite()), "RS03-E prefix {n}: non-finite attention output");
                let err = rel_l2(&got, &want);
                anyhow::ensure!(err <= DECODE_REL_L2_TOLERANCE,
                    "RS03-E prefix {n} grouped={grouped} extreme={extreme}: relative L2 error {err:.3e}");
                eprintln!("RS03-E: decode + merge prefix {n}, grouped={grouped}, extreme={extreme}, relative L2 error {err:.3e}");
            }
        }
    }
    Ok(())
}

pub(super) struct DecodeProbe {
    pub(super) hd: usize,
    pub(super) nh: usize,
    pub(super) nkv: usize,
    pub(super) scale: f32,
}

impl DecodeProbe {
    fn kernel(&self, grouped: bool) -> (String, usize) {
        if grouped {
            grouped_decode_kernel(self.hd, self.nh / self.nkv, self.hd == 128)
        } else {
            (format!("attn_decode_{}", self.hd), decode_shared(self.hd))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self, stream: &Arc<CudaStream>, functions: &HashMap<String, CudaFunction>, n: usize, grouped: bool,
        q: &CudaSlice<f32>, k: &CudaSlice<u16>, v: &CudaSlice<u16>, gate: Option<&CudaSlice<f32>>,
    ) -> anyhow::Result<Vec<f32>> {
        let Self { hd, nh, nkv, scale } = *self;
        let pz = super::pascal_decode_partials(nh, nkv, hd)?;
        ensure!((1..=4097).contains(&n) && q.len() == nh * hd && k.len() >= n * nkv * hd
            && v.len() >= n * nkv * hd && gate.is_none_or(|g| g.len() >= 2 * nh * hd), "invalid decode test buffers");
        let (name, shared) = self.kernel(grouped);
        let label = || format!("{name} prefix {n} Q/KV={nh}/{nkv}");
        let (blocks, splits, threshold) = if grouped { (nkv, ATT_SPLITS, 0) } else { (nh, ATT_SPLITS_1, i32::MAX) };
        let (nh_arg, nkv_arg, hd_arg, ns, ns1) = (nh as i32, nkv as i32, hd as i32, ATT_SPLITS as i32, ATT_SPLITS_1 as i32);
        let (null, zero, nt) = (0u64, 0i32, 1i32);
        let step = [(n - 1) as i32, 0x1234];
        let dstep = stream.clone_htod(&step)?;
        let canary = f32::from_bits(0x7fc0_2468);
        let mut part = stream.clone_htod(&vec![canary; pz as usize + 1])?;
        let mut out = stream.clone_htod(&vec![canary; q.len() + 1])?;
        let mut launch = stream.launch_builder(&functions[&name]);
        launch.arg(q).arg(k).arg(v).arg(&mut part).arg(&dstep)
            .arg(&nh_arg).arg(&nkv_arg).arg(&hd_arg).arg(&scale).arg(&threshold)
            .arg(&pz).arg(&nt).arg(&null).arg(&zero).arg(&null).arg(&zero).arg(&null);
        // SAFETY: one token, two aligned FP16 caches and enough partials for the selected geometry.
        unsafe { launch.launch(cfg((blocks as u32, splits as u32), 256, shared as u32)) }.with_context(label)?;

        let mut launch = stream.launch_builder(&functions["attn_merge"]);
        launch.arg(&part);
        if let Some(gate) = gate {
            launch.arg(gate);
        } else {
            launch.arg(&null);
        }
        launch.arg(&mut out).arg(&hd_arg).arg(&ns).arg(&dstep).arg(&ns1).arg(&threshold).arg(&null).arg(&null);
        // SAFETY: merge consumes the same split layout and one gate pair per output component.
        unsafe { launch.launch(cfg((nh as u32, 1), 256, 0)) }.context("launch attn_merge")?;
        let mut got = stream.clone_dtoh(&out)?;
        let partials = stream.clone_dtoh(&part)?;
        let per_split = n.div_ceil(splits).max(16);
        let (used, unused) = partials.split_at(nh * splits * (hd + 2));
        for (i, pp) in used.chunks_exact(hd + 2).enumerate() {
            let split = i % splits;
            if split * per_split < n {
                ensure!(pp.iter().all(|x| x.is_finite()) && pp[hd + 1] > 0.0,
                    "{}: invalid active partial at head {} split {split}", label(), i / splits);
            } else {
                ensure!(pp[hd] == f32::NEG_INFINITY && pp[hd + 1] == 0.0 && pp[..hd].iter().all(|&x| x == 0.0),
                    "{}: invalid empty partial at head {} split {split}", label(), i / splits);
            }
        }
        ensure!(got.pop().is_some_and(|v| v.to_bits() == canary.to_bits())
            && unused.iter().all(|v| v.to_bits() == canary.to_bits())
            && stream.clone_dtoh(&dstep)? == step,
            "{}: modified a canary, unused partials or step", label());
        ensure!(got.iter().all(|v| v.is_finite()), "{}: non-finite decode output", label());
        Ok(got)
    }
}

pub(super) fn gated_decode_reference(q: &[f32], k: &[u16], v: &[u16], probe: &DecodeProbe, gate: &[f32]) -> Vec<f32> {
    let hd = probe.hd;
    let mut out = decode_f64(q, k, v, probe.nkv, hd, probe.scale);
    for (head, values) in out.chunks_exact_mut(hd).enumerate() {
        for (d, val) in values.iter_mut().enumerate() {
            let x = f64::from(gate[head * 2 * hd + hd + d]);
            *val = (f64::from(*val) / (1.0 + (-x).exp())) as f32;
        }
    }
    out
}

/// Keep all KV rows and heads distinguishable at multi-million-element extents.
pub(super) fn distinct_kv(count: usize, mut seed: u32) -> Vec<f32> {
    (0..count).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 16) as f32 / 32_768.0 - 1.0
    }).collect()
}

#[test]
#[ignore = "requires real SM 6.1 hardware and the RS03-A cubin cache"]
fn rs06_h_checks_decode_geometry_matrix() -> anyhow::Result<()> {
    use sys::CUdevice_attribute as DeviceAttr;

    ensure!(!super::llama_numerics() && super::nvrtc::extra_opts().is_empty(),
        "RS06-H decode requires default numerics and no extra NVRTC options");
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;
    let limit = ctx.attribute(DeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)? as usize;
    check_pascal_decode_kernel(&functions, limit, "attn_merge", 0)?;
    for nkv in [2, 4, 1, 8] {
        for hd in [256, 64, 128] {
            let kv_stride = nkv * hd;
            let count = KV_LENGTHS.last().unwrap() * kv_stride;
            let (k, v) = if nkv == 2 {
                (fp16_bits(&xs(count)), fp16_bits(&xs(count + 5)[5..]))
            } else {
                (fp16_bits(&distinct_kv(count, 7)), fp16_bits(&distinct_kv(count, 13)))
            };
            for group in super::PASCAL_GQA_GROUPS {
                let nh = nkv * group;
                let probe = DecodeProbe { hd, nh, nkv, scale: 1.0 / (hd as f32).sqrt() };
                let q = xs(nh * hd + 3).split_off(3);
                let mut gate = xs(2 * q.len() + 7).split_off(7);
                for head in gate.chunks_exact_mut(2 * hd) {
                    head[..hd].fill(f32::NAN);
                }
                let dq = stream.clone_htod(&q)?;
                let dgate = stream.clone_htod(&gate)?;
                for grouped in [false, true] {
                    let (name, shared) = probe.kernel(grouped);
                    check_pascal_decode_kernel(&functions, limit, &name, shared)?;
                }
                for n in KV_LENGTHS {
                    let end = n * kv_stride;
                    let want = gated_decode_reference(&q, &k[..end], &v[..end], &probe, &gate);
                    // A contribution from the first future row must fail the finite/reference checks.
                    let cache = |kv: &[u16]| {
                        let mut rows = kv[..end].to_vec();
                        rows.resize(end + kv_stride, 0x7e00);
                        stream.clone_htod(&rows)
                    };
                    let dk = cache(&k)?;
                    let dv = cache(&v)?;
                    for grouped in [false, true] {
                        let got = probe.run(&stream, &functions, n, grouped, &dq, &dk, &dv, Some(&dgate))?;
                        let mut worst = 0.0_f32;
                        for (h, (actual, expected)) in got.chunks_exact(hd).zip(want.chunks_exact(hd)).enumerate() {
                            let err = rel_l2(actual, expected);
                            ensure!(err <= DECODE_REL_L2_TOLERANCE,
                                "HD={hd} Q/KV={nh}/{nkv} G={group} prefix {n}, grouped={grouped} head {h}: relative L2 {err:e}");
                            worst = worst.max(err);
                        }
                        eprintln!("RS06-H HD={hd} Q/KV={nh}/{nkv} G={group} prefix {n}, grouped={grouped}: max head relative L2 {worst:.3e}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1 and a warm Pascal cubin cache"]
fn rs07_g_checks_decode_gqa_6_and_odd_ratios() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let limit = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)? as usize;
    let stream = ctx.new_stream()?;
    for (hd, nkv, group) in [
        (256, 4, 6),
        (256, 4, 3),
        (256, 4, 5),
        (256, 4, 7),
        (128, 2, 3),
        (64, 2, 5),
    ] {
        let nh = nkv * group;
        let kv_stride = nkv * hd;
        let count = KV_LENGTHS.last().unwrap() * kv_stride;
        let (k, v) = (fp16_bits(&distinct_kv(count, 7)), fp16_bits(&distinct_kv(count, 13)));
        let probe = DecodeProbe { hd, nh, nkv, scale: 1.0 / (hd as f32).sqrt() };
        let q = xs(nh * hd + 3).split_off(3);
        let mut gate = xs(2 * q.len() + 7).split_off(7);
        for head in gate.chunks_exact_mut(2 * hd) {
            head[..hd].fill(f32::NAN);
        }
        let dq = stream.clone_htod(&q)?;
        let dgate = stream.clone_htod(&gate)?;
        for grouped in [false, true] {
            let (name, shared) = probe.kernel(grouped);
            check_pascal_decode_kernel(&functions, limit, &name, shared)?;
        }
        for n in [1, 31, 32, 33, 256, 1024, 4096] {
            let end = n * kv_stride;
            let want = gated_decode_reference(&q, &k[..end], &v[..end], &probe, &gate);
            let cache = |kv: &[u16]| {
                let mut rows = kv[..end].to_vec();
                rows.resize(end + kv_stride, 0x7e00);
                stream.clone_htod(&rows)
            };
            let dk = cache(&k)?;
            let dv = cache(&v)?;
            for grouped in [false, true] {
                let got = probe.run(&stream, &functions, n, grouped, &dq, &dk, &dv, Some(&dgate))?;
                for (h, (actual, expected)) in got.chunks_exact(hd).zip(want.chunks_exact(hd)).enumerate() {
                    let err = rel_l2(actual, expected);
                    ensure!(err <= DECODE_REL_L2_TOLERANCE,
                        "RS07-G HD={hd} Q/KV={nh}/{nkv} G={group} prefix {n}, grouped={grouped} head {h}: relative L2 {err:e}");
                }
            }
        }
    }
    Ok(())
}
