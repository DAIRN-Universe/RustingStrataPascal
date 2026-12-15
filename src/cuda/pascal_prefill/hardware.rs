use anyhow::{Context, ensure};
use cudarc::driver::{CudaFunction, CudaStream, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

use super::TILES;
use super::launch::{Options, Request, prefill};
use crate::cuda::attention_reference::{DECODE_REL_L2_TOLERANCE, decode_f64, fp16_bits};
use crate::cuda::quant_reference::{rel_l2, xs};
use crate::cuda::pascal_attention_test::{DecodeProbe, KV_LENGTHS, distinct_kv, gated_decode_reference};
use crate::cuda::{ATT_SPLITS, ATT_SPLITS_1, Gpu, PASCAL_MAX_CHUNK, load_pascal_module};

#[test]
#[ignore = "requires SM 6.1 and the compiled experimental module in XDG_CACHE_HOME"]
fn rs04_b_checks_pascal_tiled_prefill() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;

    for tile in TILES {
        for group in [1, 2, 4, 8] {
            for (start, queries, gated, extreme) in [
                (0, 1, false, false),
                (0, 2, true, false),
                (1, 2, true, true),
                (0, 15, false, false),
                (31, 16, true, false),
                (32, 17, false, true),
                (33, 31, false, false),
                (0, 32, true, false),
                (31, 33, true, false),
                (0, 63, true, false),
                (0, 64, false, false),
                (0, 65, true, false),
                (1060, 2, true, true),
                (4095, 2, false, false),
            ] {
                let request = Request {
                    start, queries, nh: 2 * group, nkv: 2, hd: tile.hd,
                    scale: 1.0 / (tile.hd as f32).sqrt(),
                };
                check_case(&stream, &functions, request, gated, extreme, false)
                    .with_context(|| format!("HD={} G={group} start={start} T={queries} gate={gated} extreme={extreme}", tile.hd))?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1 and the compiled experimental module in XDG_CACHE_HOME"]
fn rs06_h_checks_prefill_then_decode() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;
    for tile in TILES {
        for group in [1, 2, 4, 8] {
            for prefix in KV_LENGTHS {
                let prefill_end = prefix.saturating_sub(1).max(1);
                let queries = prefill_end.min(PASCAL_MAX_CHUNK);
                let request = Request {
                    start: prefill_end - queries, queries, nh: 2 * group, nkv: 2, hd: tile.hd,
                    scale: 1.0 / (tile.hd as f32).sqrt(),
                };
                check_case(&stream, &functions, request, true, false, prefix > 1)
                    .with_context(|| format!("HD={} G={group} prefix={prefix}", tile.hd))?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1 and a warm Pascal cubin cache"]
fn pascal_prefill_additional_kv_heads() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;
    for nkv in [1, 4, 8] {
        for tile in TILES {
            for group in crate::cuda::PASCAL_GQA_GROUPS {
                let nh = nkv * group;
                // The focused 16/4 regression covers this configuration, including these boundaries.
                if (nh, nkv) == (16, 4) { continue; }
                for (start, queries) in [(0, 65), (31, 33), (4093, 2)] {
                    let request = Request { start, queries, nh, nkv, hd: tile.hd,
                        scale: 1.0 / (tile.hd as f32).sqrt() };
                    check_case(&stream, &functions, request, true, false, true)
                        .with_context(|| format!("HD={} Q/KV={nh}/{nkv} start={start} T={queries}", tile.hd))?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1 and a warm Pascal cubin cache"]
fn pascal_tiled_sanitizer() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;
    for tile in TILES {
        for (nh, nkv, start, queries, gated) in [
            (2, 2, 0, 65, false),
            (4, 2, 31, 33, true),
            (8, 2, 31, 33, true),
            (8, 2, 4063, 32, true),
            (16, 2, 31, 33, true),
            (1, 1, 31, 2, false),
            (16, 4, 4093, 2, true),
            (64, 8, 31, 2, true),
        ] {
            let request = Request {
                start, queries, nh, nkv, hd: tile.hd,
                scale: 1.0 / (tile.hd as f32).sqrt(),
            };
            check_case(&stream, &functions, request, gated, false, true)
                .with_context(|| format!("HD={} {nh}/{nkv} start={start} T={queries}", tile.hd))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1 and a warm Pascal cubin cache"]
fn pascal_attention_16_4() -> anyhow::Result<()> {
    let (ctx, functions, cache_hit) = load_pascal_module(0)?;
    ensure!(cache_hit, "run the Pascal module load test with this cache first");
    let stream = ctx.new_stream()?;
    // Low-level kernel coverage. Model admission still rejects this head pair.
    // Start with the candidate 9B head width. Exercise decode through the test
    // harness, including a KV append at row 4095 and a separate prefill ending there.
    for tile in TILES.iter().rev() {
        for (start, queries, decode_next) in [
            (0, 65, true), (31, 33, true), (255, 2, true), (1023, 2, true),
            (2047, 2, true), (4093, 2, true), (4094, 2, false),
        ] {
            let request = Request {
                start, queries, nh: 16, nkv: 4, hd: tile.hd,
                scale: 1.0 / (tile.hd as f32).sqrt(),
            };
            check_case(&stream, &functions, request, true, false, decode_next)
                .with_context(|| format!("HD={} 16/4 start={start} T={queries}", tile.hd))?;
        }
    }
    Ok(())
}

fn check_case(
    stream: &Arc<CudaStream>, functions: &HashMap<String, CudaFunction>, request: Request,
    gated: bool, extreme: bool, decode_next: bool,
) -> anyhow::Result<()> {
    let Request { start, queries, nh, nkv, hd, scale } = request;
    let q_stride = nh * hd;
    let kv_stride = nkv * hd;
    let output_count = queries * q_stride;
    let kv_count = (start + queries) * kv_stride;
    let mut q = xs(output_count);
    let (mut k, mut v) = if nkv == 2 {
        (xs(kv_count + 3).split_off(3), xs(kv_count + 5).split_off(5))
    } else {
        (distinct_kv(kv_count, 7), distinct_kv(kv_count, 13))
    };
    if start == 0 && queries == 2 {
        v.fill(0.0);
    }
    if extreme {
        for qh in q.chunks_exact_mut(hd) {
            qh[0] = 32.0;
        }
        for (index, (kh, vh)) in k.chunks_exact_mut(hd).zip(v.chunks_exact_mut(hd)).enumerate() {
            kh[0] = if index < nkv { 4096.0 } else { -4096.0 };
            vh[0] = if index < nkv { 64.0 } else { -64.0 };
        }
    }
    let (kb, vb) = (fp16_bits(&k), fp16_bits(&v));
    let gate = gated.then(|| {
        let mut logits = xs(output_count * 2 + 7).split_off(7);
        for head in logits.chunks_exact_mut(2 * hd) {
            head[..hd].fill(f32::NAN); // Only the second half contains gates.
            head[hd..hd + 2].copy_from_slice(&[-20.0, 20.0]);
        }
        logits
    });
    let dq = stream.clone_htod(q.as_slice())?;
    let prefix_len = start * kv_stride;
    let mut initial_k = kb.clone();
    let mut initial_v = vb.clone();
    initial_k[prefix_len..].fill(0x7e00);
    initial_v[prefix_len..].fill(0x7e00);
    if decode_next {
        // Reserve the decode row and an uninitialized future row in the same allocations.
        initial_k.resize(kv_count + 2 * kv_stride, 0x7e00);
        initial_v.resize(kv_count + 2 * kv_stride, 0x7e00);
    }
    let mut dk = stream.clone_htod(initial_k.as_slice())?;
    let mut dv = stream.clone_htod(initial_v.as_slice())?;
    let dg = gate.as_deref().map(|g| stream.clone_htod(g)).transpose()?;
    let step = [start as i32, 0x1234];
    let ds = stream.clone_htod(&step[..])?;
    let chunk_k = stream.clone_htod(&k[prefix_len..])?;
    let chunk_v = stream.clone_htod(&v[prefix_len..])?;
    let (row_width, count, hd_arg) = (kv_stride as i32, (kv_count - prefix_len) as i32, hd as i32);
    let mut store = stream.launch_builder(&functions["kv_store"]);
    store.arg(&chunk_k).arg(&chunk_v).arg(&mut dk).arg(&mut dv)
        .arg(&row_width).arg(&count).arg(&ds).arg(&hd_arg);
    // SAFETY: the chunk sources cover count elements, and the two exact-size caches fit
    // all rows through start + queries. Prefill follows on this stream.
    unsafe { store.launch(Gpu::grid(count as usize)) }?;
    let canary = f32::from_bits(0x7fc0_2468);
    let initial = vec![canary; output_count + 17];
    let mut out = stream.clone_htod(initial.as_slice())?;
    // SAFETY: exact-size, initialized contiguous inputs on this stream and a distinct output.
    unsafe { prefill(stream, functions, request, &dq, &dk, &dv, dg.as_ref(), &mut out, &ds, Options::default()) }?;
    stream.synchronize()?;
    for (device, reference) in [(&dk, &kb), (&dv, &vb)] {
        let cached = stream.clone_dtoh(device)?;
        ensure!(&cached[..kv_count] == reference
            && cached[kv_count..].iter().all(|&v| v == 0x7e00), "KV store bits differ from the CPU reference or a canary");
    }
    let got = stream.clone_dtoh(&out)?;
    ensure!(got[output_count..].iter().all(|v| v.to_bits() == canary.to_bits()), "output canary overwritten");
    ensure!(stream.clone_dtoh(&ds)?.as_slice() == step.as_slice(), "step modified");
    let got = &got[..output_count];
    ensure!(got.iter().all(|v| v.is_finite()), "non-finite prefill output");

    let mut want = Vec::with_capacity(output_count);
    for (t, row) in q.chunks_exact(q_stride).enumerate() {
        let prefix = (start + t + 1) * kv_stride;
        want.extend(decode_f64(row, &kb[..prefix], &vb[..prefix], nkv, hd, scale));
    }
    if let Some(gate) = &gate {
        for (head, row) in want.chunks_exact_mut(hd).enumerate() {
            for (d, value) in row.iter_mut().enumerate() {
                let x = f64::from(gate[head * 2 * hd + hd + d]);
                *value = (f64::from(*value) / (1.0 + (-x).exp())) as f32;
            }
        }
    }
    let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let mut worst_rel = 0.0f64;
    for (index, (gpu, cpu)) in got.chunks_exact(hd).zip(want.chunks_exact(hd)).enumerate() {
        let norm = cpu.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let err = gpu.iter().zip(cpu).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>().sqrt();
        let head_max_abs = gpu.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let peak = cpu.iter().map(|x| x.abs()).fold(0.0, f32::max);
        let location = || format!("query {} head {}", index / nh, index % nh);
        if norm > 1e-8 {
            let rel = err / norm;
            worst_rel = worst_rel.max(rel);
            ensure!(rel <= f64::from(DECODE_REL_L2_TOLERANCE) && head_max_abs <= 2e-5 * peak.max(1.0),
                "{}: relative L2 {rel:.3e}, max abs {head_max_abs:.3e}", location());
        } else {
            ensure!(head_max_abs <= 1e-7, "{}: max abs {head_max_abs:.3e} with near-zero norm {norm:.3e}", location());
        }
    }

    if start == 31 && queries == 33 {
        // Earlier rows are in the same block as future keys. Non-finite future V
        // must not enter their PV sums even when a later row legitimately sees it.
        let mut future_k = kb.clone();
        let mut future_v = vb.clone();
        future_k[(start + 1) * kv_stride..].fill(0x6400);
        future_v[(start + 1) * kv_stride..].fill(0x7e00);
        let changed_k = stream.clone_htod(future_k.as_slice())?;
        let changed_v = stream.clone_htod(future_v.as_slice())?;
        for (label, k, v) in [("K", &changed_k, &dv), ("V", &dk, &changed_v)] {
            // SAFETY: same layout, capacity and step as above. Only future contents change.
            unsafe { prefill(stream, functions, request, &dq, k, v, dg.as_ref(), &mut out, &ds, Options::default()) }?;
            stream.synchronize()?;
            let changed = stream.clone_dtoh(&out)?;
            ensure!(changed[..q_stride] == got[..q_stride], "future {label} changed the first query");
        }
    }
    if start == 0 && queries == 65 {
        // Keep the same KV storage across calls. Each chunk has its own Q/gate
        // rows and absolute position, with deliberately unaligned boundaries.
        let mut start = 0;
        let mut worst = 0.0f32;
        for queries in [17, 16, 32] {
            let end = start + queries;
            let rows = start * q_stride..end * q_stride;
            let chunk_q = stream.clone_htod(&q[rows.clone()])?;
            let chunk_gate = gate.as_ref()
                .map(|g| stream.clone_htod(&g[2 * rows.start..2 * rows.end]))
                .transpose()?;
            let chunk_step = [start as i32, step[1]];
            let chunk_ds = stream.clone_htod(&chunk_step[..])?;
            let unwritten = vec![canary; rows.len()];
            let mut chunk_out = stream.clone_htod(unwritten.as_slice())?;
            // SAFETY: all buffers belong to this stream, and the shared KV
            // allocations contain the initialized linear prefix through end.
            unsafe {
                prefill(
                    stream, functions, Request { start, queries, ..request },
                    &chunk_q, &dk, &dv, chunk_gate.as_ref(), &mut chunk_out, &chunk_ds, Options::default(),
                )
            }?;
            stream.synchronize()?;
            let chunked = stream.clone_dtoh(&chunk_out)?;
            ensure!(chunked.iter().all(|value| value.is_finite()), "non-finite chunked prefill output");
            for (actual, full) in chunked.chunks_exact(hd).zip(got[rows].chunks_exact(hd)) {
                let error = rel_l2(actual, full);
                ensure!(error <= DECODE_REL_L2_TOLERANCE,
                    "full vs chunked prefill ({start}..{end}): relative L2 {error:.3e}");
                worst = worst.max(error);
            }
            start = end;
        }
        eprintln!("RS04-B2: HD={hd} G={} full vs chunked prefill: worst head relative L2 {worst:.3e}", nh / nkv);
    }
    if hd == 256 && start == 1060 && (nh == nkv || nh == 8 * nkv) {
        // Compare the last query to the same RS03-E decode/merge geometry and its own prefix.
        let dq_last = stream.clone_htod(&q[output_count - q_stride..])?;
        let dg_last = gate.as_ref().map(|g| stream.clone_htod(&g[g.len() - 2 * q_stride..])).transpose()?;
        let probe = DecodeProbe { hd, nh, nkv, scale };
        let decoded = probe.run(stream, functions, start + queries, nh != nkv, &dq_last, &dk, &dv, dg_last.as_ref())?;
        ensure!(decoded.iter().all(|value| value.is_finite()), "non-finite decode output");
        let error = rel_l2(&decoded, &got[output_count - q_stride..]);
        ensure!(error <= DECODE_REL_L2_TOLERANCE, "prefill/decode relative L2 error {error:.3e}");
        eprintln!("RS04-B: HD=256 G={} prefix={} decode relative L2 {error:.3e}", nh / nkv, start + queries);
    }
    if decode_next {
        let next = start + queries;
        let q = xs(q_stride + 11).split_off(11);
        let gate = xs(2 * q_stride + 13).split_off(13);
        let k = xs(kv_stride + 17).split_off(17);
        let v = xs(kv_stride + 19).split_off(19);
        let dq = stream.clone_htod(&q)?;
        let dg = stream.clone_htod(&gate)?;
        let dxk = stream.clone_htod(&k)?;
        let dxv = stream.clone_htod(&v)?;
        let ds = stream.clone_htod(&[next as i32, 0x1234])?;
        let mut store = stream.launch_builder(&functions["kv_store"]);
        store.arg(&dxk).arg(&dxv).arg(&mut dk).arg(&mut dv)
            .arg(&row_width).arg(&row_width).arg(&ds).arg(&hd_arg);
        // SAFETY: the cache has a reserved row at next and the sources cover one full KV row.
        unsafe { store.launch(Gpu::grid(kv_stride)) }?;
        let mut kb = kb;
        let mut vb = vb;
        kb.extend(fp16_bits(&k));
        vb.extend(fp16_bits(&v));
        for (device, reference) in [(&dk, &kb), (&dv, &vb)] {
            let cached = stream.clone_dtoh(device)?;
            ensure!(&cached[..reference.len()] == reference
                && cached[reference.len()..].iter().all(|&v| v == 0x7e00), "decode KV store modified prefix, row or canary");
        }
        let probe = DecodeProbe { hd, nh, nkv, scale };
        let expected = gated_decode_reference(&q, &kb, &vb, &probe, &gate);
        for grouped in [false, true] {
            let actual = probe.run(stream, functions, next + 1, grouped, &dq, &dk, &dv, Some(&dg))?;
            for (head, (a, b)) in actual.chunks_exact(hd).zip(expected.chunks_exact(hd)).enumerate() {
                let err = rel_l2(a, b);
                ensure!(err <= DECODE_REL_L2_TOLERANCE,
                    "prefill → decode prefix {} grouped={grouped} head {head}: relative L2 {err:.3e}", next + 1);
            }
        }
    }
    eprintln!("RS04-B: HD={hd} Q/KV={nh}/{nkv} G={} start={start} T={queries} gate={gated} extreme={extreme}: worst head relative L2 {worst_rel:.3e}, max abs {max_abs:.3e}", nh / nkv);
    Ok(())
}

#[test]
#[ignore = "requires the experimental SM 6.1 CUDA backend"]
fn rs05_b_bonsai_attention_dispatch() -> anyhow::Result<()> {
    check_bonsai_attention_dispatch(&Gpu::new_pascal(0)?, 256, 8, 2)?;
    Ok(())
}

#[test]
#[ignore = "requires the experimental SM 6.1 CUDA backend"]
fn rs06_h_checks_bonsai_dispatch_extended_context() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    // Three rows ending at 257 cross the former 256-row cutoff.
    for ctx in [257, 512, 1024, 2048, 4096] {
        check_bonsai_attention_dispatch(&gpu, ctx, 8, 2)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the experimental SM 6.1 CUDA backend"]
fn rs07_checks_16_4_model_dispatch() -> anyhow::Result<()> {
    let mut gpu = Gpu::new_pascal_profile(0, true, 4096)?;
    let segment = gpu.pascal_attn_segment;
    // Keep the original fixture range. Use a 17-query chunk below 256 to
    // exercise both a full query tile and its one-row tail in the same launch.
    for ctx in [33, 256, 257, 512, 1024, 2048, 4096] {
        gpu.pascal_attn_segment = 256;
        let baseline = check_bonsai_attention_dispatch(&gpu, ctx, 16, 4)?;
        gpu.pascal_attn_segment = segment;
        if segment != 256 {
            let candidate = check_bonsai_attention_dispatch(&gpu, ctx, 16, 4)?;
            let stride = 16 * 256;
            for (row, (got, expected)) in candidate.chunks_exact(stride)
                .zip(baseline.chunks_exact(stride)).enumerate() {
                let err = rel_l2(got, expected);
                ensure!(err <= DECODE_REL_L2_TOLERANCE,
                    "segment {segment}, context {ctx}, output row {row} vs HD256: relative L2 {err:e}");
            }
        }
        check_rs07_fused_rope(&gpu, ctx - 1)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the experimental SM 6.1 CUDA backend"]
fn rs07_g_checks_24_4_model_dispatch() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal_profile(0, true, 1024)?;
    for ctx in [33, 256, 512, 1024, 4096] {
        check_bonsai_attention_dispatch(&gpu, ctx, 24, 4)?;
    }
    Ok(())
}

fn check_rs07_fused_rope(g: &dyn crate::backend::Backend, pos: usize) -> anyhow::Result<()> {
    let (nh, nkv, hd, n_rot) = (16, 4, 256, 64);
    let (eps, base) = (1e-6, 10_000_000.0);
    let stride = nkv * hd;
    let mut q = xs(2 * nh * hd);
    for head in q.chunks_exact_mut(2 * hd) { head[hd..].fill(f32::NAN); }
    let k = xs(stride + 7).split_off(7);
    let v = xs(stride + 11).split_off(11);
    let norm: Vec<f32> = (0..hd).map(|i| 0.5 + i as f32 / hd as f32).collect();
    let put = |data: &[f32]| -> anyhow::Result<_> {
        let buf = g.zeros::<f32>(data.len())?;
        g.put(data, &buf, 0)?;
        Ok(buf)
    };
    let (dq, dk, dv, norm_device) = (put(&q)?, put(&k)?, put(&v)?, put(&norm)?);
    let qo = put(&vec![f32::NAN; nh * hd + 1])?;
    let ko = put(&vec![f32::NAN; stride + 1])?;
    let (kc, vc) = (g.zeros::<u16>((pos + 2) * stride)?, g.zeros::<u16>((pos + 2) * stride)?);
    let step = g.zeros::<i32>(2)?;
    g.put(&[pos as i32, 0], &step, 0)?;
    g.rms_norm_rope_qk(dq.addr(), 2 * hd, norm_device.addr(), qo.addr(), nh, nh,
        dk.addr(), norm_device.addr(), ko.addr(), nkv, nkv, hd, eps, n_rot, step.addr(), base,
        dv.addr(), kc.addr(), vc.addr())?;
    let reference = |input: &[f32], row: usize| -> Vec<f32> {
        input.chunks_exact(row).flat_map(|row| {
            let scale = (row[..hd].iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / hd as f64 + f64::from(eps)).sqrt().recip();
            let mut out: Vec<_> = row[..hd].iter().zip(&norm).map(|(&x, &w)| f64::from(x) * scale * f64::from(w)).collect();
            for i in 0..n_rot / 2 {
                let theta = pos as f64 * f64::from(base).powf(-2.0 * i as f64 / n_rot as f64);
                let (sin, cos) = theta.sin_cos();
                let j = i + n_rot / 2;
                (out[i], out[j]) = (out[i] * cos - out[j] * sin, out[i] * sin + out[j] * cos);
            }
            out.into_iter().map(|x| x as f32)
        }).collect()
    };
    let q_out = g.get::<f32>(&qo, 0, nh * hd + 1)?;
    let k_out = g.get::<f32>(&ko, 0, stride + 1)?;
    for (actual, expected) in [(&q_out, reference(&q, 2 * hd)), (&k_out, reference(&k, hd))] {
        let (body, canary) = actual.split_at(expected.len());
        ensure!(canary[0].is_nan() && body.iter().all(|x| x.is_finite())
            && rel_l2(body, &expected) <= DECODE_REL_L2_TOLERANCE, "16/4 fused RoPE at position {pos}");
    }
    for (cache, expected) in [(&kc, &k_out[..stride]), (&vc, &v[..])] {
        let actual = g.get::<u16>(cache, 0, (pos + 2) * stride)?;
        let (prefix, tail) = actual.split_at(pos * stride);
        let (row, suffix) = tail.split_at(stride);
        ensure!(prefix.iter().chain(suffix).all(|&x| x == 0), "16/4 fused KV wrote outside position {pos}");
        ensure!(row == fp16_bits(expected), "16/4 fused KV bits at position {pos}");
    }
    Ok(())
}

fn check_bonsai_attention_dispatch(g: &dyn crate::backend::Backend, ctx: usize, nh: usize, nkv: usize) -> anyhow::Result<Vec<f32>> {
    use crate::backend::PrefillLengths;

    let hd = 256;
    let queries = if nh == 16 && ctx == 33 { 17 } else { 3 };
    let (q_stride, kv_stride) = (nh * hd, nkv * hd);
    let decode_pos = ctx - 1;
    let start = decode_pos - queries;
    let scale = 0.0625;
    let q = xs((queries + 1) * q_stride);
    let gate = xs(2 * q.len() + 5).split_off(5);
    let k_src = xs(ctx * kv_stride + 9).split_off(9);
    let v_src = xs(ctx * kv_stride + 21).split_off(21);
    let k = fp16_bits(&k_src);
    let v = fp16_bits(&v_src);
    let dq = g.zeros::<f32>(q.len())?;
    let dg = g.zeros::<f32>(gate.len())?;
    let dk = g.zeros::<u16>(k.len())?;
    let dv = g.zeros::<u16>(v.len())?;
    let step = g.zeros::<i32>(2)?;
    let prefill_len = queries * q_stride;
    let out = g.zeros::<f32>(prefill_len + 1)?;
    g.put(&q, &dq, 0)?;
    g.put(&gate, &dg, 0)?;
    let prefix_end = decode_pos * kv_stride;
    g.put(&k[..prefix_end], &dk, 0)?;
    g.put(&v[..prefix_end], &dv, 0)?;
    g.put(&[start as i32, 0], &step, 0)?;
    g.put(&vec![f32::NAN; prefill_len + 1], &out, 0)?;

    let lengths = PrefillLengths { q: q.len(), k: k.len(), v: v.len(), gate: Some(gate.len()), out: prefill_len, step: 2 };
    let prefill = |pos, extents| g.attn_prefill_m_at(dq.addr(), dk.addr(), dv.addr(), dg.addr(), out.addr(), step.addr(),
        queries, nh, nkv, hd, scale, 0, 0, 0, 0, pos, Some(extents));
    ensure!(prefill(start + 2, lengths).is_err(), "prefill accepted a context overrun");
    ensure!(prefill(start, PrefillLengths { k: prefix_end - 1, ..lengths }).is_err(),
        "prefill accepted a short KV buffer");
    prefill(start, lengths)?;
    let mut outputs = g.get::<f32>(&out, 0, prefill_len + 1)?;
    ensure!(outputs.pop().is_some_and(f32::is_nan) && g.get::<i32>(&step, 0, 2)? == [start as i32, 0],
        "prefill modified the canary or step");
    let check_kv = |end: usize| -> anyhow::Result<()> {
        for (cache, expected) in [(&dk, &k), (&dv, &v)] {
            let data = g.get::<u16>(cache, 0, expected.len())?;
            ensure!(data[..end] == expected[..end] && data[end..].iter().all(|&x| x == 0),
                "attention modified FP16 KV bits");
        }
        Ok(())
    };
    check_kv(prefix_end)?;

    let reference = |t: usize| {
        let end = (start + t + 1) * kv_stride;
        let mut row = decode_f64(&q[t * q_stride..(t + 1) * q_stride], &k[..end], &v[..end], nkv, hd, scale);
        for (h, head) in row.chunks_exact_mut(hd).enumerate() {
            for (i, value) in head.iter_mut().enumerate() {
                let z = gate[2 * (t * q_stride + h * hd) + hd + i];
                *value *= 1.0 / (1.0 + (-z).exp());
            }
        }
        row
    };
    for (t, actual) in outputs.chunks_exact(q_stride).enumerate() {
        let err = rel_l2(actual, &reference(t));
        ensure!(actual.iter().all(|x| x.is_finite()) && err <= DECODE_REL_L2_TOLERANCE,
            "Pascal prefill row {t}: relative L2 {err:e}");
    }

    g.put(&[decode_pos as i32, 0], &step, 0)?;
    let (new_k, new_v) = (g.zeros::<f32>(kv_stride)?, g.zeros::<f32>(kv_stride)?);
    g.put(&k_src[prefix_end..], &new_k, 0)?;
    g.put(&v_src[prefix_end..], &new_v, 0)?;
    g.kv_store(new_k.addr(), new_v.addr(), dk.addr(), dv.addr(), kv_stride, 1, step.addr(), hd)?;
    g.put(&vec![f32::NAN; prefill_len + 1], &out, 0)?;
    let part_len = nh * ATT_SPLITS * (hd + 2);
    let part = g.zeros::<f32>(part_len)?;
    g.put(&vec![f32::NAN; part_len], &part, 0)?;
    // Request GQA and check the unused second half of the partials stays untouched under the Pascal policy.
    g.attn_decode_q(dq.addr() + (4 * prefill_len) as u64, dk.addr(), dv.addr(),
        dg.addr() + (8 * prefill_len) as u64, out.addr(), part.addr(), step.addr(),
        nh, nkv, hd, scale, 0, 1, 0, 0, 0, 0, 0)?;
    let got = g.get::<f32>(&out, 0, q_stride + 1)?;
    ensure!(got[q_stride].is_nan(), "decode output canary overwritten");
    check_kv(k.len())?;
    let partials = g.get::<f32>(&part, 0, part_len)?;
    let one_head_len = nh * ATT_SPLITS_1 * (hd + 2);
    let per_split = ctx.div_ceil(ATT_SPLITS_1).max(16);
    for head in partials[..one_head_len].chunks_exact(ATT_SPLITS_1 * (hd + 2)) {
        for (split, row) in head.chunks_exact(hd + 2).enumerate() {
            if split * per_split >= ctx {
                ensure!(row[hd] == f32::NEG_INFINITY && row[..hd].iter().all(|&x| x == 0.0)
                    && row[hd + 1] == 0.0, "invalid empty split");
            } else {
                ensure!(row.iter().all(|x| x.is_finite()), "invalid nonempty split");
            }
        }
    }
    ensure!(partials[one_head_len..].iter().all(|v| v.is_nan()),
        "decode did not use the fixed one-head split layout");
    let actual = &got[..q_stride];
    let err = rel_l2(actual, &reference(queries));
    ensure!(actual.iter().all(|x| x.is_finite()) && err <= DECODE_REL_L2_TOLERANCE,
        "Pascal decode: relative L2 {err:e}");
    eprintln!("gated {nh}/{nkv}/{hd} prefill and decode at end of {ctx}-row KV, decode relative L2 {err:e}");
    outputs.extend_from_slice(actual);
    Ok(outputs)
}
