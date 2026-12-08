use anyhow::{Context, ensure};
use cudarc::driver::{CudaFunction, CudaStream, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

use super::TILES;
use super::launch::{Options, Request, prefill};
use crate::cuda::attention_reference::{DECODE_REL_L2_TOLERANCE, decode_f64, fp16_bits};
use crate::cuda::quant_reference::{rel_l2, xs};
use crate::cuda::{ATT_SPLITS, ATT_SPLITS_1, Gpu, cfg, load_pascal_module};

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
                check_case(&stream, &functions, request, gated, extreme)
                    .with_context(|| format!("HD={} G={group} start={start} T={queries} gate={gated} extreme={extreme}", tile.hd))?;
            }
        }
    }
    Ok(())
}

fn check_case(
    stream: &Arc<CudaStream>, functions: &HashMap<String, CudaFunction>, request: Request,
    gated: bool, extreme: bool,
) -> anyhow::Result<()> {
    let Request { start, queries, nh, nkv, hd, scale } = request;
    let q_stride = nh * hd;
    let kv_stride = nkv * hd;
    let output_count = queries * q_stride;
    let kv_count = (start + queries) * kv_stride;
    let mut q = xs(output_count);
    let mut k = xs(kv_count + 3).split_off(3);
    let mut v = xs(kv_count + 5).split_off(5);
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
    ensure!(stream.clone_dtoh(&dk)? == kb && stream.clone_dtoh(&dv)? == vb, "KV store bits differ from the CPU reference");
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
        let last_step = [(start + queries - 1) as i32, 0];
        let last_ds = stream.clone_htod(&last_step[..])?;
        let dg_last = gate.as_ref().map(|g| stream.clone_htod(&g[g.len() - 2 * q_stride..])).transpose()?;
        let decoded = decode_256(stream, functions, request, &dq_last, &dk, &dv, dg_last.as_ref(), &last_ds)?;
        ensure!(decoded.iter().all(|value| value.is_finite()), "non-finite decode output");
        let error = rel_l2(&decoded, &got[output_count - q_stride..]);
        ensure!(error <= DECODE_REL_L2_TOLERANCE, "prefill/decode relative L2 error {error:.3e}");
        eprintln!("RS04-B: HD=256 G={} prefix={} decode relative L2 {error:.3e}", nh / nkv, start + queries);
    }
    eprintln!("RS04-B: HD={hd} G={} start={start} T={queries} gate={gated} extreme={extreme}: worst head relative L2 {worst_rel:.3e}, max abs {max_abs:.3e}", nh / nkv);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_256(
    stream: &Arc<CudaStream>, functions: &HashMap<String, CudaFunction>, request: Request,
    q: &cudarc::driver::CudaSlice<f32>, k: &cudarc::driver::CudaSlice<u16>, v: &cudarc::driver::CudaSlice<u16>,
    gate: Option<&cudarc::driver::CudaSlice<f32>>, step: &cudarc::driver::CudaSlice<i32>,
) -> anyhow::Result<Vec<f32>> {
    let Request { hd, nh, nkv, scale, .. } = request;
    let group = nh / nkv;
    let (name, splits, threshold) = if group == 1 {
        ("attn_decode_256", ATT_SPLITS_1, i32::MAX)
    } else {
        ("attn_decode_gqa_256", ATT_SPLITS, 0)
    };
    let pz = (nh * ATT_SPLITS * (hd + 2)) as i32;
    let mut part = stream.alloc_zeros::<f32>(pz as usize)?;
    let mut out = stream.alloc_zeros::<f32>(nh * hd)?;
    let (heads, kv_heads, hd_arg) = (nh as i32, nkv as i32, hd as i32);
    let (ns, ns1, nt, zero, null) = (ATT_SPLITS as i32, ATT_SPLITS_1 as i32, 1i32, 0i32, 0u64);
    let mut launch = stream.launch_builder(&functions[name]);
    launch.arg(q).arg(k).arg(v).arg(&mut part).arg(step)
        .arg(&heads).arg(&kv_heads).arg(&hd_arg).arg(&scale).arg(&threshold)
        .arg(&pz).arg(&nt).arg(&null).arg(&zero).arg(&null).arg(&zero).arg(&null);
    // SAFETY: check_case supplies one HD=256 query, a full KV prefix and an RS03-E split layout.
    unsafe { launch.launch(cfg(((nh / group) as u32, splits as u32), 256, (8 * hd * 4) as u32)) }?;
    let mut launch = stream.launch_builder(&functions["attn_merge"]);
    launch.arg(&part);
    if let Some(gate) = gate {
        launch.arg(gate);
    } else {
        launch.arg(&null);
    }
    launch.arg(&mut out).arg(&hd_arg).arg(&ns).arg(step).arg(&ns1).arg(&threshold).arg(&null).arg(&null);
    // SAFETY: merge consumes the same split layout as decode for this one query.
    unsafe { launch.launch(cfg((nh as u32, 1), 256, 0)) }?;
    stream.synchronize()?;
    Ok(stream.clone_dtoh(&out)?)
}
