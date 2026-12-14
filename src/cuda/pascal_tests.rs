use super::{Gpu, arch_support_error, attn_prefill_geom, attn_prefill_smem, device_source, dyn_shmem_optin, kernel_names_with, min_arch_error_with, nvrtc};
use crate::backend::{ATT_SPLITS, Backend};
use crate::cpu_worker::{DONE, IDS, Mailbox, REQ};
use crate::gpu_model::GpuModel;
use crate::model::{Model, State};
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::{Context, ensure};
use half::f16;
use std::sync::atomic::{Ordering, fence};

const PASCAL_SMEM: usize = 48 << 10;

#[test]
fn pascal_arch_and_nvrtc_policy() {
    for cc in [(5, 2), (6, 0), (6, 1), (6, 2)] {
        assert!(min_arch_error_with("Pascal", cc, false).is_some());
    }
    assert!(min_arch_error_with("GTX 1050", (6, 1), true).is_none());
    for cc in [(5, 2), (6, 0), (6, 2)] {
        assert!(min_arch_error_with("Pre-Volta", cc, true).is_some());
    }
    for cc in [(7, 0), (7, 5), (8, 0), (9, 0)] {
        assert!(min_arch_error_with("Modern", cc, false).is_none());
        assert!(min_arch_error_with("Modern", cc, true).is_none());
    }

    assert!(arch_support_error((6, 1), (11, 8)).is_some());
    assert!(arch_support_error((6, 1), (12, 4)).is_none());
    assert!(arch_support_error((6, 1), (13, 0)).is_some());

    let f16_src = device_source(0, 0, false, true);
    assert!(f16_src.starts_with("#define MMA_FMA 1\n"));
    assert!(f16_src.contains("#define GEMM_TC 0\n"));
    assert!(f16_src.contains("#define K_MODE 0\n"));
    let q8_src = device_source(1, 1, false, true);
    assert!(q8_src.contains("#define K_MODE 1\n") && q8_src.contains("#define V_MODE 1\n"));

    let names = kernel_names_with(false, true);
    assert!(names.iter().any(|n| n == "gemmi_q4_k"));
    assert!(names.iter().any(|n| n == "gemmis_q4_k"));
}

#[test]
fn pascal_shared_memory_policy() {
    assert_eq!(dyn_shmem_optin(72704, 0, PASCAL_SMEM), None);
    assert_eq!(dyn_shmem_optin(usize::MAX, 2112, PASCAL_SMEM), None);
    // Pascal default numerics: HD=64, HD=128, and adapted HD=256 (32x16, 64 threads) all fit within 48 KiB.
    assert_eq!(attn_prefill_geom(64, true, false, false), (64, 32, 128, 23552));
    assert_eq!(attn_prefill_geom(128, true, false, false), (64, 32, 128, 39936));
    assert_eq!(attn_prefill_geom(256, true, false, false), (32, 16, 64, 35328));
    assert!(attn_prefill_geom(256, true, false, false).3 + 128 + 2048 <= PASCAL_SMEM);
    // Pascal --llama-numerics keeps 128-thread geometry and exceeds 48 KiB at HD=256 (explicitly rejected).
    assert_eq!(attn_prefill_geom(256, true, false, true), (64, 32, 128, 72704));
    assert!(attn_prefill_geom(256, true, false, true).3 > PASCAL_SMEM);
    // SM 7.0+ geometries remain unchanged.
    assert_eq!(attn_prefill_geom(256, false, true, false), (64, 16, 128, 53760));
    assert_eq!(attn_prefill_geom(256, false, false, false), (64, 32, 128, 72704));
    assert!(attn_prefill_smem(64) <= PASCAL_SMEM);
    assert!(attn_prefill_smem(128) <= PASCAL_SMEM);
}

#[test]
#[ignore = "requires NVRTC 12.x installed on host (no GPU needed)"]
fn pascal_nvrtc_compiles_sm61() -> anyhow::Result<()> {
    let ver = nvrtc::version().context("NVRTC library not found")?;
    ensure!(ver.0 == 12, "NVRTC 12.x required for sm_61, found {}.{}", ver.0, ver.1);
    for (k_mode, v_mode) in [(0, 0), (1, 1)] {
        let src = device_source(k_mode, v_mode, false, true);
        let cubin = nvrtc::cubin(&src, "sm_61")?;
        ensure!(!cubin.is_empty(), "empty sm_61 cubin for kv=({k_mode},{v_mode})");
        eprintln!("NVRTC {}.{} compiled sm_61 cubin for kv=({k_mode},{v_mode}): {} bytes", ver.0, ver.1, cubin.len());
    }
    Ok(())
}

fn values(n: usize, offset: usize) -> Vec<f32> {
    (offset..offset + n).map(|i| ((i * 67 % 257) as f32 - 128.0) / 128.0).collect()
}

fn compare(actual: &[f32], expected: &[f32], tolerance: f64) -> anyhow::Result<()> {
    ensure!(actual.len() == expected.len() && !actual.is_empty());
    ensure!(actual.iter().chain(expected).all(|v| v.is_finite()));
    let error: f64 = actual.iter().zip(expected).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum();
    let norm: f64 = expected.iter().map(|&v| f64::from(v).powi(2)).sum();
    let relative = (error / norm.max(1e-30)).sqrt();
    eprintln!("relative L2 {relative:.6e}");
    ensure!(relative <= tolerance, "relative L2 {relative:.6e} exceeds {tolerance:.6e}");
    Ok(())
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_loads_module_and_host_mailbox() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    assert_eq!(gpu.max_smem as usize, PASCAL_SMEM);
    assert!(!gpu.int8_mma);
    let (mb_buf, mb_host) = gpu.host_mailbox(64)?;
    assert!(mb_buf.addr() != 0 && !mb_host.is_null());
    let shared = gpu.share()?;
    assert_eq!(shared.name(), "cuda");
    Ok(())
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_dp4a_gemv_and_gemm_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let backend: &dyn Backend = &gpu;
    let (rows, cols) = (64, 512);
    let input = values(cols, 7);
    let rounded: Vec<f32> = input.chunks_exact(32).flat_map(|group| {
        let max = group.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
        group.iter().map(move |x| (x * (127.0 / max)).round_ties_even() * (max / 127.0))
    }).collect();
    let x = backend.zeros::<f32>(cols)?;
    backend.put(&input, &x, 0)?;

    for ty in [GgmlType::Q2_0, GgmlType::Q4K, GgmlType::Q6K] {
        let data: Vec<u8> = (0..rows * cols / ty.block_elems()).flat_map(|index| {
            let mut block: Vec<u8> = (0..ty.block_bytes()).map(|i| ((index * 19 + i * 31 + index / 7) % 256) as u8).collect();
            let scale = f16::from_f32(0.004 + (index % 11) as f32 * 0.0005).to_le_bytes();
            match ty {
                GgmlType::Q2_0 => block[0..2].copy_from_slice(&scale),
                GgmlType::Q4K => {
                    block[0..2].copy_from_slice(&scale);
                    block[2..4].copy_from_slice(&f16::from_f32(0.002).to_le_bytes());
                }
                GgmlType::Q6K => {
                    let tail = block.len() - 2;
                    block[tail..].copy_from_slice(&scale);
                }
                _ => unreachable!(),
            }
            block
        }).collect();
        let tensor = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
        let mut expected = vec![0.0; rows];
        tensor.matvec(&rounded, &mut expected);
        let weights = gpu.upload(&tensor)?;
        let y = backend.zeros::<f32>(rows)?;
        gpu.gemv(&weights, x.addr(), y.addr())?;
        compare(&backend.get::<f32>(&y, 0, rows)?, &expected, 1e-4)?;

        // Also validate batched prefill GEMM (nt = 4) on SM 6.1.
        let nt = 4;
        let x4: Vec<f32> = (0..nt).flat_map(|_| input.iter().copied()).collect();
        let dx4 = backend.zeros::<f32>(nt * cols)?;
        backend.put(&x4, &dx4, 0)?;
        let dy4 = backend.zeros::<f32>(nt * rows)?;
        backend.gemm_dense(&weights, nt, dx4.addr(), cols, dy4.addr(), rows, 0)?;
        let got4 = backend.get::<f32>(&dy4, 0, nt * rows)?;
        for t in 0..nt {
            compare(&got4[t * rows..(t + 1) * rows], &expected, 2e-3)?;
        }
    }
    Ok(())
}

fn causal_attention(q: &[f32], k: &[u16], v: &[u16], nh: usize, nkv: usize, hd: usize, rows: usize) -> Vec<f32> {
    let stride = nkv * hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let half = |bits| f64::from(f16::from_bits(bits).to_f32());
    let mut result = Vec::with_capacity(q.len());
    for (h, qh) in q.chunks_exact(hd).enumerate() {
        let kv_head = h / (nh / nkv) * hd;
        let logits: Vec<f64> = (0..rows).map(|r| {
            let start = r * stride + kv_head;
            qh.iter().zip(&k[start..start + hd]).map(|(&a, &b)| f64::from(a) * half(b)).sum::<f64>() * scale
        }).collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let prob: Vec<f64> = logits.iter().map(|&v| (v - max).exp()).collect();
        let denom: f64 = prob.iter().sum();
        result.extend((0..hd).map(|d| {
            let value: f64 = prob.iter().enumerate().map(|(r, &p)| p * half(v[r * stride + kv_head + d])).sum();
            (value / denom) as f32
        }));
    }
    result
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_kv_decode_gqa_and_prefill_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let backend: &dyn Backend = &gpu;
    for (nh, nkv, hd) in [(16, 8, 128), (8, 2, 256)] {
        let stride = nkv * hd;
        let rows = 64;
        let k = values(rows * stride, 12);
        let v = values(rows * stride, 25);
        let kh: Vec<u16> = k.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let vh: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let kc = backend.zeros::<u16>(rows * stride)?;
        let vc = backend.zeros::<u16>(rows * stride)?;
        let src_k = backend.zeros::<f32>(stride)?;
        let src_v = backend.zeros::<f32>(stride)?;
        let step = backend.zeros::<i32>(2)?;
        backend.put(&kh, &kc, 0)?;
        backend.put(&vh, &vc, 0)?;
        let q = values(nh * hd, 19);
        let dq = backend.zeros::<f32>(q.len())?;
        let out = backend.zeros::<f32>(q.len())?;
        let part = backend.zeros::<f32>(nh * ATT_SPLITS * (hd + 2))?;
        backend.put(&q, &dq, 0)?;
        let last = rows - 1;
        backend.put(&k[last * stride..(last + 1) * stride], &src_k, 0)?;
        backend.put(&v[last * stride..(last + 1) * stride], &src_v, 0)?;
        backend.put(&[last as i32, 0], &step, 0)?;
        gpu.kv_store(src_k.addr(), src_v.addr(), kc.addr(), vc.addr(), stride, 1, step.addr(), hd)?;

        let expected = causal_attention(&q, &kh, &vh, nh, nkv, hd, rows);
        let scale = 1.0 / (hd as f32).sqrt();
        for gq_min in [i32::MAX, 0] {
            gpu.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), 0, out.addr(), part.addr(),
                step.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0)?;
            compare(&backend.get::<f32>(&out, 0, q.len())?, &expected, 1e-4)?;
        }

        // Batched prefill attention: both hd=128 and adapted hd=256 (32x16, 64 threads) fit 48 KiB on SM 6.1.
        backend.attn_prefill_m(dq.addr(), kc.addr(), vc.addr(), 0, out.addr(), step.addr(), 1, nh, nkv, hd, scale, 0, 0, 0, 0)?;
        compare(&backend.get::<f32>(&out, 0, q.len())?, &expected, 2e-3)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_hd256_batched_prefill_boundaries() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let backend: &dyn Backend = &gpu;
    let (nh, nkv, hd) = (8, 2, 256);
    let stride = nkv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let max_pos = 128;
    let k = values(max_pos * stride, 11);
    let v = values(max_pos * stride, 29);
    let kh: Vec<u16> = k.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let vh: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let kc = backend.zeros::<u16>(max_pos * stride)?;
    let vc = backend.zeros::<u16>(max_pos * stride)?;
    backend.put(&kh, &kc, 0)?;
    backend.put(&vh, &vc, 0)?;
    let step = backend.zeros::<i32>(2)?;

    for (pos0, nt) in [(0, 1), (0, 15), (0, 16), (0, 17), (0, 31), (0, 32), (0, 33), (0, 64), (19, 49)] {
        let q = values(nt * nh * hd, 7 + pos0);
        let dq = backend.zeros::<f32>(q.len())?;
        let out = backend.zeros::<f32>(q.len())?;
        backend.put(&q, &dq, 0)?;
        backend.put(&[pos0 as i32, 0], &step, 0)?;
        backend.attn_prefill_m(dq.addr(), kc.addr(), vc.addr(), 0, out.addr(), step.addr(), nt, nh, nkv, hd, scale, 0, 0, 0, 0)?;
        let got = backend.get::<f32>(&out, 0, q.len())?;
        for t in 0..nt {
            let expected = causal_attention(&q[t * nh * hd..(t + 1) * nh * hd], &kh, &vh, nh, nkv, hd, pos0 + t + 1);
            compare(&got[t * nh * hd..(t + 1) * nh * hd], &expected, 2e-3)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_moe_mailbox_coherence_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let backend: &dyn Backend = &gpu;
    let (n, n_exp, k) = (128, 4, 2);
    let layout = Mailbox::new(k, n);
    let (mb_buf, mb_host) = backend.host_mailbox(layout.stride)?;
    let seq = 7u32;

    let logits = backend.zeros::<f32>(n_exp)?;
    let table = backend.zeros::<i32>(n_exp)?;
    let ids = backend.zeros::<i32>(k)?;
    let wts = backend.zeros::<f32>(k)?;
    let slots = backend.zeros::<i32>(k)?;
    let wh = backend.zeros::<f32>(k)?;
    let h = backend.zeros::<f32>(n)?;
    let ye = backend.zeros::<f32>(k * n)?;
    let x = backend.zeros::<f32>(n)?;
    let step = backend.zeros::<i32>(2)?;

    let h_vals = values(n, 5);
    let x_init = vec![0.5_f32; n];
    let ye_vals = values(k * n, 13);
    // Expert 1 is resident (slot 0); expert 2 misses (-1 -> CPU worker).
    backend.put(&[0.1_f32, 3.0, 2.0, -1.0], &logits, 0)?;
    backend.put(&[-1_i32, 0, -1, -1], &table, 0)?;
    backend.put(&h_vals, &h, 0)?;
    backend.put(&ye_vals, &ye, 0)?;
    backend.put(&x_init, &x, 0)?;
    backend.put(&[0_i32, seq as i32], &step, 0)?;

    let host_addr = mb_host as usize;
    let h_off = layout.h;
    let y_off = layout.y;
    let worker = std::thread::spawn(move || -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        let at = |o: usize| (host_addr + 4 * o) as *mut u32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while unsafe { at(REQ).read_volatile() } != seq {
            if std::time::Instant::now() > deadline {
                anyhow::bail!("timed out waiting for GPU mailbox REQ");
            }
            std::hint::spin_loop();
        }
        fence(Ordering::SeqCst);
        let routed_ids: Vec<u32> = (0..k).map(|j| unsafe { at(IDS + j).read_volatile() }).collect();
        let routed_wts: Vec<f32> = (0..k).map(|j| f32::from_bits(unsafe { at(IDS + k + j).read_volatile() })).collect();
        let routed_slots: Vec<i32> = (0..k).map(|j| unsafe { at(IDS + 2 * k + j).read_volatile() as i32 }).collect();
        ensure!(routed_slots.contains(&-1), "expected a missed expert slot (-1)");
        let mut cpu_out = vec![0.0_f32; n];
        for i in 0..n {
            let hi = f32::from_bits(unsafe { at(h_off + i).read_volatile() });
            // Simulate CPU expert result: weighted 2.0 * h[i] for every missed slot.
            let mut sum = 0.0_f32;
            for j in 0..k {
                if routed_slots[j] == -1 { sum += routed_wts[j] * (2.0 * hi); }
            }
            cpu_out[i] = sum;
            unsafe { at(y_off + i).write_volatile(sum.to_bits()) };
        }
        fence(Ordering::SeqCst);
        unsafe { at(DONE).write_volatile(seq) };
        Ok((routed_ids, routed_wts))
    });

    backend.moe_route(logits.addr(), n_exp, k, 1.0, table.addr(), ids.addr(), wts.addr(), slots.addr(),
        wh.addr(), h.addr(), mb_buf.addr(), n, h_off, step.addr(), 1, 0, false, 0, 0)?;
    backend.moe_combine(x.addr(), ye.addr(), wh.addr(), k, 0, 0, mb_buf.addr(), y_off, step.addr(), slots.addr(), n, 1)?;
    let got = backend.get::<f32>(&x, 0, n)?;
    let (routed_ids, routed_wts) = worker.join().expect("worker thread panicked")?;
    assert_eq!(routed_ids, vec![1, 2]);
    let expected: Vec<f32> = (0..n).map(|i| x_init[i] + routed_wts[0] * ye_vals[i] + routed_wts[1] * 2.0 * h_vals[i]).collect();
    compare(&got, &expected, 1e-5)?;
    Ok(())
}

#[test]
#[ignore = "requires STRATA_EXPERIMENTAL_PASCAL=1, NVRTC 12.x, SM 6.1 hardware and RS11_GGUF"]
fn pascal_model_parity() -> anyhow::Result<()> {
    let path = std::env::var_os("RS11_GGUF").context("set RS11_GGUF to a verified GGUF model")?;
    let chunk: usize = std::env::var("RS11_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let margin_mb: usize = std::env::var("RS11_VRAM_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
    let model = Model::load(&gguf)?;
    let gpu_dev = Gpu::new(0)?;
    let mut gpu = GpuModel::load(&model, Box::new(gpu_dev), 256, chunk, margin_mb << 20, 0)?;
    let mut cpu = State::new(&model.cfg);

    let prompt: Vec<u32> = (33..=48).collect();
    let actual = gpu.prefill(&prompt)?;
    let mut expected = Vec::new();
    for &t in &prompt { expected = model.step(&mut cpu, t); }
    compare(&actual, &expected, 0.05)?;

    for token in [50, 51, 52, 53] {
        let actual = gpu.step(token)?;
        let expected = model.step(&mut cpu, token);
        compare(&actual, &expected, 0.05)?;
    }

    if let Some(cache) = gpu.cache.as_ref() {
        eprintln!(
            "MoE residency: {}/{} experts ({} GPU bytes), hits={}, misses={}, mb_writes={}, mb_reads={}, cpu_ms={:.2}",
            cache.resident_count(), cache.total_experts(), cache.slot_bytes_total(),
            gpu.hits, gpu.misses, gpu.mailbox_writes.get(), gpu.mailbox_reads.get(),
            gpu.cpu_time.as_secs_f64() * 1e3
        );
        if std::env::var("STRATA_EXPERT_MB").as_deref() == Ok("0") {
            ensure!(cache.resident_count() == 0 && gpu.misses > 0 && gpu.mailbox_writes.get() > 0,
                "STRATA_EXPERT_MB=0 did not execute experts on CPU via mailbox");
        } else if cache.fully_resident() {
            ensure!(gpu.misses == 0 && gpu.mailbox_writes.get() == 0 && gpu.mailbox_reads.get() == 0,
                "fully resident MoE should use the zero-mailbox fast path");
        } else {
            ensure!(cache.resident_count() > 0 && cache.resident_count() < cache.total_experts(),
                "expected partial expert residency");
        }
    }
    Ok(())
}
