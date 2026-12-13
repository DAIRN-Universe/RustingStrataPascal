use super::{Gpu, PASCAL_HEADS, pascal_device_policy, pascal_source};
use crate::backend::{ATT_SPLITS, Backend};
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::ensure;
use half::f16;

#[test]
fn pascal_architecture_policy() {
    for cc in [(5, 2), (6, 0), (6, 2), (7, 0), (7, 5), (8, 0), (9, 0)] {
        assert!(pascal_device_policy(true, cc, Some((12, 4))).is_err());
    }
    assert!(pascal_device_policy(false, (6, 1), Some((12, 4))).is_err());
    for nvrtc in [None, Some((11, 8)), Some((13, 0))] {
        assert!(pascal_device_policy(true, (6, 1), nvrtc).is_err());
    }
    assert!(pascal_device_policy(true, (6, 1), Some((12, 4))).is_ok());

    let source = pascal_source();
    assert!(source.starts_with("#define MMA_FMA 1\n"));
    assert!(source.contains("#define GEMM_TC 0\n"));
    assert!(super::min_arch_error("Pascal", (6, 1)).is_some());
    for (cc, fma, int8) in [((7, 0), false, false), ((7, 5), true, false), ((8, 6), false, true)] {
        assert!(super::min_arch_error("CUDA", cc).is_none());
        assert_eq!(super::turing_fma("GTX 1660", cc, false, false), fma);
        assert_eq!(super::int8_gemm_arch(cc), int8);
    }
}

#[test]
fn pascal_rejects_unsupported_kv_settings() {
    use super::pascal_fp16_kv;
    use std::ffi::OsStr;

    let f16 = Some(OsStr::new("f16"));
    assert!(pascal_fp16_kv(None, None, None, false));
    assert!(pascal_fp16_kv(f16, f16, Some(OsStr::new("f16-f16")), false));
    assert!(!pascal_fp16_kv(f16, f16, None, true));
    for value in ["", "fp16", "q8", "q2", "f16-q8"] {
        let invalid = Some(OsStr::new(value));
        assert!(!pascal_fp16_kv(invalid, None, None, false));
        assert!(!pascal_fp16_kv(None, invalid, None, false));
        assert!(!pascal_fp16_kv(f16, f16, invalid, false));
    }
}

#[test]
fn pascal_decode_dispatch() {
    use super::decode_launch_policy;

    for threshold in [0, 256, i32::MAX] {
        assert_eq!(decode_launch_policy(true, threshold), (i32::MAX, true, false));
    }
    assert_eq!(decode_launch_policy(false, 0), (0, false, true));
    assert_eq!(decode_launch_policy(false, 256), (256, true, true));
    assert_eq!(decode_launch_policy(false, i32::MAX), (i32::MAX, true, false));
}

#[test]
#[ignore = "requires explicit Pascal opt-in, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_loads_module() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    assert!(gpu.experimental_pascal());
    assert_eq!(gpu.verify_rows(), 1);
    assert_eq!(gpu.kv_k_mode, 0);
    assert_eq!(gpu.kv_v_mode, 0);
    assert!(!gpu.int8_mma && !gpu.dp4a_gemm);
    assert!(gpu.share().is_err());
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
#[ignore = "requires explicit Pascal opt-in, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_q2_gemv_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    let backend: &dyn Backend = &gpu;
    let ty = GgmlType::Q2_0;
    let rows = 43;
    for cols in [512, 2048, 6144] {
        gpu.check_pascal_projection(cols)?;
        let data: Vec<u8> = (0..rows * cols / ty.block_elems()).flat_map(|block| {
            let scale = f16::from_f32(0.03125 + (block % 7) as f32 / 128.0);
            scale.to_le_bytes().into_iter()
                .chain((0..16).map(move |i| ((block * 73 + i * 29 + block / 11) % 256) as u8))
        }).collect();
        let tensor = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
        let input = values(cols, 7);
        let rounded: Vec<f32> = input.chunks_exact(32).flat_map(|group| {
            let abs_max = group.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
            let scale = abs_max / 127.0;
            group.iter().map(move |x| (x * (127.0 / abs_max)).round_ties_even() * scale)
        }).collect();
        let mut expected = vec![0.0; rows];
        tensor.matvec(&rounded, &mut expected);
        let weights = gpu.upload(&tensor)?;
        let x = backend.zeros::<f32>(cols)?;
        backend.put(&input, &x, 0)?;
        let y = backend.zeros::<f32>(rows + 1)?;
        backend.put(&vec![91.0_f32; rows + 1], &y, 0)?;
        gpu.gemv(&weights, x.addr(), y.addr())?;
        let result = backend.get::<f32>(&y, 0, rows + 1)?;
        assert_eq!(result[rows], 91.0);
        compare(&result[..rows], &expected, 1e-4)?;
    }
    Ok(())
}

fn causal_attention(q: &[f32], gate: &[f32], k: &[u16], v: &[u16], rows: usize) -> Vec<f32> {
    let (nh, nkv, hd) = PASCAL_HEADS;
    let stride = nkv * hd;
    let half = |bits| f64::from(f16::from_bits(bits).to_f32());
    let mut result = Vec::with_capacity(q.len());
    for (h, qh) in q.chunks_exact(hd).enumerate() {
        let kv_head = h / (nh / nkv) * hd;
        let logits: Vec<f64> = (0..rows).map(|r| {
            let start = r * stride + kv_head;
            qh.iter().zip(&k[start..start + hd]).map(|(&a, &b)| f64::from(a) * half(b)).sum::<f64>() / 16.0
        }).collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let prob: Vec<f64> = logits.iter().map(|&v| (v - max).exp()).collect();
        let denom: f64 = prob.iter().sum();
        result.extend((0..hd).map(|d| {
            let value: f64 = prob.iter().enumerate().map(|(r, &p)| p * half(v[r * stride + kv_head + d])).sum();
            let sigmoid = 1.0 / (1.0 + (-f64::from(gate[h * 2 * hd + hd + d])).exp());
            (value / denom * sigmoid) as f32
        }));
    }
    result
}

#[test]
#[ignore = "requires explicit Pascal opt-in, NVRTC 12.x and SM 6.1 hardware"]
fn pascal_kv_decode_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    let backend: &dyn Backend = &gpu;
    let (nh, nkv, hd) = PASCAL_HEADS;
    let stride = nkv * hd;
    let rows = 4097;
    let canary = 0x7e00_u16;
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
    let gate = values(nh * 2 * hd, 3);
    let dq = backend.zeros::<f32>(q.len())?;
    let dg = backend.zeros::<f32>(gate.len())?;
    let out = backend.zeros::<f32>(q.len() + 1)?;
    let part = backend.zeros::<f32>(nh * ATT_SPLITS * (hd + 2))?;
    backend.put(&q, &dq, 0)?;
    backend.put(&gate, &dg, 0)?;
    backend.put(&[91.0_f32], &out, q.len())?;
    for prefix in [1, 31, 32, 33, 256, 529, 4096] {
        let row = prefix - 1;
        let at = row * stride;
        let seed = vec![canary; stride];
        backend.put(&seed, &kc, at)?;
        backend.put(&seed, &vc, at)?;
        backend.put(&k[at..at + stride], &src_k, 0)?;
        backend.put(&v[at..at + stride], &src_v, 0)?;
        backend.put(&[row as i32, 0], &step, 0)?;
        gpu.kv_store(src_k.addr(), src_v.addr(), kc.addr(), vc.addr(), stride, 1, step.addr(), hd)?;
        assert_eq!(backend.get::<u16>(&kc, 0, kh.len())?, kh, "K store at row {row}");
        assert_eq!(backend.get::<u16>(&vc, 0, vh.len())?, vh, "V store at row {row}");
        // A grouped threshold of zero would normally select grouped attention for every prefix.
        gpu.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), out.addr(), part.addr(),
            step.addr(), nh, nkv, hd, 1.0 / 16.0, 0, 1, 0, 0)?;
        let actual = backend.get::<f32>(&out, 0, q.len() + 1)?;
        assert_eq!(actual[q.len()], 91.0);
        eprintln!("prefix {prefix}");
        compare(&actual[..q.len()], &causal_attention(&q, &gate, &kh, &vh, prefix), 1e-5)?;
    }
    Ok(())
}
