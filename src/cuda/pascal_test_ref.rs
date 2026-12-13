use crate::{quant::GgmlType, weights::Tensor};

pub(super) const DECODE_REL_L2_TOLERANCE: f32 = 1e-5;
pub(super) const GEMV_REL_L2_TOLERANCE: f32 = 1e-4;
pub(super) const GEMM_REL_L2_TOLERANCE: f32 = 1e-4;

pub(super) fn fp16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect()
}

/// One query over a causal prefix, with FP32 Q and the stored FP16 K/V bits.
/// Compute one stable softmax per head in f64, independently of GPU tiling and splits.
pub(super) fn decode_f64(q: &[f32], k: &[u16], v: &[u16], nkv: usize, hd: usize, scale: f32) -> Vec<f32> {
    let nh = q.len() / hd;
    let stride = nkv * hd;
    let positions = k.len() / stride;
    let f16 = |bits| f64::from(half::f16::from_bits(bits).to_f32());
    let mut out = Vec::with_capacity(q.len());
    for (h, qh) in q.chunks_exact(hd).enumerate() {
        let offset = (h / (nh / nkv)) * hd;
        let scores: Vec<f64> = (0..positions).map(|p| {
            qh.iter().zip(&k[p * stride + offset..][..hd])
                .map(|(&q, &k)| f64::from(q) * f16(k)).sum::<f64>() * f64::from(scale)
        }).collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let denom: f64 = weights.iter().sum();
        out.extend((0..hd).map(|d| {
            (weights.iter().enumerate().map(|(p, w)| w * f16(v[p * stride + offset + d]))
                .sum::<f64>() / denom) as f32
        }));
    }
    out
}

pub(super) fn f16r(v: f32) -> f32 { half::f16::from_f32(v).to_f32() }

/// Dense prefill reference with FP16 operand rounding and FP32 products and sums.
pub(super) fn prefill_f16_reference(t: &Tensor<'_>, x: &[f32], round: impl Fn(f32) -> f32) -> Vec<f32> {
    let x: Vec<f32> = x.iter().copied().map(&round).collect();
    let mut want = vec![0f32; x.len() / t.cols * t.rows];
    let mut w = vec![0f32; t.cols];
    for row in 0..t.rows {
        t.row(row, &mut w);
        for v in &mut w { *v = round(*v); }
        for (i, xv) in x.chunks_exact(t.cols).enumerate() {
            want[i * t.rows + row] = w.iter().zip(xv).map(|(a, b)| a * b).sum();
        }
    }
    want
}

pub(super) fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

/// x as the integer GEMV path sees it: int8 per 32 elements with scale max|x| / 127 (float weight types read x as is).
pub(super) fn as_seen(ty: GgmlType, x: &[f32]) -> Vec<f32> {
    if ty.float_x() { return x.to_vec(); }
    x.chunks(32).flat_map(|b| {
        let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        b.iter().map(move |v| (v * id).round_ties_even() * (mx / 127.0))
    }).collect()
}

pub(super) fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

pub(super) fn random_tensor(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let scale = |rnd: &mut dyn FnMut() -> u32| half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_le_bytes();
    let (bb, n) = (ty.block_bytes(), rows * (cols / ty.block_elems()));
    let data: Vec<u8> = (0..n).flat_map(|_| {
        let mut b: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
        match ty {
            GgmlType::PTQ1_0 => b[26..28].copy_from_slice(&scale(&mut rnd)),
            _ => b[0..2].copy_from_slice(&scale(&mut rnd)),
        }
        b
    }).collect();
    let mut values = vec![0f32; rows * cols];
    crate::quant::dequant_row(ty, &data, &mut values);
    assert!(values.iter().all(|v| v.is_finite()), "{}: random block produced a non-finite value", ty.name());
    data
}
