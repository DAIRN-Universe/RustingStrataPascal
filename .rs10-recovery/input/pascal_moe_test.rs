use super::Gpu;
use crate::backend::Backend;
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::ensure;
use half::f16;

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
fn pascal_resident_moe_k_quants_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new_pascal_resident_moe_test(0)?;
    let backend: &dyn Backend = &gpu;
    let (rows, cols, experts) = (37, 1024, 3);
    let step = backend.zeros::<i32>(2)?;
    let logits = backend.zeros::<f32>(experts)?;
    let table = backend.zeros::<i32>(experts)?;
    let id = backend.zeros::<i32>(1)?;
    let slot = backend.zeros::<i32>(1)?;
    let score = backend.zeros::<f32>(1)?;
    let weight = backend.zeros::<f32>(1)?;
    let scores = [0.25_f32, 3.0, -2.0];
    let placement = [2_i32, 0, 1];
    backend.put(&scores, &logits, 0)?;
    backend.put(&placement, &table, 0)?;
    gpu.moe_route(logits.addr(), experts, 1, 0.0, table.addr(), id.addr(), score.addr(),
        slot.addr(), weight.addr(), 0, 0, cols, 0, step.addr(), 1, 0, false, 0, 0)?;
    let expected_id = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(backend.get::<i32>(&id, 0, 1)?, [expected_id as i32]);
    assert_eq!(backend.get::<i32>(&slot, 0, 1)?, [placement[expected_id]]);
    compare(&backend.get::<f32>(&weight, 0, 1)?, &[1.0], 1e-6)?;

    let input = values(cols, 7);
    let rounded: Vec<f32> = input.chunks_exact(32).flat_map(|group| {
        let max = group.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
        group.iter().map(move |x| (x * (127.0 / max)).round_ties_even() * (max / 127.0))
    }).collect();
    let x = backend.zeros::<f32>(cols)?;
    backend.put(&input, &x, 0)?;
    for ty in [GgmlType::Q4K, GgmlType::Q6K] {
        gpu.check_pascal_projection(ty, cols, true)?;
        let row_bytes = ty.row_bytes(cols as u64);
        let expert_bytes = rows * row_bytes;
        let data: Vec<u8> = (0..experts * rows * cols / ty.block_elems()).flat_map(|index| {
            let mut block: Vec<u8> = (0..ty.block_bytes()).map(|i| ((index * 19 + i * 31 + index / 7) % 256) as u8).collect();
            let scale = f16::from_f32(0.004 + (index % 11) as f32 * 0.0005).to_le_bytes();
            if ty == GgmlType::Q4K {
                block[0..2].copy_from_slice(&scale);
                block[2..4].copy_from_slice(&f16::from_f32(0.002).to_le_bytes());
            } else {
                let tail = block.len() - 2;
                block[tail..].copy_from_slice(&scale);
            }
            block
        }).collect();
        let offset = placement[expected_id] as usize * expert_bytes;
        let tensor = Tensor { ty, cols, rows, data: &data[offset..offset + expert_bytes], scale: 1.0 };
        let mut expected = vec![0.0; rows];
        tensor.matvec(&rounded, &mut expected);
        let stride = expert_bytes.next_multiple_of(16);
        let w = backend.zeros::<u8>(stride * experts)?;
        for (idx, bytes) in data.chunks_exact(expert_bytes).enumerate() {
            backend.put(bytes, &w, idx * stride)?;
        }
        let y = backend.zeros::<f32>(rows + 1)?;
        backend.put(&[99.0_f32], &y, rows)?;
        gpu.moe_gemv(ty, rows, cols, w.addr(), stride, slot.addr(), 1, x.addr(), cols, 1, y.addr(), None, 0)?;
        let actual = backend.get::<f32>(&y, 0, rows + 1)?;
        assert_eq!(actual[rows], 99.0);
        compare(&actual[..rows], &expected, 1e-4)?;
        let residual = backend.zeros::<f32>(rows)?;
        backend.put(&vec![0.125_f32; rows], &residual, 0)?;
        gpu.moe_combine(residual.addr(), y.addr(), weight.addr(), 1, 0, 0, 0, 0, step.addr(), slot.addr(), rows, 1)?;
        for v in &mut expected { *v += 0.125; }
        compare(&backend.get::<f32>(&residual, 0, rows)?, &expected, 1e-4)?;
    }
    Ok(())
}
