use anyhow::{Result, ensure};

use super::{Gpu, pascal_test_ref::{random_tensor, rel_l2, xs}};
use crate::{backend::Backend, quant::GgmlType, weights::Tensor};

fn check_output(got: &[f32], expected: &[f32], rel: f32, abs: f32) -> Result<()> {
    ensure!(got.len() == expected.len() + 1 && got[expected.len()].to_bits() == f32::NAN.to_bits(),
        "output canary overwritten");
    let got = &got[..expected.len()];
    ensure!(got.iter().all(|x| x.is_finite()), "incomplete or non-finite output");
    let error = rel_l2(got, expected);
    let max_abs = got.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    eprintln!("relative L2 {error:e}, maximum absolute error {max_abs:e}");
    ensure!(error <= rel && max_abs <= abs, "synthetic kernel output differs from CPU");
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1"]
fn pascal_q2_dequant() -> Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    let g: &dyn Backend = &gpu;
    // More than one block per invocation and an input wider than the block.
    let (rows, cols) = (5, 320);
    let data = random_tensor(GgmlType::Q2_0, rows, cols, 231);
    let tensor = Tensor { ty: GgmlType::Q2_0, cols, rows, data: &data, scale: 1.0 };
    let w = g.upload(&tensor)?;
    let expected: Vec<_> = data.chunks_exact(18).flat_map(|block| {
        let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        (0..64).map(move |i| {
            let code = (block[2 + i / 4] >> (2 * (i % 4))) & 3;
            (f32::from(code) - 1.0) * d
        })
    }).collect();
    let out = g.zeros::<f32>(expected.len() + 1)?;
    for _ in 0..2 {
        g.put(&vec![f32::NAN; expected.len() + 1], &out, 0)?;
        g.dequant(&w, rows, out.addr())?;
        check_output(&g.get(&out, 0, expected.len() + 1)?, &expected, 0.0, 0.0)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1"]
fn pascal_hadamard() -> Result<()> {
    check_pascal_hadamard(512, 1024, 3)
}

#[test]
#[ignore = "requires SM 6.1"]
fn rs07_hadamard_4096() -> Result<()> {
    check_pascal_hadamard(4096, 12288, 2)
}

#[test]
#[ignore = "requires SM 6.1"]
fn rs07_hadamard_distinct_widths() -> Result<()> {
    check_hadamard_distinct_widths(512, &[2560, 4096, 9216], 16, 32)
}

#[test]
#[ignore = "requires SM 6.1"]
fn rs07_g_hadamard_1024_target_widths() -> Result<()> {
    check_hadamard_distinct_widths(1024, &[5120, 6144, 17408], 16, 48)
}

fn check_hadamard_distinct_widths(block: usize, widths: &[usize], nk: usize, nv: usize) -> Result<()> {
    let gpu = Gpu::new_pascal_profile(0, true, block)?;
    let g: &dyn Backend = &gpu;
    let rows = 3;
    let max_width = *widths.iter().max().unwrap();
    let scratch = g.zeros::<f32>(rows * max_width + 1)?;
    let perm_width = nv * 128;
    for (slot, &n) in widths.iter().enumerate() {
        let signs: Vec<_> = (0..n).map(|i| if i % (slot + 2) == 0 { -1.0 } else { 1.0 }).collect();
        let sign = g.zeros::<f32>(n)?;
        g.put(&signs, &sign, 0)?;
        let input = xs(rows * n);
        let x = g.zeros::<f32>(input.len())?;
        g.put(&input, &x, 0)?;
        let mut perm = None;
        let rep = nv / nk;
        let source_col = |j: usize| {
            if n == perm_width && rep > 1 {
                let (h, r, k) = (j % 128, j / 128 % rep, j / 128 / rep);
                h + 128 * (k + nk * r)
            } else {
                j
            }
        };
        if n == perm_width && rep > 1 {
            let indices: Vec<_> = (0..n).map(|j| source_col(j) as u32).collect();
            let buf = g.zeros::<u32>(n)?;
            g.put(&indices, &buf, 0)?;
            perm = Some(buf);
        }
        let expected: Vec<_> = input.chunks_exact(n).flat_map(|row| {
            let signs = &signs;
            (0..n).map(move |i| {
                let base = i / block * block;
                let sum: f64 = (0..block).map(|j| {
                    let parity = if (i % block & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                    parity * f64::from(row[source_col(base + j)]) * f64::from(signs[base + j])
                }).sum();
                (sum / (block as f64).sqrt()) as f32
            })
        }).collect();
        g.put(&vec![f32::NAN; rows * n + 1], &scratch, 0)?;
        g.hadamard(x.addr(), 0, sign.addr(), perm.as_ref().map_or(0, |b| b.addr()), scratch.addr(), n, block, rows)?;
        check_output(&g.get(&scratch, 0, rows * n + 1)?, &expected, 1e-6, 1e-5)?;
        assert_eq!(g.get::<f32>(&x, 0, input.len())?, input, "Hadamard changed its source");
    }
    Ok(())
}

fn check_pascal_hadamard(block: usize, n: usize, rows: usize) -> Result<()> {
    let gpu = Gpu::new_pascal_profile(0, true, block)?;
    let g: &dyn Backend = &gpu;
    let signs: Vec<_> = (0..n).map(|i| if i % 5 < 2 { -1.0 } else { 1.0 }).collect();
    let sign = g.zeros::<f32>(n)?;
    g.put(&signs, &sign, 0)?;
    let x = g.zeros::<f32>(n * rows + 1)?;
    for offset in [0, 7] {
        let mut input = xs(n * rows + offset).split_off(offset);
        let expected: Vec<_> = input.chunks_exact(block).enumerate().flat_map(|(b, input)| {
            let start = b * block % n;
            let signs = &signs[start..start + block];
            (0..block).map(move |i| {
                let sum: f64 = input.iter().zip(signs).enumerate().map(|(j, (&v, &sign))| {
                    let parity = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                    parity * f64::from(v) * f64::from(sign)
                }).sum();
                (sum / (block as f64).sqrt()) as f32
            })
        }).collect();
        input.push(f32::NAN);
        g.put(&input, &x, 0)?;
        g.hadamard(x.addr(), 0, sign.addr(), 0, x.addr(), n, block, rows)?;
        check_output(&g.get(&x, 0, input.len())?, &expected, 1e-6, 1e-5)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1"]
fn pascal_conv_fifo() -> Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    let g: &dyn Backend = &gpu;
    let (ch, kw, t) = (517, 4, 5);
    let state_len = ch * (kw - 1);
    let initial = xs(state_len);
    let inputs = xs(t * ch + 7).split_off(7);
    let weights = xs(ch * kw + 11).split_off(11);
    let x = g.zeros::<f32>(inputs.len())?;
    let w = g.zeros::<f32>(weights.len())?;
    let out = g.zeros::<f32>(inputs.len() + 1)?;
    let state = g.zeros::<f32>(state_len)?;
    let snapshots = g.zeros::<f32>((t - 1) * state_len)?;
    g.put(&inputs, &x, 0)?;
    g.put(&weights, &w, 0)?;

    let history = [initial.as_slice(), &inputs].concat();
    let expected: Vec<_> = (0..inputs.len()).map(|i| {
        let c = i % ch;
        let sum: f64 = (0..kw).map(|k| f64::from(history[i + k * ch]) * f64::from(weights[c * kw + k])).sum();
        (sum / (1.0 + (-sum).exp())) as f32
    }).collect();
    for chunk in [2, t] {
        g.put(&initial, &state, 0)?;
        g.put(&vec![f32::NAN; inputs.len() + 1], &out, 0)?;
        g.conv_seq(x.addr(), state.addr(), w.addr(), out.addr(), ch, kw, chunk, snapshots.addr(), chunk - 1)?;
        let saved = g.get::<f32>(&snapshots, 0, (chunk - 1) * state_len)?;
        for (i, fifo) in saved.chunks_exact(state_len).enumerate() {
            let start = (i + 1) * ch;
            ensure!(fifo == &history[start..start + state_len], "wrong convolution snapshot");
        }
        for token in chunk..t {
            let offset = (4 * token * ch) as u64;
            g.conv_silu(x.addr() + offset, state.addr(), w.addr(), out.addr() + offset, ch, kw, 0, 1e-6)?;
        }
        ensure!(g.get::<f32>(&state, 0, state_len)? == history[t * ch..], "wrong final FIFO");
        check_output(&g.get(&out, 0, inputs.len() + 1)?, &expected, 1e-6, 1e-5)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires SM 6.1"]
fn pascal_delta_state() -> Result<()> {
    check_pascal_delta_state(2, 4)
}

#[test]
#[ignore = "requires SM 6.1"]
fn rs07_delta_state_16_32() -> Result<()> {
    check_pascal_delta_state(16, 32)
}

#[test]
#[ignore = "requires SM 6.1"]
fn rs07_g_delta_state_16_48() -> Result<()> {
    check_pascal_delta_state(16, 48)
}

fn check_pascal_delta_state(nk: usize, nv: usize) -> Result<()> {
    let gpu = Gpu::new_pascal(0)?;
    let g: &dyn Backend = &gpu;
    // dk=128 stages 16 tokens. Include a partial second stage and all eight warps.
    let (dk, dv, t) = (128, 128, 19);
    let (width, output_width, state_len) = (2 * nk * dk + nv * dv, nv * dv, nv * dv * dk);
    let y: Vec<_> = xs(t * width).into_iter().map(|v| v * 0.05).collect();
    let beta: Vec<_> = xs(t * nv + 7)[7..].iter().map(|v| 0.5 + v * 0.2).collect();
    let decay: Vec<_> = xs(t * nv + 11)[11..].iter().map(|v| -0.2 + v * 0.1).collect();
    let scale = 1.0 / (dk as f32).sqrt();
    let dy = g.zeros::<f32>(y.len())?;
    let db = g.zeros::<f32>(beta.len())?;
    let dg = g.zeros::<f32>(decay.len())?;
    let out = g.zeros::<f32>(t * output_width + 1)?;
    let state = g.zeros::<f32>(state_len)?;
    let saved = g.zeros::<f32>(state_len)?;
    let snap = g.zeros::<f32>(state_len)?;
    g.put(&y, &dy, 0)?;
    g.put(&beta, &db, 0)?;
    g.put(&decay, &dg, 0)?;
    let run = |start: usize, count, snapshot| {
        g.deltanet(dy.addr() + (4 * start * width) as u64, state.addr(), db.addr() + (4 * start * nv) as u64,
            dg.addr() + (4 * start * nv) as u64, 0, 0, out.addr() + (4 * start * output_width) as u64,
            nk, nv, false, dk, dv, scale, count, width, if snapshot { snap.addr() } else { 0 }, usize::from(snapshot))
    };

    let mut cpu = vec![0.0_f64; state_len];
    let mut expected = Vec::with_capacity(t * output_width);
    let mut first_state = Vec::new();
    for (token, row) in y.chunks_exact(width).enumerate() {
        for vh in 0..nv {
            let kh = vh % nk;
            let q = &row[kh * dk..(kh + 1) * dk];
            let k = &row[(nk + kh) * dk..(nk + kh + 1) * dk];
            let v = &row[2 * nk * dk + vh * dv..][..dv];
            for (j, s) in cpu[vh * dv * dk..][..dv * dk].chunks_exact_mut(dk).enumerate() {
                for x in s.iter_mut() { *x *= f64::from(decay[token * nv + vh]).exp(); }
                let residual = f64::from(beta[token * nv + vh])
                    * (f64::from(v[j]) - s.iter().zip(k).map(|(a, &b)| a * f64::from(b)).sum::<f64>());
                for (x, &key) in s.iter_mut().zip(k) { *x += residual * f64::from(key); }
                expected.push((s.iter().zip(q).map(|(a, &b)| a * f64::from(b)).sum::<f64>() * f64::from(scale)) as f32);
            }
        }
        if token == 0 { first_state = cpu.iter().map(|&x| x as f32).collect(); }
    }
    let check_state = |actual: &[f32], reference: &[f32]| -> Result<()> {
        ensure!(actual.iter().all(|v| v.is_finite()) && rel_l2(actual, reference) <= 1e-6,
            "synthetic DeltaNet state differs from CPU");
        Ok(())
    };
    g.put(&vec![f32::NAN; expected.len() + 1], &out, 0)?;
    g.memset(&state)?;
    run(0, t, true)?;
    let full = g.get::<f32>(&out, 0, expected.len() + 1)?;
    check_output(&full, &expected, 1e-6, 1e-5)?;
    check_state(&g.get(&state, 0, state_len)?, &cpu.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
    check_state(&g.get(&snap, 0, state_len)?, &first_state)?;

    g.memset(&state)?;
    run(0, 1, false)?;
    g.dtod(&state, 0, &saved, 0, 4 * state_len)?;
    run(1, t - 1, false)?;
    let replay = g.get::<f32>(&out, 0, expected.len() + 1)?;
    check_output(&replay, &expected, 1e-6, 1e-5)?;
    g.memset(&state)?;
    ensure!(g.get::<f32>(&state, 0, state_len)?.iter().all(|&x| x == 0.0), "state reset failed");
    g.dtod(&saved, 0, &state, 0, 4 * state_len)?;
    g.put(&vec![f32::NAN; expected.len() + 1], &out, 0)?;
    run(1, t - 1, false)?;
    ensure!(g.get::<f32>(&out, 0, expected.len())?[output_width..] == replay[output_width..expected.len()],
        "restored DeltaNet state did not replay exactly");
    Ok(())
}
