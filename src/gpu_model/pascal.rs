use super::{GpuModel, LayerKind, Mixer, Model};
use crate::backend::{ATT_SPLITS, Backend};
use crate::cuda::{Gpu, PASCAL_HEADS};
use crate::quant::GgmlType;
use anyhow::{Context, ensure};

const MAX_CONTEXT: usize = 4096;
const MAX_PROJECTION: usize = 16_384;

pub(super) fn load<'a>(m: &'a Model<'a>, device: usize, ctx: usize, margin: usize) -> anyhow::Result<GpuModel<'a>> {
    let weights = check_model(m, ctx)?;
    let gpu = Gpu::new_pascal(device)?;
    let c = &m.cfg;
    for cols in [c.n_embd, c.n_ff, c.n_head * c.head_dim] {
        gpu.check_pascal_projection(cols)?;
    }
    let (free, total) = gpu.mem_info()?;
    let kv = 4 * ctx * c.n_head_kv * c.head_dim * c.layers.iter().filter(|&&l| l == LayerKind::Attn).count();
    let required = weights.checked_add(kv).and_then(|n| n.checked_add(margin))
        .context("Pascal resident model byte count overflow")?;
    ensure!(required <= free && margin < total,
        "Pascal resident weights and KV require {required} bytes including margin, with {free} bytes free");
    let model = GpuModel::load(m, Box::new(gpu), ctx, 0, margin, 0)?;
    let (free, _) = model.gpu.mem_info()?;
    ensure!(free >= margin, "Pascal resident model leaves {free} bytes free, below the {margin}-byte margin");
    check_decode_buffers(&model)?;
    Ok(model)
}

pub(super) fn check_model(m: &Model<'_>, ctx: usize) -> anyhow::Result<usize> {
    let c = &m.cfg;
    let g = m.w.g;
    ensure!(!c.is_moe() && c.n_expert == 0 && c.n_expert_used == 0 && c.n_ff_exp == 0 && c.n_ff_shexp == 0,
        "MoE is unsupported on SM 6.1 CUDA");
    ensure!(c.arch == "qwen35" && (4..=MAX_CONTEXT).contains(&ctx)
        && (1..=128).contains(&c.n_layer) && c.layers.len() == c.n_layer
        && c.layers.contains(&LayerKind::Attn) && c.phys_layer.iter().copied().eq(0..c.n_layer),
        "SM 6.1 CUDA requires a non-looped dense qwen35 model and context in 4..={MAX_CONTEXT}");
    ensure!(c.hc_n == 0 && c.mhc_streams == 0 && c.n_embd_ple == 0 && c.idx_top_k == 0
        && !c.attn_sinks && c.n_swa == 0 && !c.swa.iter().any(|&s| s)
        && c.n_nextn == 0 && c.eagle3.is_none() && c.dflash.is_none()
        && m.draft_model.is_none() && m.loras.is_empty() && m.w.aux_g.is_none() && m.w.built.is_empty(),
        "SM 6.1 CUDA does not support attention extensions, adapters or drafts");
    ensure!((c.n_head, c.n_head_kv, c.head_dim) == PASCAL_HEADS && c.q_gate
        && c.rope_layer.iter().all(|&r| r) && c.n_rot > 0 && c.n_rot <= c.head_dim
        && c.n_rot.is_multiple_of(2) && c.rope_base.is_finite() && c.rope_base > 0.0
        && c.eps.is_finite() && c.eps > 0.0,
        "SM 6.1 CUDA requires gated 8/2-head attention of width 256 with valid RoPE and RMSNorm");
    if let Some(width) = g.meta.get("qwen35.attention.value_length") {
        ensure!(width.as_u64() == Some(256), "SM 6.1 CUDA requires equal key and value widths");
    }
    ensure!(!g.moe.prefill_cpu && g.moe.cpu_frac.is_none() && g.moe.host_share == 0 && !g.moe.no_fused
        && ["STRATA_KV_HOST", "STRATA_KV_GROW_MOE", "STRATA_KV_WINDOW", "STRATA_SPEC_SNAP", "STRATA_VERIFY_GEMM"]
            .iter().all(|key| std::env::var_os(key).is_none()),
        "SM 6.1 CUDA requires resident fixed KV and the default single-token decode path");
    let ssm = (c.ssm_n_group, c.ssm_dt_rank, c.ssm_d_state, c.ssm_d_inner, c.ssm_conv);
    ensure!(supports_recurrence(ssm, c.layers.contains(&LayerKind::Delta), c.k_interleave),
        "SM 6.1 CUDA requires the supported recurrent DeltaNet layout");
    let had = c.hadamard.as_ref().context("SM 6.1 CUDA requires dense Hadamard metadata")?;
    ensure!(had.dense && had.block == 512 && !g.tensors.contains_key("output.weight")
        && g.meta.get("prism.hadamard.version").and_then(|v| v.as_u64()) == Some(2)
        && g.meta.get("prism.hadamard.sign_mode").and_then(|v| v.as_str()) == Some("explicit"),
        "SM 6.1 CUDA requires the existing dense Hadamard v2 layout with explicit signs and tied output");
    ensure!([c.n_embd, c.n_ff].into_iter().all(|width| (512..=MAX_PROJECTION).contains(&width)
        && width.is_multiple_of(512)) && (1..=262_144).contains(&c.n_vocab),
        "SM 6.1 CUDA projection or vocabulary exceeds supported bounds");
    check_dense_inventory(m)
}

fn supports_recurrence(shape: (usize, usize, usize, usize, usize), has_delta: bool, interleave: bool) -> bool {
    // The dense Hadamard loader uses the recurrent geometry for its SSM permutation.
    has_delta && !interleave && shape == (16, 16, 128, 2048, 4)
}

#[test]
fn pascal_requires_recurrent_layout() {
    let shape = (16, 16, 128, 2048, 4);
    assert!(supports_recurrence(shape, true, false));
    assert!(!supports_recurrence((0, 0, 0, 0, 0), false, false));
    assert!(!supports_recurrence(shape, false, false));
    assert!(!supports_recurrence(shape, true, true));
}

fn check_decode_buffers(model: &GpuModel<'_>) -> anyhow::Result<()> {
    let (nh, nkv, hd) = PASCAL_HEADS;
    let (q, kv) = (nh * hd, nkv * hd);
    for (name, elements) in [("q", q), ("qg", 2 * q), ("att", q),
        ("attp", nh * ATT_SPLITS * (hd + 2)), ("kraw", kv), ("k", kv), ("v", kv)] {
        ensure!(model.bufs.get(name).is_some_and(|buf| buf.len() >= elements * size_of::<f32>()),
            "SM 6.1 CUDA decode buffer {name} is too small");
    }
    ensure!(model.step_buf.len() >= 2 * size_of::<i32>(), "SM 6.1 CUDA step buffer is too small");
    for layer in &model.layers {
        if let Mixer::Attn { kc, vc, .. } = &layer.mixer {
            let needed = model.ctx * kv * size_of::<u16>();
            ensure!(kc.len() == 1 && vc.len() == 1 && kc[0].len() >= needed && vc[0].len() >= needed,
                "SM 6.1 CUDA requires one full resident FP16 KV slot");
        }
    }
    Ok(())
}

fn check_dense_inventory(m: &Model<'_>) -> anyhow::Result<usize> {
    let g = m.w.g;
    let c = &m.cfg;
    let (hd, embed, ff) = (c.head_dim as u64, c.n_embd as u64, c.n_ff as u64);
    let (q, kv) = (c.n_head as u64 * hd, c.n_head_kv as u64 * hd);
    let (inner, nk, nv, state) = (c.ssm_d_inner as u64, c.ssm_n_group as u64, c.ssm_dt_rank as u64, c.ssm_d_state as u64);
    let channels = inner + 2 * nk * state;
    let mut consumed = 0;
    let mut bytes = 0usize;
    let mut check = |name: &str, ty: GgmlType, dims: &[u64]| -> anyhow::Result<()> {
        let t = g.tensors.get(name).with_context(|| format!("missing Pascal tensor {name}"))?;
        ensure!(GgmlType::from_u32(t.ty)? == ty && t.dims == dims && t.file == 0,
            "Pascal tensor {name}: expected {}, dimensions {dims:?}, file 0", ty.name());
        let tensor = m.w.get(name)?;
        let expected_bytes = dims.iter().copied().product::<u64>() as usize / ty.block_elems() * ty.block_bytes();
        ensure!(tensor.data.len() == expected_bytes && tensor.scale == 1.0,
            "Pascal tensor {name}: invalid byte count or weight scale");
        bytes = bytes.checked_add(expected_bytes).context("Pascal weight byte count overflow")?;
        consumed += 1;
        Ok(())
    };
    use GgmlType::{F32, Q2_0};
    check("token_embd.weight", Q2_0, &[embed, c.n_vocab as u64])?;
    check("output_norm.weight", F32, &[embed])?;
    for (il, kind) in c.layers.iter().enumerate() {
        let mut layer = |name, ty, dims: &[u64]| check(&format!("blk.{il}.{name}"), ty, dims);
        for (name, dims) in [
            ("ffn_gate.weight", [embed, ff]), ("ffn_up.weight", [embed, ff]),
            ("ffn_down.weight", [ff, embed]),
        ] { layer(name, Q2_0, &dims)?; }
        for name in ["attn_norm.weight", "post_attention_norm.weight"] { layer(name, F32, &[embed])?; }
        match kind {
            LayerKind::Attn => {
                layer("attn_q.weight", Q2_0, &[embed, 2 * q])?;
                for name in ["attn_k.weight", "attn_v.weight"] { layer(name, Q2_0, &[embed, kv])?; }
                layer("attn_output.weight", Q2_0, &[q, embed])?;
                for name in ["attn_q_norm.weight", "attn_k_norm.weight"] { layer(name, F32, &[hd])?; }
            }
            LayerKind::Delta => {
                layer("attn_qkv.weight", Q2_0, &[embed, channels])?;
                layer("attn_gate.weight", Q2_0, &[embed, inner])?;
                layer("ssm_out.weight", Q2_0, &[inner, embed])?;
                for name in ["ssm_alpha.weight", "ssm_beta.weight"] { layer(name, F32, &[embed, nv])?; }
                for name in ["ssm_a", "ssm_dt.bias"] { layer(name, F32, &[nv])?; }
                layer("ssm_norm.weight", F32, &[state])?;
                layer("ssm_conv1d.weight", F32, &[c.ssm_conv as u64, channels])?;
            }
        }
    }
    ensure!(consumed == g.tensors.len(), "unsupported tensors outside the Pascal dense execution path");
    Ok(bytes)
}

#[test]
#[ignore = "requires explicit Pascal opt-in, NVRTC 12.x, SM 6.1 hardware and Bonsai 2B Q2_0"]
fn pascal_bonsai_decode_matches_cpu() -> anyhow::Result<()> {
    use crate::model::State;
    use std::io::Write;

    let path = std::env::var_os("RS05_B_GGUF").context("set RS05_B_GGUF to the verified Bonsai 2B Q2_0")?;
    let output = std::env::var_os("RS05_B_LOGITS").context("set RS05_B_LOGITS to a new logits file")?;
    let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
    let model = Model::load(&gguf)?;
    let mut gpu = GpuModel::load_pascal(&model, 0, 256, 256 << 20)?;
    let mut cpu = State::new(&model.cfg);
    let prompt: Vec<u32> = (33..=97).collect();
    let mut actual = gpu.prefill(&prompt)?;
    let mut expected = Vec::new();
    for &token in &prompt {
        expected = model.step(&mut cpu, token);
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create_new(output)?);
    let compare = |label: &str, got: &[f32], reference: &[f32], file: &mut std::io::BufWriter<_>| -> anyhow::Result<()> {
        ensure!(got.len() == reference.len() && !got.is_empty());
        let (mut sq, mut norm, mut max_abs) = (0.0, 0.0, 0.0_f64);
        for (&g, &r) in got.iter().zip(reference) {
            ensure!(g.is_finite() && r.is_finite(), "{label}: non-finite logits");
            let delta = f64::from(g) - f64::from(r);
            sq += delta * delta;
            norm += f64::from(r).powi(2);
            max_abs = max_abs.max(delta.abs());
            file.write_all(&g.to_le_bytes())?;
        }
        let relative = (sq / norm.max(1e-30)).sqrt();
        eprintln!("{label}: relative L2 {relative:.6e}, max abs {max_abs:.6e}");
        ensure!(relative <= 0.05 && max_abs <= 1.0, "{label}: CPU logits parity failed");
        Ok(())
    };
    compare("prompt", &actual, &expected, &mut file)?;
    for token in [100, 101, 102, 103] {
        actual = gpu.step(token)?;
        expected = model.step(&mut cpu, token);
        compare(&format!("forced decode token {token}"), &actual, &expected, &mut file)?;
    }
    let greedy = gpu.step_greedy(104)?;
    expected = model.step(&mut cpu, 104);
    actual = gpu.gpu.get(&gpu.logits, 0, model.cfg.n_vocab)?;
    compare("greedy decode", &actual, &expected, &mut file)?;
    let argmax = actual.iter().enumerate().rev().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
    assert_eq!(greedy as usize, argmax);
    assert!(gpu.verify(&[105, 106]).is_err());
    file.flush()?;
    Ok(())
}
