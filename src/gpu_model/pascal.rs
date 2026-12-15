use super::{GpuModel, LayerKind, Mixer, Model};
use anyhow::{Context, ensure};
use crate::cuda::{PASCAL_MAX_CHUNK, PASCAL_MAX_CONTEXT, check_pascal_model_attention, check_pascal_q2_width, pascal_decode_partials};
use crate::quant::GgmlType;

/// Driver failures that leave the CUDA context unusable for further inference.
pub(super) fn cuda_context_lost(error: &anyhow::Error) -> bool {
    use cudarc::driver::{result::DriverError, sys::CUresult::*};
    error.chain().filter_map(|cause| cause.downcast_ref::<DriverError>()).any(|error| {
        matches!(error.0, CUDA_ERROR_ECC_UNCORRECTABLE | CUDA_ERROR_ILLEGAL_ADDRESS |
            CUDA_ERROR_LAUNCH_TIMEOUT | CUDA_ERROR_CONTEXT_IS_DESTROYED | CUDA_ERROR_ASSERT |
            CUDA_ERROR_HARDWARE_STACK_ERROR | CUDA_ERROR_ILLEGAL_INSTRUCTION |
            CUDA_ERROR_MISALIGNED_ADDRESS | CUDA_ERROR_INVALID_ADDRESS_SPACE |
            CUDA_ERROR_INVALID_PC | CUDA_ERROR_LAUNCH_FAILED | CUDA_ERROR_NVLINK_UNCORRECTABLE)
    })
}

/// Check the complete model path before opening CUDA or allocating model buffers.
#[cfg(test)]
fn check_model(m: &Model<'_>, ctx: usize, chunk: usize) -> anyhow::Result<usize> {
    check_model_profile(m, ctx, chunk, false, false)
}

pub(super) fn check_model_profile(m: &Model<'_>, ctx: usize, chunk: usize, validate: bool, allow_ptq: bool) -> anyhow::Result<usize> {
    ensure!((4..=PASCAL_MAX_CONTEXT).contains(&ctx)
        && (4..=PASCAL_MAX_CHUNK.min(ctx)).contains(&chunk) && chunk.is_multiple_of(4),
        "experimental Pascal CUDA requires context in 4..={PASCAL_MAX_CONTEXT} and a chunk divisible by 4 in 4..=min({PASCAL_MAX_CHUNK}, context)");
    let c = &m.cfg;
    let g = m.w.g;
    ensure!(!c.is_moe() && c.n_expert_used == 0 && c.n_ff_exp == 0 && c.n_ff_shexp == 0,
        "MoE is unsupported on experimental Pascal CUDA");
    ensure!(c.hc_n == 0 && c.mhc_streams == 0 && c.n_embd_ple == 0
        && c.idx_top_k == 0 && !c.attn_sinks && c.n_swa == 0 && !c.swa.iter().any(|&s| s)
        && c.n_nextn == 0 && c.eagle3.is_none() && c.dflash.is_none() && m.draft_model.is_none() && m.loras.is_empty()
        && m.w.aux_g.is_none() && m.w.built.is_empty(),
        "experimental Pascal CUDA does not support attention extensions, adapters or drafts");
    check_pascal_model_attention(c.n_head, c.n_head_kv, c.head_dim, validate)?;
    if let Some(value_dim) = g.meta.get(&format!("{}.attention.value_length", c.arch)) {
        ensure!(value_dim.as_u64() == Some(c.head_dim as u64),
            "experimental Pascal CUDA requires equal key and value head widths");
    }
    ensure!(c.q_gate && c.rope_layer.iter().all(|&r| r) && c.n_rot > 0
        && c.n_rot <= c.head_dim && c.n_rot.is_multiple_of(2)
        && c.rope_base.is_finite() && c.rope_base > 0.0,
        "experimental Pascal CUDA requires gated attention and valid text RoPE on every attention layer");
    ensure!(!g.moe.prefill_cpu && g.moe.cpu_frac.is_none() && g.moe.host_share == 0
        && !g.moe.no_fused && !c.phys_layer.iter().copied().any(crate::host_attn::on_host)
        && std::env::var_os("STRATA_SPEC_SNAP").is_none()
        && ["STRATA_KV_GROW_MOE", "STRATA_KV_WINDOW"].into_iter()
            .all(|key| !std::env::var_os(key).is_some_and(|v| v != "0")),
        "experimental Pascal CUDA does not support CPU experts, host/growing/windowed KV or speculative snapshots");

    check_dense_model(m, validate)?;
    check_dense_inventory(m, allow_ptq)
}

fn check_dense_model(m: &Model<'_>, validate: bool) -> anyhow::Result<()> {
    let c = &m.cfg;
    let g = m.w.g;
    ensure!(c.arch == "qwen35", "experimental Pascal CUDA supports the dense qwen35 execution path");
    ensure!(c.layers.len() == c.n_layer && c.layers.contains(&LayerKind::Attn)
        && c.phys_layer.iter().copied().eq(0..c.n_layer),
        "experimental Pascal CUDA requires a non-looped dense model with attention layers");
    ensure!(c.eps.is_finite() && c.eps > 0.0, "invalid Pascal RMSNorm epsilon");

    let ssm = (c.ssm_n_group, c.ssm_dt_rank, c.ssm_d_state, c.ssm_d_inner, c.ssm_conv);
    let default_ssm = ssm == (16, 16, 128, 2048, 4);
    let validated_ssm = validate
        && c.ssm_n_group > 0
        && c.ssm_dt_rank > 0
        && c.ssm_dt_rank <= u16::MAX as usize
        && c.ssm_dt_rank.is_multiple_of(c.ssm_n_group)
        && c.ssm_d_state == 128
        && c.ssm_d_inner == c.ssm_dt_rank.checked_mul(c.ssm_d_state).unwrap_or(0)
        && c.ssm_conv == 4;
    ensure!(((default_ssm || validated_ssm) && !c.k_interleave)
        || (ssm == (0, 0, 0, 0, 0) && !c.layers.contains(&LayerKind::Delta)),
        "unvalidated Pascal DeltaNet geometry or convolution");
    let version = g.meta.get("prism.hadamard.version").and_then(|v| v.as_u64());
    let separate_head = g.tensors.contains_key("output.weight");
    ensure!(c.hadamard.as_ref().is_some_and(|h| h.dense &&
            ((version == Some(2) && h.block == 512 && !separate_head) ||
                (validate && matches!(version, Some(1 | 2)) && (2..=4096).contains(&h.block))))
        && g.meta.get("prism.hadamard.sign_mode").and_then(|v| v.as_str()) == Some("explicit"),
        "unvalidated Pascal dense Hadamard layout or output head");
    for width in super::check_gpu_dense_hadamard_widths(c)? {
        // These widths feed both Hadamard and the Q2_0 GEMV/GEMM paths.
        ensure!(width > 0 && width.is_multiple_of(GgmlType::Q2_0.block_elems()),
            "Pascal dense projection width {width} must be aligned to Q2_0 blocks");
        check_pascal_q2_width(width)?;
    }
    ensure!(c.n_vocab > 0 && c.n_vocab <= i32::MAX as usize / PASCAL_MAX_CHUNK,
        "Pascal vocabulary exceeds the CUDA logits buffer indexing range");

    Ok(())
}

pub(super) fn check_streaming(m: &Model<'_>, resident: usize) -> anyhow::Result<()> {
    ensure!(resident <= m.cfg.n_layer, "Pascal resident layer count {resident} exceeds {}", m.cfg.n_layer);
    Ok(())
}

pub(super) struct Budget {
    resident_weights: usize,
    lm_head: usize,
    staging: usize,
    pub(super) compressed_staging: usize,
    packed_host: usize,
    mapped_host: usize,
    host_scratch: usize,
    kv: usize,
    recurrent: usize,
    scratch: usize,
    margin: usize,
}

impl Budget {
    pub(super) fn host_bytes(&self) -> anyhow::Result<usize> {
        [self.packed_host, crate::cuda::PASCAL_PINNED_BYTES, self.host_scratch, self.recurrent, self.recurrent]
            .into_iter().try_fold(0usize, |n, bytes|
                n.checked_add(bytes).context("Pascal host budget exceeds the byte range"))
    }

    pub(super) fn runtime_reserve(&self) -> anyhow::Result<usize> {
        self.margin.checked_add(self.recurrent)
            .and_then(|n| n.checked_add(crate::cuda::PASCAL_RUNTIME_BYTES))
            .context("Pascal runtime reserve exceeds the byte range")
    }

    pub(super) fn required(&self) -> anyhow::Result<usize> {
        [self.resident_weights, self.lm_head, self.staging, self.compressed_staging, self.kv, self.recurrent, self.scratch]
            .into_iter().try_fold(self.runtime_reserve()?, |n, bytes|
                n.checked_add(bytes).context("Pascal VRAM budget exceeds the byte range"))
    }

    pub(super) fn log(&self, free: usize, total: usize) {
        crate::say!(
            "Pascal budget (bytes): resident weights/norm {}, LM head {}, compute staging {}, compressed staging {}, KV {}, recurrent {} + {} saved, model scratch {}, CUDA runtime reserve {}, margin {}; free {} / {} after CUDA init",
            self.resident_weights, self.lm_head, self.staging, self.compressed_staging, self.kv, self.recurrent, self.recurrent,
            self.scratch, crate::cuda::PASCAL_RUNTIME_BYTES, self.margin, free, total);
        crate::say!(
            "Pascal host budget (bytes): packed weights {}, CUDA pinned ring {}, activation I/O {}, system-state reserve 2 x {}, file-backed GGUF {}; excludes allocator and tokenizer overhead",
            self.packed_host, crate::cuda::PASCAL_PINNED_BYTES, self.host_scratch, self.recurrent, self.mapped_host);
    }
}

pub(super) fn budget(m: &Model<'_>, ctx: usize, chunk: usize, resident: usize, margin: usize, allow_ptq: bool) -> anyhow::Result<Budget> {
    use super::{stream_layer_layout, weight_layout};
    let c = &m.cfg;
    let (embedding_src, embedding) = weight_layout(m.w.get("token_embd.weight")?, allow_ptq)?;
    let separate_head = m.w.g.tensors.contains_key("output.weight");
    let (head_src, head) = if separate_head {
        weight_layout(m.w.get("output.weight")?, allow_ptq)?
    } else {
        (embedding_src, embedding)
    };
    let (_, norm) = weight_layout(m.w.get("output_norm.weight")?, allow_ptq)?;
    let mut resident_weights = norm.bytes;
    let mut compressed_staging = 0;
    let mut track_ptq = |source: super::WeightLayout| {
        if source.ty == GgmlType::PTQ1_0 {
            compressed_staging = compressed_staging.max(source.bytes);
        }
    };
    track_ptq(embedding_src);
    track_ptq(head_src);
    if separate_head && embedding_src.ty == GgmlType::PTQ1_0 {
        resident_weights = resident_weights.checked_add(embedding.bytes).context("Pascal embedding budget overflow")?;
    }
    let (mut staging, mut packed_host) = (0, 0usize);
    for il in 0..c.n_layer {
        let (specs, source_bytes, compute_bytes) = stream_layer_layout(m, il, allow_ptq)?;
        for spec in specs {
            track_ptq(spec.source);
            if il < resident {
                resident_weights = resident_weights.checked_add(spec.compute.bytes)
                    .context("Pascal resident weight budget overflow")?;
            }
        }
        if il >= resident {
            packed_host = packed_host.checked_add(source_bytes).context("Pascal host weight budget overflow")?;
            staging = staging.max(compute_bytes);
        }
    }
    let ke = c.n_expert_used.max(1);
    let tmax = crate::cpu_worker::TMAX;
    let decode_bytes: usize = super::decode_sizes(c, ke).into_iter()
        .map(|(_, width)| (size_of::<f32>() * width * tmax).max(1)).sum();
    let sign_elements: usize = super::check_gpu_dense_hadamard_widths(c)?.into_iter().sum();
    let perm_elements = c.hadamard.as_ref().unwrap()
        .ssm_out_perm_len(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank).unwrap_or(0);
    // decode_sizes includes hr. The remaining buffers are x, logits, IDs, slots,
    // amax, step, rope and the eight-word mRoPE descriptor.
    let scratch = decode_bytes + 4 * (tmax * (c.n_embd + c.n_vocab + 2 * ke + 5)
        + sign_elements + perm_elements + 8) + super::prefill::Scratch::bytes_for(m, chunk);
    let embedding_row = if embedding_src.ty == GgmlType::PTQ1_0 {
        c.n_embd.checked_mul(size_of::<f32>()).context("Pascal embedding scratch overflow")?
    } else { 0 };
    let scratch = scratch.checked_add(embedding_row).context("Pascal scratch budget overflow")?;
    Ok(Budget {
        resident_weights, lm_head: head.bytes, staging, compressed_staging, packed_host, mapped_host: m.w.g.mapped_len(),
        host_scratch: 4 * (chunk * c.n_embd + c.n_vocab + c.n_embd + c.n_ff),
        kv: kv_bytes(m, ctx), recurrent: recurrent_bytes(m), scratch, margin,
    })
}

/// FP16 K/V cache bytes required by the attention layers for `ctx` tokens.
pub(super) fn kv_bytes(m: &Model<'_>, ctx: usize) -> usize {
    let attn_layers = m.cfg.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
    attn_layers.saturating_mul(2 * m.cfg.n_head_kv * m.cfg.head_dim * std::mem::size_of::<u16>() * ctx)
}

/// Check the decode slab before its addresses are passed to the CUDA ABI.
pub(super) fn check_decode_buffers(model: &GpuModel<'_>) -> anyhow::Result<()> {
    let c = &model.m.cfg;
    let partials = pascal_decode_partials(c.n_head, c.n_head_kv, c.head_dim)? as usize;
    let (q, kv) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    for (name, elements) in [
        ("q", q), ("qg", 2 * q), ("att", q), ("attp", partials),
        ("kraw", kv), ("k", kv), ("v", kv),
    ] {
        ensure!(model.bufs.get(name).is_some_and(|buf| buf.len() >= elements * size_of::<f32>()),
            "Pascal decode scratch buffer {name} is too small for {elements} elements");
    }
    ensure!(model.step_buf.len() >= 2 * size_of::<i32>(), "Pascal decode requires a two-int step buffer");
    Ok(())
}

/// Verify that free VRAM stays at or above `required_free` bytes.
pub(super) fn check_vram_budget(free: usize, total: usize, required_free: usize, ctx: usize, phase: &str) -> anyhow::Result<()> {
    ensure!(free >= required_free,
        "Pascal VRAM budget exceeded ({phase}, ctx {ctx}): {} MiB free < {} MiB required (total {} MiB)",
        free >> 20, required_free >> 20, total >> 20);
    Ok(())
}

fn check_kv_end(pos: usize, tokens: usize, ctx: usize, dropped: usize) -> anyhow::Result<usize> {
    let end = pos.checked_add(tokens).context("Pascal KV position overflow")?;
    ensure!(tokens > 0 && end <= ctx && dropped == 0,
        "Pascal requires a nonempty, linear KV range within the context");
    Ok(end)
}

/// Validate the whole range before the first layer can write K/V or update recurrent state.
pub(super) fn check_kv(model: &GpuModel<'_>, tokens: usize) -> anyhow::Result<()> {
    let dropped = model.kv_drop.get(model.cur).copied().unwrap_or(0);
    let end = check_kv_end(model.pos, tokens, model.ctx, dropped)?;
    let bytes = end * model.m.cfg.n_head_kv * model.m.cfg.head_dim * std::mem::size_of::<u16>();
    for layer in &model.layers {
        if let Mixer::Attn { kc, vc, .. } = &layer.mixer {
            ensure!(kc[model.cur].len() >= bytes && vc[model.cur].len() >= bytes,
                "Pascal KV allocation too small for positions {}..{end}", model.pos);
        }
    }
    Ok(())
}

pub(super) fn recurrent_bytes(m: &Model<'_>) -> usize {
    let c = &m.cfg;
    let layers = c.layers.iter().filter(|&&k| k == LayerKind::Delta).count();
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let fifo = c.ssm_conv.saturating_sub(1) * channels;
    let state = c.ssm_d_inner * c.ssm_d_state;
    layers.saturating_mul((fifo + state) * std::mem::size_of::<f32>())
}

/// Match each tensor consumed by the dense forward. Unknown tensors can select unvalidated paths.
fn check_dense_inventory(m: &Model<'_>, allow_ptq: bool) -> anyhow::Result<usize> {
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
        let source_ty = GgmlType::from_u32(t.ty)?;
        ensure!(allow_ptq || source_ty != GgmlType::PTQ1_0,
            "Pascal tensor {name}: PTQ1_0 requires --pascal-ptq-unpack");
        ensure!((source_ty == ty || (allow_ptq && ty == GgmlType::Q2_0 && source_ty == GgmlType::PTQ1_0))
            && t.dims == dims && t.file == 0,
            "Pascal tensor {name}: expected {}, dimensions {dims:?}, file 0", ty.name());
        let (source, compute) = super::weight_layout(m.w.get(name)?, allow_ptq)
            .with_context(|| format!("Pascal tensor {name}"))?;
        ensure!(compute.ty == ty, "Pascal tensor {name}: invalid compute type {}", compute.ty.name());
        bytes = bytes.checked_add(source.bytes).context("Pascal weight byte count overflow")?;
        consumed += 1;
        Ok(())
    };
    use GgmlType::{F32, Q2_0};
    check("token_embd.weight", Q2_0, &[embed, c.n_vocab as u64])?;
    check("output_norm.weight", F32, &[embed])?;
    if g.tensors.contains_key("output.weight") {
        check("output.weight", Q2_0, &[embed, c.n_vocab as u64])?;
    }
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

#[cfg(test)]
mod tests {
    use super::{check_model, GgmlType, Model};
    use super::super::{GpuModel, Mixer};
    use anyhow::{Context, ensure};
    use crate::backend::Backend;
    use crate::model::{LayerState, State};
    use half::f16;
    use std::io::Write;
    use std::time::Instant;

    fn compare(label: &str, got: &[f32], reference: &[f32], rel_limit: f64, abs_limit: f64) -> anyhow::Result<()> {
        ensure!(got.len() == reference.len() && !got.is_empty(), "{label}: mismatched lengths");
        let (mut sq, mut norm, mut abs) = (0.0, 0.0, 0.0_f64);
        for (&a, &b) in got.iter().zip(reference) {
            ensure!(a.is_finite() && b.is_finite(), "{label}: non-finite value");
            let (a, b) = (f64::from(a), f64::from(b));
            sq += (a - b).powi(2);
            norm += b * b;
            abs = abs.max((a - b).abs());
        }
        let rel = (sq / norm.max(1e-30)).sqrt();
        eprintln!("{label}: relative L2 {rel:.6e}, max abs {abs:.6e}");
        ensure!(rel <= rel_limit && abs <= abs_limit, "{label}: exceeds {rel_limit} relative L2 or {abs_limit} max abs");
        Ok(())
    }

    // Read the GGUF bytes directly so the reference doesn't share the engine's Q2_0 unpacker.
    fn q2_dot(row: &[u8], x: &[f32], round_weight: fn(f32) -> f32) -> f32 {
        row.chunks_exact(18).zip(x.chunks_exact(64)).map(|(block, x)| {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
            x.iter().enumerate().map(|(i, &a)| {
                let code = (block[2 + i / 4] >> (2 * (i % 4))) & 3;
                f64::from(a) * f64::from(round_weight((f32::from(code) - 1.0) * d))
            }).sum::<f64>()
        }).sum::<f64>() as f32
    }

    fn check_q2(model: &Model<'_>, g: &dyn Backend) -> anyhow::Result<()> {
        let had = model.cfg.hadamard.as_ref().unwrap();
        for name in ["blk.0.attn_qkv.weight", "blk.0.ffn_down.weight"] {
            let tensor = model.w.get(name)?;
            let w = g.upload(&tensor)?;
            let n = tensor.cols;
            let input: Vec<f32> = (0..2 * n).map(|i| ((i * 17 % 251) as f32 - 125.0) / 125.0).collect();
            let mut rotated = input.clone();
            for row in rotated.chunks_exact_mut(n) { had.rotate(row); }
            let x = g.zeros::<f32>(2 * n)?;
            g.put(&input, &x, 0)?;
            let sign = g.zeros::<f32>(n)?;
            g.put(had.signs(n), &sign, 0)?;
            g.hadamard(x.addr(), 0, sign.addr(), 0, x.addr(), n, 512, 2)?;
            let device_rotated = g.get::<f32>(&x, 0, 2 * n)?;
            compare(name, &device_rotated, &rotated, 1e-6, 1e-5)?;
            let expected = |x: &[f32], round_weight: fn(f32) -> f32| -> Vec<f32> {
                x.chunks_exact(n).flat_map(|row|
                    tensor.data.chunks_exact(tensor.row_bytes()).map(move |w| q2_dot(w, row, round_weight)))
                    .collect()
            };
            let out = g.zeros::<f32>(2 * w.rows + 1)?;
            let sentinel = vec![f32::NAN; 2 * w.rows + 1];
            let xq = g.zeros::<u8>(n * 9 / 8)?;
            // Same Q8-per-32 operand rounding used by the existing RS03 GEMV reference.
            let quantized: Vec<f32> = device_rotated[..n].chunks_exact(32).flat_map(|block| {
                let max = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                let inv = if max == 0.0 { 0.0 } else { 127.0 / max };
                block.iter().map(move |v| (v * inv).round_ties_even() * (max / 127.0))
            }).collect();
            let gemv = expected(&quantized, |v| v);
            g.put(&sentinel, &out, 0)?;
            g.quant_xq(x.addr(), n, n, 1, xq.addr())?;
            g.gemvq(&w, x.addr(), n, xq.addr(), out.addr(), w.rows, 1)?;
            let got = g.get::<f32>(&out, 0, sentinel.len())?;
            compare(&format!("{name} DP4A GEMV"), &got[..w.rows], &gemv, 1e-4, 1e-4)?;
            ensure!(got[w.rows..].iter().all(|v| v.to_bits() == f32::NAN.to_bits()), "{name}: GEMV output overrun");

            let half = |v| f16::from_f32(v).to_f32();
            let rounded: Vec<f32> = device_rotated.into_iter().map(half).collect();
            let fma = expected(&rounded, half);
            g.put(&sentinel, &out, 0)?;
            g.gemm_dense(&w, 2, x.addr(), n, out.addr(), w.rows, 0)?;
            let got = g.get::<f32>(&out, 0, sentinel.len())?;
            compare(&format!("{name} FP32 FMA GEMM"), &got[..2 * w.rows], &fma, 1e-4, 1e-4)?;
            ensure!(got[2 * w.rows].to_bits() == f32::NAN.to_bits(), "{name}: GEMM output overrun");
        }
        Ok(())
    }

    fn check_recurrent(gpu: &GpuModel<'_>, state: &State, saved: bool) -> anyhow::Result<()> {
        ensure!(gpu.layers.len() == state.layers.len(), "CPU and CUDA layer counts differ");
        let mut copies = gpu.saved.iter();
        let phase = if saved { "prefill" } else { "decode" };
        for (il, (layer, reference)) in gpu.layers.iter().zip(&state.layers).enumerate() {
            match (&layer.mixer, reference) {
                (Mixer::Delta { conv, s, .. }, LayerState::Recurrent { conv: rc, s: rs }) => {
                    let (conv, state) = if saved {
                        let (conv, state) = copies.next().context("missing saved recurrent layer")?;
                        (conv, state)
                    } else { (&conv[0], &s[0]) };
                    compare(&format!("{phase} layer {il} conv FIFO"), &gpu.gpu.get::<f32>(conv, 0, rc.len())?, rc, 0.08, 0.8)?;
                    compare(&format!("{phase} layer {il} DeltaNet state"), &gpu.gpu.get::<f32>(state, 0, rs.len())?, rs, 0.10, 0.3)?;
                }
                (Mixer::Attn { .. }, LayerState::Attn { .. }) => {}
                _ => anyhow::bail!("CPU and CUDA disagree on layer {il}"),
            }
        }
        ensure!(!saved || copies.next().is_none(), "unexpected extra saved recurrent layers");
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact RS05-A GGUF, SM 6.1, and the Lenovo CUDA environment"]
    fn rs05_b_bonsai_cuda() -> anyhow::Result<()> {
        let path = std::env::var("RS05_B_GGUF").context("set RS05_B_GGUF to the verified RS05-A model")?;
        let output = std::env::var("RS05_B_LOGITS").context("set RS05_B_LOGITS to a new output file")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        assert!(check_model(&model, 4097, 32).is_err());
        assert!(check_model(&model, 256, 33).is_err());
        assert!(check_model(&model, 256, 17).is_err());
        let mut gpu = GpuModel::load_pascal(&model, 0, 256, 32, 256 << 20)?;
        let memory = |gpu: &GpuModel<'_>, phase| -> anyhow::Result<()> {
            gpu.gpu.sync()?;
            let (free, total) = gpu.gpu.mem_info()?;
            eprintln!("{phase}: device used {} B, free {free} B, total {total} B", total - free);
            Ok(())
        };
        memory(&gpu, "loaded")?;
        let prompt: Vec<u32> = (33..=97).collect(); // 32 + 32 + 1, with a nonzero-prefix tail.
        let decode = [100, 101, 102, 103];
        let start = Instant::now();
        let prefill = gpu.prefill(&prompt)?;
        eprintln!("prefill 65 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "prefill")?;
        gpu.save_state()?;
        memory(&gpu, "saved recurrent state")?;

        let start = Instant::now();
        let mut logits = vec![prefill];
        for token in decode { logits.push(gpu.step(token)?); }
        eprintln!("decode 4 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "decode")?;

        let mut file = std::io::BufWriter::new(std::fs::File::create_new(output)?);
        for row in &logits {
            for &value in row { file.write_all(&value.to_le_bytes())?; }
        }
        file.flush()?;

        // The CPU implementation uses scalar FP32 projections and FP32 K/V. Expect drift from CUDA's
        // Q8 activations in decode and its FP16 K/V storage. The separate llama.cpp run matches FP16 K/V.
        let mut state = State::new(&model.cfg);
        for &token in &prompt[..prompt.len() - 1] { model.step(&mut state, token); }
        let reference = model.step(&mut state, prompt[prompt.len() - 1]);
        compare("prefill logits vs CPU", &logits[0], &reference, 0.05, 1.0)?;
        check_recurrent(&gpu, &state, true)?;
        for (i, token) in decode.into_iter().enumerate() {
            let reference = model.step(&mut state, token);
            compare(&format!("decode row {i} vs CPU"), &logits[i + 1], &reference, 0.05, 1.0)?;
        }
        check_recurrent(&gpu, &state, false)?;
        gpu.restore_state()?;
        compare("restore and replay first decode", &gpu.step(decode[0])?, &logits[1], 1e-6, 1e-5)?;

        gpu.reset()?;
        gpu.prefill(&prompt[..17])?;
        let split = gpu.prefill(&prompt[17..])?;
        compare("alternate prefill boundaries", &split, &logits[0], 1e-4, 0.002)?;
        compare("alternate boundaries then decode", &gpu.step(decode[0])?, &logits[1], 0.005, 0.1)?;
        check_q2(&model, &*gpu.gpu)?;

        Ok(())
    }

    #[derive(Clone)]
    struct SyntheticOpts<'a> {
        arch: &'a str,
        name: &'a str,
        extra_note: Option<&'a str>,
        layers: u32,
        attention_only: bool,
        ssm_value_heads: u32,
        hadamard_block: u32,
        embed: u32,
        ff: u32,
        vocab: u32,
        head_dim: u32,
        value_dim: Option<u32>,
        skip_tensor: Option<&'a str>,
        bad_shape_tensor: Option<&'a str>,
        bad_type_tensor: Option<&'a str>,
        ptq_tensors: &'a [&'a str],
        ptq_all: bool,
        heads: Option<(u32, u32)>,
        separate_head: bool,
        populate: bool,
    }

    impl<'a> Default for SyntheticOpts<'a> {
        fn default() -> Self {
            Self {
                arch: "qwen35",
                name: "Ternary-Bonsai-2-2B",
                extra_note: None,
                layers: 24,
                attention_only: false,
                ssm_value_heads: 16,
                hadamard_block: 512,
                embed: 2048,
                ff: 6144,
                vocab: 248320,
                head_dim: 256,
                value_dim: None,
                skip_tensor: None,
                bad_shape_tensor: None,
                bad_type_tensor: None,
                ptq_tensors: &[],
                ptq_all: false,
                heads: None,
                separate_head: false,
                populate: false,
            }
        }
    }

    fn write_synthetic_bonsai_gguf(path: &std::path::Path, opts: &SyntheticOpts<'_>) -> anyhow::Result<()> {
        fn push_str(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            push_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool) {
            push_str(b, k);
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(u8::from(v));
        }
        fn kv_arr_u32(b: &mut Vec<u8>, k: &str, vals: &[u32]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        }
        fn kv_arr_i32(b: &mut Vec<u8>, k: &str, vals: &[i32]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        }
        fn kv_arr_str(b: &mut Vec<u8>, k: &str, vals: &[&str]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { push_str(b, v); }
        }

        let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
        let mut push_t = |name: String, dims: &[u64], ty: u32| {
            if opts.skip_tensor == Some(name.as_str()) { return; }
            let dims = if opts.bad_shape_tensor == Some(name.as_str()) { vec![1024] } else { dims.to_vec() };
            let ty = if opts.bad_type_tensor == Some(name.as_str()) { if ty == 0 { 42 } else { 0 } } else { ty };
            let ty = if (opts.ptq_all && ty == 42) || opts.ptq_tensors.contains(&name.as_str()) { 143 } else { ty };
            tensors.push((name, dims, ty));
        };
        let (embed, ff, hd) = (u64::from(opts.embed), u64::from(opts.ff), u64::from(opts.head_dim));
        let (heads, kv_heads) = opts.heads.unwrap_or_else(|| if opts.separate_head { (16, 4) } else { (8, 2) });
        let (q, kv) = (u64::from(heads) * hd, u64::from(kv_heads) * hd);
        let nv = u64::from(opts.ssm_value_heads);
        let inner = nv * 128;
        let channels = inner + 2 * 16 * 128;
        push_t("token_embd.weight".into(), &[embed, u64::from(opts.vocab)], 42);
        push_t("output_norm.weight".into(), &[embed], 0);
        let mut rotated = Vec::new();
        if opts.separate_head {
            push_t("output.weight".into(), &[embed, u64::from(opts.vocab)], 42);
            rotated.push("output.weight".to_string());
        }
        for il in 0..opts.layers {
            for (name, dims) in [
                ("ffn_gate.weight", [embed, ff]),
                ("ffn_up.weight", [embed, ff]),
                ("ffn_down.weight", [ff, embed]),
            ] {
                let full = format!("blk.{il}.{name}");
                rotated.push(full.clone());
                push_t(full, &dims, 42);
            }
            for name in ["attn_norm.weight", "post_attention_norm.weight"] {
                push_t(format!("blk.{il}.{name}"), &[embed], 0);
            }
            if opts.attention_only || il % 4 == 3 {
                for (name, dims) in [
                    ("attn_q.weight", [embed, 2 * q]), ("attn_k.weight", [embed, kv]),
                    ("attn_v.weight", [embed, kv]), ("attn_output.weight", [q, embed]),
                ] {
                    let full = format!("blk.{il}.{name}");
                    rotated.push(full.clone());
                    push_t(full, &dims, 42);
                }
                for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                    push_t(format!("blk.{il}.{name}"), &[hd], 0);
                }
            } else {
                for (name, dims) in [
                    ("attn_qkv.weight", [embed, channels]), ("attn_gate.weight", [embed, inner]),
                    ("ssm_out.weight", [inner, embed]),
                ] {
                    let full = format!("blk.{il}.{name}");
                    rotated.push(full.clone());
                    push_t(full, &dims, 42);
                }
                for name in ["ssm_alpha.weight", "ssm_beta.weight"] {
                    push_t(format!("blk.{il}.{name}"), &[embed, nv], 0);
                }
                for name in ["ssm_a", "ssm_dt.bias"] {
                    push_t(format!("blk.{il}.{name}"), &[nv], 0);
                }
                push_t(format!("blk.{il}.ssm_norm.weight"), &[128], 0);
                push_t(format!("blk.{il}.ssm_conv1d.weight"), &[4, channels], 0);
            }
        }

        let arch = opts.arch;
        let rot_refs: Vec<&str> = rotated.iter().map(String::as_str).collect();
        let mut widths = vec![opts.embed, opts.ff, q as u32, inner as u32];
        widths.sort_unstable();
        widths.dedup();
        let sign_vals: Vec<i32> = widths.iter().enumerate().flat_map(|(slot, &width)|
            (0..width as usize).map(move |i| if i % (slot + 2) == 0 { -1 } else { 1 })).collect();
        let mut kvs = Vec::new();
        let mut nkv = 0u64;
        macro_rules! add_kv {
            ($f:ident, $k:expr, $v:expr) => {{ $f(&mut kvs, $k, $v); nkv += 1; }};
        }
        add_kv!(kv_str, "general.architecture", arch);
        add_kv!(kv_str, "general.name", opts.name);
        if let Some(note) = opts.extra_note {
            add_kv!(kv_str, "general.description", note);
        }
        add_kv!(kv_u32, &format!("{arch}.block_count"), opts.layers);
        add_kv!(kv_u32, &format!("{arch}.embedding_length"), opts.embed);
        add_kv!(kv_u32, &format!("{arch}.feed_forward_length"), opts.ff);
        add_kv!(kv_u32, &format!("{arch}.attention.head_count"), heads);
        add_kv!(kv_u32, &format!("{arch}.attention.head_count_kv"), kv_heads);
        add_kv!(kv_u32, &format!("{arch}.attention.key_length"), opts.head_dim);
        if let Some(value_dim) = opts.value_dim {
            add_kv!(kv_u32, &format!("{arch}.attention.value_length"), value_dim);
        }
        add_kv!(kv_u32, &format!("{arch}.rope.dimension_count"), 64);
        add_kv!(kv_f32, &format!("{arch}.rope.freq_base"), 10_000_000.0);
        add_kv!(kv_f32, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        add_kv!(kv_arr_u32, &format!("{arch}.rope.dimension_sections"), &[11, 11, 10, 0]);
        if opts.attention_only {
            add_kv!(kv_u32, &format!("{arch}.full_attention_interval"), 1);
        } else {
            add_kv!(kv_u32, &format!("{arch}.ssm.group_count"), 16);
            add_kv!(kv_u32, &format!("{arch}.ssm.time_step_rank"), opts.ssm_value_heads);
            add_kv!(kv_u32, &format!("{arch}.ssm.state_size"), 128);
            add_kv!(kv_u32, &format!("{arch}.ssm.inner_size"), inner as u32);
            add_kv!(kv_u32, &format!("{arch}.ssm.conv_kernel"), 4);
        }
        add_kv!(kv_u32, "prism.hadamard.version", if opts.separate_head { 1 } else { 2 });
        add_kv!(kv_bool, "prism.hadamard.tied_output", !opts.separate_head);
        add_kv!(kv_str, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        add_kv!(kv_str, "prism.hadamard.axis", "input-last-dimension");
        add_kv!(kv_u32, "prism.hadamard.block_size", opts.hadamard_block);
        if opts.ssm_value_heads > 16 {
            add_kv!(kv_bool, "prism.hadamard.gdn_v_grouped", true);
        }
        add_kv!(kv_arr_str, "prism.hadamard.inverse_weight_names", &["token_embd.weight"]);
        add_kv!(kv_arr_str, "prism.hadamard.weight_names", &rot_refs);
        add_kv!(kv_str, "prism.hadamard.sign_mode", "explicit");
        add_kv!(kv_arr_u32, "prism.hadamard.sign_widths", &widths);
        add_kv!(kv_arr_i32, "prism.hadamard.sign_values", &sign_vals);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&nkv.to_le_bytes());
        buf.extend_from_slice(&kvs);
        let sizes: Vec<usize> = tensors.iter().map(|(_, dims, ty)| {
            GgmlType::from_u32(*ty).unwrap().row_bytes(dims[0]) * dims[1..].iter().product::<u64>() as usize
        }).collect();
        let mut offset = 0;
        for ((name, dims, ty), &size) in tensors.iter().zip(&sizes) {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            if opts.populate { offset += size.next_multiple_of(32); }
        }
        let data_offset = buf.len().next_multiple_of(32);
        buf.resize(data_offset, 0);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(&buf)?;
        if opts.populate {
            for (i, ((_, _, ty), &size)) in tensors.iter().zip(&sizes).enumerate() {
                let mut data = vec![0; size.next_multiple_of(32)];
                match ty {
                    0 => {
                        for x in data[..size].chunks_exact_mut(4) {
                            x.copy_from_slice(&1f32.to_le_bytes());
                        }
                    }
                    42 | 143 => {
                        let scale = f16::from_f32(1.0 / 128.0).to_le_bytes();
                        for (b, block) in data[..size].chunks_exact_mut(if *ty == 143 { 28 } else { 36 }).enumerate() {
                            let code = (i + b + b / 11) % 3;
                            if *ty == 143 {
                                block[..24].fill([0, 128, 255][code]);
                                block[24..26].fill([0, 127, 253][code]);
                                block[26..28].copy_from_slice(&scale);
                            } else {
                                for q2 in block.chunks_exact_mut(18) {
                                    q2[..2].copy_from_slice(&scale);
                                    q2[2..].fill(code as u8 * 0x55);
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                f.write_all(&data)?;
            }
            f.flush()?;
        } else {
            // Metadata fixtures share sparse backing.
            f.flush()?;
            f.get_ref().set_len((data_offset + sizes.into_iter().max().unwrap()) as u64)?;
        }
        Ok(())
    }

    #[test]
    fn rs06_a_allows_compatible_profile_with_other_name_and_size() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_a_ok_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("renamed-bonsai.gguf");
        let opts = SyntheticOpts {
            name: "Renamed-Custom-Bonsai",
            extra_note: Some("harmless metadata changing file size"),
            ..Default::default()
        };
        write_synthetic_bonsai_gguf(&path, &opts)?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        check_model(&model, 256, 32)?;
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs06_a_rejects_incompatible_arch_geometry_and_tensors() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_a_err_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let cases = [
            ("bad_arch.gguf", SyntheticOpts { arch: "qwen3", ..Default::default() }),
            ("bad_geom.gguf", SyntheticOpts { head_dim: 128, ..Default::default() }),
            ("missing_tensor.gguf", SyntheticOpts { skip_tensor: Some("blk.0.attn_norm.weight"), ..Default::default() }),
            ("bad_shape.gguf", SyntheticOpts { bad_shape_tensor: Some("blk.0.attn_norm.weight"), ..Default::default() }),
            ("bad_type.gguf", SyntheticOpts { bad_type_tensor: Some("blk.3.attn_q.weight"), ..Default::default() }),
        ];
        for (file, opts) in cases {
            let path = dir.join(file);
            write_synthetic_bonsai_gguf(&path, &opts)?;
            let gguf = crate::gguf::Gguf::open(&path)?;
            let model = Model::load(&gguf)?;
            assert!(check_model(&model, 256, 32).is_err(), "{file} should be rejected");
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs06_h_checks_model_capabilities_before_cuda() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_h_model_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts { value_dim: Some(256), ..Default::default() })?;
        {
            let gguf = crate::gguf::Gguf::open(&path)?;
            let mut model = Model::load(&gguf)?;
            check_model(&model, 4096, 32)?;
            for hd in [64, 128, 512] {
                model.cfg.head_dim = hd;
                let error = check_model(&model, 256, 32).unwrap_err().to_string();
                assert!(error.contains(if hd == 512 { "unsupported" } else { "model decode is unvalidated" }), "{error}");
            }
            model.cfg.head_dim = 256;
            for nkv in [0, 3, 9] {
                model.cfg.n_head_kv = nkv;
                assert!(check_model(&model, 256, 32).unwrap_err().to_string().contains("attention head counts"));
            }
            model.cfg.n_head = 16;
            model.cfg.n_head_kv = 4;
            let error = check_model(&model, 256, 32).unwrap_err().to_string();
            assert!(error.contains("Q/KV=16/4") && error.contains("model decode is unvalidated"), "{error}");
            model.cfg.n_head = 8;
            model.cfg.n_head_kv = 2;
            for n_rot in [0, 63, 258] {
                model.cfg.n_rot = n_rot;
                assert!(check_model(&model, 256, 32).unwrap_err().to_string().contains("text RoPE"));
            }
            model.cfg.n_rot = 64;
            model.cfg.q_gate = false;
            assert!(check_model(&model, 256, 32).is_err());
            model.cfg.q_gate = true;
            model.cfg.n_expert = 2;
            assert!(check_model(&model, 256, 32).unwrap_err().to_string().contains("MoE"));
        }

        write_synthetic_bonsai_gguf(&path, &SyntheticOpts { value_dim: Some(128), ..Default::default() })?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        assert!(check_model(&model, 256, 32).unwrap_err().to_string().contains("equal key and value"));
        drop(model);
        drop(gguf);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn rs06_h_allows_compatible_dense_geometry_with_different_model_dimensions() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_h_dense_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("compatible.gguf");
        let opts = SyntheticOpts {
            name: "Synthetic dense model", layers: 8, ff: 4096, vocab: 8192, ..Default::default()
        };
        write_synthetic_bonsai_gguf(&path, &opts)?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let mut model = Model::load(&gguf)?;
        let weights = check_model(&model, 512, 32)?;
        assert_eq!(weights, super::super::part_weight_bytes(&model, 0..8, true));
        assert_eq!(super::kv_bytes(&model, 512), 2 << 20);
        assert_eq!(super::recurrent_bytes(&model), 6 * (3 * 6144 + 2048 * 128) * 4);

        model.cfg.n_embd = 1536;
        assert!(check_model(&model, 512, 32).unwrap_err().to_string().contains("missing GPU Hadamard signs"));
        model.cfg.n_embd = 2048;
        assert!(super::check_pascal_q2_width(49_152).unwrap_err().to_string().contains("shared memory"));
        model.cfg.ssm_conv = 5;
        assert!(check_model(&model, 512, 32).unwrap_err().to_string().contains("DeltaNet"));
        drop(model);
        drop(gguf);
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts { attention_only: true, ..opts })?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        check_model(&model, 512, 32)?;
        assert_eq!(super::kv_bytes(&model, 512), 8 << 20);
        assert_eq!(super::recurrent_bytes(&model), 0);
        drop(model);
        drop(gguf);
        let mut gguf = crate::gguf::Gguf::open(&path)?;
        gguf.meta.insert("qwen35.attention.head_count".into(), crate::gguf::Value::U32(0));
        gguf.meta.remove("qwen35.attention.key_length");
        let err = Model::load(&gguf).err().expect("zero head count must fail");
        assert!(err.to_string().contains("attention.head_count must be positive"));
        drop(gguf);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn rs07_dense_hadamard_widths_and_residency() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("rs07-hadamard-{}.gguf", std::process::id()));
        for (embed, ff, nv, separate_head, expected, ptq) in [
            (2048, 6144, 16, false, &[2048, 6144][..], &[][..]),
            (4096, 12288, 32, true, &[4096, 12288][..], &[][..]),
            (2560, 9216, 32, true, &[2560, 4096, 9216][..], &["blk.0.ssm_out.weight", "blk.3.attn_output.weight"][..]),
            (2560, 9216, 16, true, &[2048, 2560, 4096, 9216][..], &[][..]),
        ] {
            let opts = SyntheticOpts {
                name: "Synthetic Dense Hadamard", layers: 4, vocab: 128, embed, ff,
                ssm_value_heads: nv, separate_head, ptq_tensors: ptq,
                hadamard_block: if embed == 4096 { 4096 } else { 512 }, ..Default::default()
            };
            write_synthetic_bonsai_gguf(&path, &opts)?;
            let gguf = crate::gguf::Gguf::open(&path)?;
            let mut model = Model::load(&gguf)?;
            let validate = separate_head;
            let allow_ptq = !ptq.is_empty();
            super::check_model_profile(&model, 256, 32, validate, allow_ptq)?;
            if validate { assert!(check_model(&model, 256, 32).is_err()); }
            if allow_ptq { assert!(super::check_model_profile(&model, 256, 32, validate, false).is_err()); }

            let c = &model.cfg;
            let had = c.hadamard.as_ref().unwrap();
            assert_eq!(super::super::check_gpu_dense_hadamard_widths(c)?, expected);
            for (slot, &width) in expected.iter().enumerate() {
                let signs = had.signs_for_width(width).unwrap();
                assert_eq!(signs.len(), width);
                assert_eq!(signs[slot + 1], 1.0);
                assert_eq!(signs[slot + 2], -1.0);
            }
            let pm = had.ssm_out_perm(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank);
            if nv == 32 {
                let p = pm.as_ref().unwrap();
                assert_eq!((p.len(), p[128], p[256]), (4096, 2048, 128));
            } else {
                assert!(pm.is_none());
            }

            let width = if separate_head { 4096 } else { 2048 };
            let mut sizes: std::collections::HashMap<_, _> =
                super::super::decode_sizes(c, 1).into_iter().collect();
            assert_eq!(sizes.remove("hr"), Some(width));
            assert_eq!(sizes["att"], width);
            assert_eq!(sizes["o"], nv as usize * 128);
            assert_eq!(sizes["ge"], ff as usize);
            for chunk in [4, 32] {
                let prefill = super::super::prefill::check_dense_hadamard_scratch(&model, chunk, width)?;
                let full = super::budget(&model, 256, chunk, 4, 0, allow_ptq)?;
                let stream = super::budget(&model, 256, chunk, 0, 0, allow_ptq)?;
                assert_eq!(full.staging, 0);
                assert!(stream.staging > 0 && full.resident_weights > stream.resident_weights);
                assert_eq!(full.compressed_staging > 0, allow_ptq);
                assert_eq!(stream.compressed_staging, full.compressed_staging);
                let decode: usize = sizes.values().map(|&n| (4 * 17 * n).max(1)).sum();
                let fixed = 17 * (embed as usize + 128 + 7) + 8;
                let signs: usize = expected.iter().sum();
                let perm = pm.as_ref().map_or(0, Vec::len);
                assert_eq!(full.scratch, decode + 4 * (17 * width + fixed + signs + perm) + prefill);
                assert_eq!(stream.scratch, full.scratch);
            }
            model.cfg.n_ff += 64;
            assert!(super::super::check_gpu_dense_hadamard_widths(&model.cfg).unwrap_err().to_string().contains("multiple of block"));
            model.cfg.n_ff += opts.hadamard_block as usize - 64;
            assert!(super::super::check_gpu_dense_hadamard_widths(&model.cfg).unwrap_err().to_string().contains("missing GPU Hadamard signs"));
        }
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn rs06_h_checks_linear_kv_context_boundaries() -> anyhow::Result<()> {
        use super::check_kv_end;

        for ctx in [256, 512, 1024, 2048, 4096] {
            assert_eq!(check_kv_end(ctx - 32, 32, ctx, 0)?, ctx);
            assert_eq!(check_kv_end(ctx - 1, 1, ctx, 0)?, ctx);
            assert!(check_kv_end(ctx - 31, 32, ctx, 0).is_err());
            assert!(check_kv_end(ctx, 1, ctx, 0).is_err());
            assert!(check_kv_end(ctx, 0, ctx, 0).is_err());
            assert!(check_kv_end(ctx - 1, 1, ctx, 1).is_err());
        }
        assert!(check_kv_end(usize::MAX, 1, 4096, 0).is_err());
        Ok(())
    }

    #[test]
    fn rs06_b_allows_ctx_512_to_4096_and_checks_vram_budget() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_b_ctx_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-ctx.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        for ctx in [256usize, 512, 1024, 2048, 4096] {
            check_model(&model, ctx, 32)?;
        }
        assert!(check_model(&model, 0, 32).is_err());
        assert!(check_model(&model, 3, 4).is_err());
        assert!(check_model(&model, 4097, 32).is_err());
        assert_eq!(super::kv_bytes(&model, 256), 3 << 20);
        assert_eq!(super::kv_bytes(&model, 4096), 48 << 20);
        super::check_vram_budget(600 << 20, 2048 << 20, 256 << 20, 4096, "test")?;
        assert!(super::check_vram_budget(200 << 20, 2048 << 20, 256 << 20, 4096, "test").is_err());
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs07_a_streaming_rejects_resident_layers_over_n_layer() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs07_a_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-stream.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        for k in [0usize, 12, 18, 24] {
            super::check_streaming(&model, k)?;
        }
        assert!(super::check_streaming(&model, 25).is_err());
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs07_a_pack_dense_stream_layout_alignment_and_bounds() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs07_a_pack_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-pack.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;

        assert!(super::super::pack_dense_stream_layers(&model, 24, false)?.layers.is_empty());
        check_model(&model, 256, 32)?;
        let baseline = super::budget(&model, 256, 32, 24, 256 << 20, false)?;
        assert_eq!(baseline.staging, 0);
        assert_eq!(baseline.packed_host, 0);
        for (resident, expected_layers, expected_pass_bytes) in [(18usize, 6usize, 97_099_776usize), (12, 12, 196_328_448)] {
            let packed = super::super::pack_dense_stream_layers(&model, resident, false)?;
            assert_eq!(packed.resident_layers, resident);
            assert_eq!(packed.layers.len(), expected_layers);
            assert_eq!(packed.max_bytes, 16_892_928);
            assert_eq!(packed.layers.iter().map(Vec::len).sum::<usize>(), expected_pass_bytes);
            let budget = super::budget(&model, 256, 32, resident, 256 << 20, false)?;
            assert_eq!(budget.staging, packed.max_bytes);
            assert_eq!(budget.packed_host, expected_pass_bytes);
            let required = budget.required()?;
            super::check_vram_budget(required, 2 << 30, required, 256, "stream plan")?;
            assert!(super::check_vram_budget(required - 1, 2 << 30, required, 256, "stream plan").is_err());
            for (idx, layer_bytes) in packed.layers.iter().enumerate() {
                let il = resident + idx;
                let want_len = if il % 4 == 3 { 14_764_032 } else { 16_892_928 };
                assert_eq!(layer_bytes.len(), want_len, "layer {il} packed size");
                assert!(layer_bytes.len() <= packed.max_bytes);
                let mut prev_end = 0usize;
                for s in packed.specs.iter().filter(|s| s.il == il) {
                    assert_eq!(s.source.offset % super::super::STREAM_ALIGN, 0, "blk.{il}.{} unaligned", s.name);
                    assert!(s.source.offset >= prev_end, "blk.{il}.{} overlaps prior tensor", s.name);
                    let end = s.source.offset.checked_add(s.source.bytes).expect("spec end overflow");
                    assert!(end <= layer_bytes.len() && end <= packed.max_bytes, "blk.{il}.{} out of bounds", s.name);
                    assert_eq!(&layer_bytes[s.source.offset..end], model.w.layer(il, s.name)?.data);
                    prev_end = end;
                }
            }
        }

        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    const MIXED_PTQ: &[&str] = &["token_embd.weight", "output.weight", "blk.0.ffn_gate.weight", "blk.1.attn_q.weight"];

    fn ptq_fixture<'a>(separate_head: bool, ptq_tensors: &'a [&'a str]) -> SyntheticOpts<'a> {
        SyntheticOpts {
            ptq_tensors, separate_head, populate: true, layers: 2, attention_only: true,
            embed: if separate_head { 4096 } else { 2048 }, ff: 512, vocab: 256,
            ..Default::default()
        }
    }

    #[test]
    fn rs07_ptq_policy_layout_and_budget() -> anyhow::Result<()> {
        use super::super::{STREAM_ALIGN, pack_dense_stream_layers, weight_layout};
        let path = std::env::temp_dir().join(format!("rs07-ptq-plan-{}.gguf", std::process::id()));
        for separate in [false, true] {
            write_synthetic_bonsai_gguf(&path, &ptq_fixture(separate, MIXED_PTQ))?;
            let gguf = crate::gguf::Gguf::open(&path)?;
            let model = Model::load(&gguf)?;
            let denied = super::check_model_profile(&model, 256, 32, separate, false).unwrap_err();
            assert!(denied.to_string().contains("--pascal-ptq-unpack"), "{denied:#}");
            super::check_model_profile(&model, 256, 32, separate, true)?;
            if separate {
                assert!(super::check_model_profile(&model, 256, 32, false, true).is_err());
            }
            for resident in 0..=2 {
                let packed = pack_dense_stream_layers(&model, resident, true)?;
                let budget = super::budget(&model, 256, 32, resident, 128 << 20, true)?;
                assert_eq!(budget.staging, packed.max_bytes);
                assert_eq!(budget.packed_host, packed.layers.iter().map(Vec::len).sum::<usize>());
                let embed = model.cfg.n_embd;
                assert_eq!(budget.lm_head, 256 * embed / 128 * 36);
                assert_eq!(budget.compressed_staging, 2 * embed * embed / 128 * 28);
                let required = budget.required()?;
                assert!(super::check_vram_budget(required - 1, 2 << 30, required, 256, "PTQ plan").is_err());
                for spec in &packed.specs {
                    let src = spec.source;
                    let dst = spec.compute;
                    assert_eq!(src.offset % STREAM_ALIGN, 0);
                    assert_eq!(dst.offset % STREAM_ALIGN, 0);
                    assert!(dst.offset + dst.bytes <= packed.max_bytes);
                    let bytes = &packed.layers[spec.il - resident][src.offset..src.offset + src.bytes];
                    assert_eq!(bytes, model.w.layer(spec.il, spec.name)?.data);
                    if src.ty == GgmlType::PTQ1_0 {
                        assert_eq!(dst.ty, GgmlType::Q2_0);
                        assert_eq!(src.bytes / 28, dst.bytes / 36);
                    } else {
                        assert_eq!(src.ty, dst.ty);
                        assert_eq!(src.bytes, dst.bytes);
                    }
                }
                if resident < 2 {
                    assert!(packed.specs.iter().any(|s| s.compute.offset != s.source.offset));
                }
            }
            let emb = model.w.get("token_embd.weight")?;
            assert!(weight_layout(crate::weights::Tensor { cols: 64, ..emb }, true).is_err());
            assert!(weight_layout(crate::weights::Tensor { rows: usize::MAX, ..emb }, true).is_err());
        }
        write_synthetic_bonsai_gguf(&path, &ptq_fixture(false, &["output_norm.weight"]))?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        assert!(super::check_model_profile(&Model::load(&gguf)?, 256, 32, false, true).is_err());
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires SM 6.1 and Lenovo NVRTC 12.9"]
    fn rs07_ptq_mixed_inference() -> anyhow::Result<()> {
        use super::super::{StreamFault, StreamHealth};
        let dir = std::env::temp_dir().join(format!("rs07-ptq-mixed-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let segment = std::env::var("STRATA_PASCAL_ATTN_SEGMENT").unwrap_or_else(|_| "256".into());
        for separate in [false, true] {
            if !separate && segment != "256" { continue; }
            let q2_path = dir.join("q2.gguf");
            let ptq_path = dir.join("ptq.gguf");
            let mut opts = ptq_fixture(separate, &[]);
            let mixed = if separate {
                opts.embed = 2560;
                opts.ff = 9216;
                opts.layers = 4;
                opts.attention_only = false;
                opts.ssm_value_heads = 32;
                &["token_embd.weight", "output.weight", "blk.0.ssm_out.weight", "blk.3.attn_output.weight"][..]
            } else { MIXED_PTQ };
            write_synthetic_bonsai_gguf(&q2_path, &opts)?;
            opts.ptq_tensors = mixed;
            write_synthetic_bonsai_gguf(&ptq_path, &opts)?;
            let q2 = crate::gguf::Gguf::open(&q2_path)?;
            let ptq = crate::gguf::Gguf::open(&ptq_path)?;
            let q2 = Model::load(&q2)?;
            let ptq = Model::load(&ptq)?;
            let fault_layer = opts.layers as usize - 1;
            let profiles = [0, 1, opts.layers as usize];
            for resident in profiles {
                let load = |model, allow_ptq| GpuModel::load_pascal_with_ptq_unpack(
                    model, 0, 64, 16, 128 << 20, Some(resident), None, allow_ptq);
                let prompt: Vec<u32> = (33..=51).collect();
                let expected = {
                    let mut gpu = load(&q2, false)?;
                    [gpu.prefill(&prompt)?, gpu.step(52)?, gpu.step(53)?]
                };
                let mut gpu = load(&ptq, true)?;
                assert_eq!(gpu.output.as_ref().unwrap().ty, GgmlType::Q2_0);
                let got = [gpu.prefill(&prompt)?, gpu.step(52)?, gpu.step(53)?];
                for (got, expected) in got.iter().zip(&expected) {
                    compare("mixed PTQ vs equivalent Q2", got, expected, 1e-6, 1e-5)?;
                }
                if resident < opts.layers as usize {
                    let stream = gpu.stream.as_ref().unwrap();
                    let before = stream.htod_bytes.get();
                    stream.fault.set(Some(StreamFault::BeforeUnpack(fault_layer)));
                    assert!(format!("{:#}", gpu.step(54).unwrap_err()).contains(&format!("unpack blk.{fault_layer}")));
                    assert!(gpu.stream.as_ref().unwrap().health == StreamHealth::ResetRequired);
                    assert!(gpu.step(54).is_err());
                    assert!(before > 0);
                    gpu.reset()?;
                    compare("mixed PTQ after reset", &gpu.prefill(&prompt)?, &expected[0], 1e-6, 1e-5)?;
                } else {
                    assert!(gpu.stream_stats().is_none());
                }
            }
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact RS05-A GGUF, SM 6.1, and the Lenovo CUDA environment"]
    fn rs07_a_dense_streaming_profiles() -> anyhow::Result<()> {
        let path = std::env::var("RS05_B_GGUF").context("set RS05_B_GGUF to the verified RS05-A model")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        let prompt: Vec<u32> = (33..=97).collect(); // 65 tokens = 32 + 32 + 1 (3 chunks)
        let turn1: Vec<u32> = (33..=64).collect();  // 32 tokens
        let mut turn2 = turn1[..24].to_vec();
        turn2.extend(70..=85);                      // 24 reused + 16 new = 40 tokens
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let rss_status = || -> String {
            std::fs::read_to_string("/proc/self/status").ok()
                .map(|s| s.lines().filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:")).collect::<Vec<_>>().join(", "))
                .unwrap_or_default()
        };

        let mut baseline_used = 0usize;
        let mut prev_used = usize::MAX;
        let mut baseline_greedy_tokens = Vec::new();
        let mut baseline_greedy_logits = Vec::new();
        let mut baseline_split_logits = Vec::new();
        let mut baseline_turn1_logits = Vec::new();
        let mut baseline_turn2_logits = Vec::new();

        // Exact forward passes per profile:
        // prefill 65 (3) + greedy decode 16 (16) + replay (1) + reset split prefill 17 + 48 (1 + 2)
        // + cached turn1 keep=24 (1 + 1) + 2 decode (2) + cached turn2 reuse=24 keep=32 (1 + 1) = 29 passes.
        const EXPECTED_PASSES: u64 = 29;
        const STREAM_BUF_BYTES: usize = 16_892_928;

        for (label, resident, min_vram_saved, pass_bytes) in [
            ("baseline_24", 24usize, 0usize, 0u64),
            ("streaming_a_18_6", 18, 64 << 20, 97_099_776),
            ("streaming_b_12_12", 12, 150 << 20, 196_328_448),
            ("streaming_all_0_24", 0, 300 << 20, 392_656_896),
        ] {
            let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(resident), None)?;
            gpu.gpu.sync()?;
            let (free, total) = gpu.gpu.mem_info()?;
            let used = total - free;
            eprintln!("{label}: loaded used {used} B, free {free} B, total {total} B | {}", rss_status());

            let t0 = Instant::now();
            let pf = gpu.prefill(&prompt)?;
            let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
            gpu.save_state()?;

            let t1 = Instant::now();
            let mut greedy_tokens = Vec::with_capacity(16);
            let mut greedy_logits = vec![pf];
            for _ in 0..16 {
                let tok = argmax(greedy_logits.last().unwrap());
                greedy_tokens.push(tok);
                greedy_logits.push(gpu.step(tok)?);
            }
            let dec_ms = t1.elapsed().as_secs_f64() * 1e3;

            gpu.restore_state()?;
            let replay = gpu.step(greedy_tokens[0])?;
            compare(&format!("{label} restore/replay"), &replay, &greedy_logits[1], 1e-6, 1e-5)?;

            gpu.reset()?;
            gpu.prefill(&prompt[..17])?;
            let split_logits = gpu.prefill(&prompt[17..])?;
            compare(&format!("{label} split vs full prefill"), &split_logits, &greedy_logits[0], 1e-4, 0.002)?;

            gpu.reset()?;
            let (t1_logits, reused1) = gpu.prefill_cached(&turn1, 0, 24)?;
            assert_eq!(reused1, 0, "{label} turn1 reused");
            let mut t1_tok = argmax(&t1_logits);
            for _ in 0..2 {
                let l = gpu.step(t1_tok)?;
                t1_tok = argmax(&l);
            }
            let (t2_logits, reused2) = gpu.prefill_cached(&turn2, 0, 32)?;
            assert_eq!(reused2, 24, "{label} turn2 must reuse 24 cached tokens");

            eprintln!("{label}: prefill {:.3} ms, decode 16 tok {:.3} ms, stats {:?} | {}",
                pf_ms, dec_ms, gpu.stream_stats(), rss_status());

            if resident == 24 {
                assert!(gpu.stream_stats().is_none(), "baseline must not activate DenseStream");
                baseline_used = used;
                baseline_greedy_tokens = greedy_tokens;
                baseline_greedy_logits = greedy_logits;
                baseline_split_logits = split_logits;
                baseline_turn1_logits = t1_logits;
                baseline_turn2_logits = t2_logits;
            } else {
                assert!(used < prev_used, "{label}: VRAM used {used} did not decrease below {prev_used}");
                assert!(baseline_used.saturating_sub(used) >= min_vram_saved,
                    "{label}: VRAM saving {} B < expected minimum {min_vram_saved} B", baseline_used.saturating_sub(used));
                assert_eq!(greedy_tokens, baseline_greedy_tokens, "{label}: greedy token sequence mismatch");
                for (i, (got, base)) in greedy_logits.iter().zip(&baseline_greedy_logits).enumerate() {
                    compare(&format!("{label} greedy row {i} vs baseline"), got, base, 1e-6, 1e-5)?;
                }
                compare(&format!("{label} split prefill vs baseline"), &split_logits, &baseline_split_logits, 1e-6, 1e-5)?;
                compare(&format!("{label} turn1 cached vs baseline"), &t1_logits, &baseline_turn1_logits, 1e-6, 1e-5)?;
                compare(&format!("{label} turn2 cached vs baseline"), &t2_logits, &baseline_turn2_logits, 1e-6, 1e-5)?;

                let (res, total_layers, buf_bytes, htod_bytes, htod_transfers) =
                    gpu.stream_stats().context("expected active DenseStream stats")?;
                assert_eq!((res, total_layers, buf_bytes), (resident, 24, STREAM_BUF_BYTES));
                assert_eq!(htod_transfers, EXPECTED_PASSES * (24 - resident) as u64, "{label} H2D transfer count");
                assert_eq!(htod_bytes, EXPECTED_PASSES * pass_bytes, "{label} H2D byte volume");
            }
            prev_used = used;
        }
        Ok(())
    }
    const RS07_DECODE_IDS: [u32; 4] = [100, 101, 102, 103];

    fn rs07_prompt_ids() -> Vec<u32> {
        (33..=97).collect()
    }

    fn rs07_write_logits(output: &str, logits: &[Vec<f32>], vocab: usize) -> anyhow::Result<()> {
        let mut file = std::io::BufWriter::new(std::fs::File::create_new(output)?);
        for row in logits {
            ensure!(row.len() == vocab && row.iter().all(|x| x.is_finite()), "invalid 9B logits");
            for value in row { file.write_all(&value.to_le_bytes())?; }
        }
        file.flush()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the verified 4B Q2_0 GGUF and Lenovo SM 6.1"]
    fn rs07_bonsai_4b_hadamard_logits() -> anyhow::Result<()> {
        let path = std::env::var("RS07_4B_GGUF").context("set RS07_4B_GGUF")?;
        let output = std::env::var("RS07_4B_LOGITS").context("set RS07_4B_LOGITS to a new output file")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        let resident = std::env::var("RS07_RESIDENT_LAYERS").map_or(Ok(model.cfg.n_layer), |n| n.parse::<usize>())?;
        ensure!(std::env::var("STRATA_PASCAL_VALIDATE_GEOMETRY").as_deref() == Ok("1"),
            "4B hardware test requires the experimental geometry opt-in");
        ensure!(super::super::check_gpu_dense_hadamard_widths(&model.cfg)? == [2560, 4096, 9216],
            "wrong model for the 4B regression fixture");
        let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(resident), None)?;
        assert_eq!(gpu.stream_stats().is_some(), resident < model.cfg.n_layer);
        let prompt = rs07_prompt_ids();
        let mut logits = vec![gpu.prefill(&prompt)?];
        for token in RS07_DECODE_IDS { logits.push(gpu.step(token)?); }
        rs07_write_logits(&output, &logits, model.cfg.n_vocab)?;
        let (free, total) = gpu.gpu.mem_info()?;
        eprintln!("after 65+4 tokens: used {} B, free {free} B, H2D {:?}", total - free, gpu.stream_stats());
        ensure!(free >= 256 << 20, "consumed the VRAM margin");

        gpu.reset()?;
        gpu.prefill(&prompt[..17])?;
        compare("4B split prefill", &gpu.prefill(&prompt[17..])?, &logits[0], 1e-4, 0.002)?;
        compare("4B decode after split", &gpu.step(RS07_DECODE_IDS[0])?, &logits[1], 0.005, 0.1)?;

        let mut cpu = State::new(&model.cfg);
        for &id in &prompt[..prompt.len() - 1] { model.step(&mut cpu, id); }
        for (row, id) in logits.iter().zip(std::iter::once(prompt[prompt.len() - 1]).chain(RS07_DECODE_IDS)) {
            compare("4B row vs CPU", row, &model.step(&mut cpu, id), 0.05, 1.0)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned RS07 9B GGUF, SM 6.1 and the Lenovo CUDA environment"]
    fn rs07_bonsai_9b_logits() -> anyhow::Result<()> {
        let path = std::env::var("RS07_9B_GGUF").context("set RS07_9B_GGUF")?;
        let output = std::env::var("RS07_9B_LOGITS").context("set RS07_9B_LOGITS to a new output file")?;
        let resident = std::env::var("RS07_RESIDENT_LAYERS").map_or(Ok(12), |n| n.parse::<usize>())?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        assert!(check_model(&model, 256, 32).is_err(), "9B requires the geometry validation profile");
        let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(resident), None)?;
        let prompt = rs07_prompt_ids();
        let decode = RS07_DECODE_IDS;
        let memory = |gpu: &GpuModel<'_>, phase: &str| -> anyhow::Result<()> {
            gpu.gpu.sync()?;
            let (free, total) = gpu.gpu.mem_info()?;
            ensure!(free >= 256 << 20, "{phase}: consumed the VRAM margin");
            eprintln!("{phase}: VRAM {} B used, H2D {:?}", total - free, gpu.stream_stats());
            Ok(())
        };
        memory(&gpu, "loaded")?;
        let start = Instant::now();
        let first = gpu.prefill(&prompt)?;
        eprintln!("prefill 65 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "prefill")?;
        gpu.save_state()?;
        let start = Instant::now();
        let mut logits = vec![first];
        for token in decode { logits.push(gpu.step(token)?); }
        eprintln!("decode 4 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "saved state and decode")?;

        let pass_bytes = (resident..model.cfg.n_layer).try_fold(0u64, |total, il| {
            super::super::stream_layer_layout(&model, il, false).map(|(_, bytes, _)| total + bytes as u64)
        })?;
        let (_, _, _, bytes, transfers) = gpu.stream_stats().context("expected 9B streaming")?;
        assert_eq!(bytes, 7 * pass_bytes);
        assert_eq!(transfers, 7 * (model.cfg.n_layer - resident) as u64);

        gpu.restore_state()?;
        compare("9B restored first decode", &gpu.step(decode[0])?, &logits[1], 1e-6, 1e-5)?;
        gpu.reset()?;
        gpu.prefill(&prompt[..17])?;
        compare("9B split prefill", &gpu.prefill(&prompt[17..])?, &logits[0], 1e-4, 0.002)?;
        compare("9B decode after split", &gpu.step(decode[0])?, &logits[1], 1e-4, 0.002)?;

        rs07_write_logits(&output, &logits, model.cfg.n_vocab)
    }

    #[test]
    #[ignore = "requires baseline RS07 logits, the pinned 9B GGUF and Lenovo SM 6.1 CUDA"]
    fn rs07_bonsai_9b_segmented_logits() -> anyhow::Result<()> {
        let segment = std::env::var("STRATA_PASCAL_ATTN_SEGMENT")?;
        ensure!(matches!(segment.as_str(), "64" | "128"), "select segment 64 or 128");
        let path = std::env::var("RS07_9B_GGUF").context("set RS07_9B_GGUF")?;
        let output = std::env::var("RS07_9B_LOGITS").context("set RS07_9B_LOGITS to a new output file")?;
        let baseline = std::fs::read(std::env::var("RS07_9B_BASELINE_LOGITS")
            .context("set RS07_9B_BASELINE_LOGITS to the HD256 regression output")?)?;
        let resident = std::env::var("RS07_RESIDENT_LAYERS").map_or(Ok(12), |n| n.parse::<usize>())?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        let row_bytes = 4 * model.cfg.n_vocab;
        ensure!(baseline.len() == (1 + RS07_DECODE_IDS.len()) * row_bytes, "invalid HD256 baseline size");

        let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(resident), None)?;
        let mut logits = vec![gpu.prefill(&rs07_prompt_ids())?];
        for token in RS07_DECODE_IDS { logits.push(gpu.step(token)?); }
        rs07_write_logits(&output, &logits, model.cfg.n_vocab)?;

        let argmax = |v: &[f32]| v.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i).unwrap();
        let mut first_top1_difference = None;
        let mut numeric_pass = true;
        for (step, (actual, bytes)) in logits.iter().zip(baseline.chunks_exact(row_bytes)).enumerate() {
            let expected: Vec<_> = bytes.chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap())).collect();
            ensure!(expected.iter().all(|x| x.is_finite()), "non-finite HD256 logits at step {step}");
            let (got_top1, expected_top1) = (argmax(actual), argmax(&expected));
            eprintln!("segment {segment}, step {step}: top-1 {got_top1} vs {expected_top1}, match={}", got_top1 == expected_top1);
            if got_top1 != expected_top1 {
                first_top1_difference.get_or_insert(step);
            }
            if let Err(error) = compare(&format!("segment {segment}, step {step} vs HD256"), actual, &expected, 1e-4, 0.002) {
                numeric_pass = false;
                eprintln!("{error:#}");
            }
        }
        eprintln!("segment {segment}: first top-1 divergence = {first_top1_difference:?} (0 = prefill)");
        ensure!(numeric_pass && first_top1_difference.is_none(), "segmented 9B logits failed acceptance");
        Ok(())
    }

    #[test]
    fn rs07_classifies_unrecoverable_cuda_errors() {
        use cudarc::driver::{result::DriverError, sys::CUresult::*};
        let fatal = anyhow::Error::new(DriverError(CUDA_ERROR_ILLEGAL_ADDRESS)).context("read logits");
        let recoverable = anyhow::Error::new(DriverError(CUDA_ERROR_INVALID_VALUE)).context("submit kernel");
        assert!(super::cuda_context_lost(&fatal));
        assert!(!super::cuda_context_lost(&recoverable));
        assert!(!super::cuda_context_lost(&anyhow::anyhow!("injected operation failure")));
    }

    #[test]
    #[ignore = "requires the exact RS05-A GGUF and the Lenovo SM 6.1 CUDA environment"]
    fn rs07_partial_forward_requires_reset() -> anyhow::Result<()> {
        use super::super::{StreamFault, StreamHealth};

        let path = std::env::var("RS05_B_GGUF").context("set RS05_B_GGUF to the verified RS05-A model")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(0), None)?;
        ensure!(matches!(gpu.layers[0].mixer, Mixer::Delta { .. }), "fixture needs a DeltaNet first layer");
        let prompt: Vec<u32> = (33..=67).collect(); // One full chunk and a short tail at a nonzero position.
        let next = 100;

        let current_state = |gpu: &GpuModel<'_>| -> anyhow::Result<Vec<u8>> {
            let Mixer::Delta { s, .. } = &gpu.layers[0].mixer else { unreachable!() };
            gpu.gpu.get(&s[0], 0, s[0].len())
        };
        let first = gpu.prefill(&prompt)?;
        let expected = gpu.step(next)?;
        let expected_state = current_state(&gpu)?;
        let expected_greedy = gpu.step_greedy(101)?;

        #[derive(Clone, Copy)]
        enum Operation { Decode, Greedy, Prefill, CachedPrefill }
        use Operation::*;
        for (fault, op) in [
            (StreamFault::AfterUpload(1), Decode),
            (StreamFault::AfterRecurrent(0), Decode),
            (StreamFault::BetweenLayers(0), Decode),
            (StreamFault::ReadLogits, Decode),
            (StreamFault::FinalSync, Greedy),
            (StreamFault::FinalSync, Prefill),
            (StreamFault::AfterRecurrent(0), CachedPrefill),
        ] {
            gpu.reset()?;
            gpu.stash(&[])?;
            compare("fault fixture prefix", &gpu.prefill(&prompt)?, &first, 1e-6, 1e-5)?;
            gpu.save_state()?;
            gpu.saved_ids = prompt.clone();
            let parked = gpu.snapshot_saved(usize::MAX)?.context("fixture must create a parked state")?;
            gpu.parked.push(parked);
            let before = current_state(&gpu)?;
            gpu.stream.as_ref().unwrap().fault.set(Some(fault));
            let error = match op {
                Decode => gpu.step(next).unwrap_err(),
                Greedy => gpu.step_greedy(next).unwrap_err(),
                Prefill => gpu.prefill(&[next]).unwrap_err(),
                CachedPrefill => gpu.prefill_cached(&[prompt.as_slice(), &[next]].concat(), 0, prompt.len()).unwrap_err(),
            };
            assert!(format!("{error:#}").contains(&format!("injected Pascal stream failure: {fault:?}")));
            gpu.gpu.sync()?;
            let partial = current_state(&gpu)?;
            if matches!(fault, StreamFault::AfterUpload(1) | StreamFault::AfterRecurrent(0) | StreamFault::BetweenLayers(0)) {
                assert_ne!(partial, before, "{fault:?} must leave a real recurrent write");
            }

            assert!(gpu.stream.as_ref().unwrap().health == StreamHealth::ResetRequired);
            assert!(!gpu.stream.as_ref().unwrap().saved_valid);
            assert!(gpu.saved_ids.is_empty() && gpu.sys.is_none() && gpu.parked.is_empty());
            let stats = gpu.stream_stats();
            for e in [
                gpu.step(next).unwrap_err(),
                gpu.step_greedy(next).unwrap_err(),
                gpu.verify(&[next]).unwrap_err(),
                gpu.prefill(&prompt).unwrap_err(),
                gpu.prefill_cached(&prompt, 0, 32).unwrap_err(),
                gpu.save_state().unwrap_err(),
                gpu.restore_state().unwrap_err(),
            ] {
                assert!(e.to_string().contains("reset the sequence"), "{e:#}");
            }
            assert_eq!(gpu.stream_stats(), stats, "blocked operations staged weights");
            assert_eq!(current_state(&gpu)?, partial, "blocked operations reapplied a recurrent transition");

            gpu.reset()?;
            assert!(gpu.restore_state().is_err(), "reset must invalidate the old checkpoint");
            compare("prefix replay after reset", &gpu.prefill(&prompt)?, &first, 1e-6, 1e-5)?;
            gpu.save_state()?;
            compare("decode after reset", &gpu.step(next)?, &expected, 1e-6, 1e-5)?;
            assert_eq!(current_state(&gpu)?, expected_state, "a single transition must reproduce the original state");
            assert_eq!(gpu.step_greedy(101)?, expected_greedy);
            gpu.restore_state()?;
            compare("decode after confirmed restore", &gpu.step(next)?, &expected, 1e-6, 1e-5)?;
        }

        gpu.stream.as_ref().unwrap().fault.set(Some(StreamFault::ResetSync));
        let error = gpu.reset().unwrap_err();
        assert!(format!("{error:#}").contains("injected Pascal stream failure: ResetSync"));
        assert!(gpu.stream.as_ref().unwrap().health == StreamHealth::ReloadRequired);
        assert!(gpu.reset().unwrap_err().to_string().contains("reload the model"));
        assert!(gpu.step(next).unwrap_err().to_string().contains("reload the model"));
        Ok(())
    }

    #[test]
    fn rs07_g_64_layer_geometry_and_budget() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("rs07-g-27b-meta-{}.gguf", std::process::id()));
        let opts = SyntheticOpts {
            name: "Synthetic 64L Dense 27B",
            layers: 64,
            vocab: 248_320,
            embed: 5120,
            ff: 17_408,
            heads: Some((24, 4)),
            head_dim: 256,
            ssm_value_heads: 48,
            hadamard_block: 1024,
            separate_head: true,
            ptq_all: true,
            populate: false,
            ..Default::default()
        };
        write_synthetic_bonsai_gguf(&path, &opts)?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        // Default admission rejects 24/4/256 and 16/48; PTQ1_0 requires allow_ptq.
        assert!(super::check_model_profile(&model, 256, 32, false, true).is_err());
        assert!(super::check_model_profile(&model, 256, 32, true, false).is_err());
        super::check_model_profile(&model, 256, 32, true, true)?;
        assert_eq!(super::super::check_gpu_dense_hadamard_widths(&model.cfg)?, vec![5120, 6144, 17_408]);

        let zero = super::budget(&model, 256, 32, 0, 128 << 20, true)?;
        let one = super::budget(&model, 256, 32, 1, 128 << 20, true)?;
        let full = super::budget(&model, 256, 32, 64, 128 << 20, true)?;
        assert_eq!(zero.compressed_staging, 278_118_400);
        assert_eq!(zero.lm_head, 357_580_800);
        assert!(zero.resident_weights >= 357_580_800);
        assert_eq!(zero.kv, 16 * 2 * 4 * 256 * 2 * 256);
        assert_eq!(zero.recurrent, 48 * (3 * 10_240 + 6144 * 128) * 4);
        assert!(zero.staging > 0 && zero.packed_host > 0);
        assert!(one.resident_weights > zero.resident_weights && one.packed_host < zero.packed_host);
        assert_eq!(full.staging, 0);
        assert_eq!(full.packed_host, 0);
        assert!(zero.required()? < (1800 << 20), "zero-resident required {} MiB", zero.required()? >> 20);
        assert!(zero.host_bytes()? < (7 << 30), "zero-resident host {} MiB", zero.host_bytes()? >> 20);
        assert!(full.required()? > (2 << 30), "64-layer resident must exceed 2 GiB");
        assert!(super::check_vram_budget(1800 << 20, 2048 << 20, full.required()?, 256, "pre-load").is_err());
        assert!(super::check_vram_budget(1024 << 20, 2048 << 20, zero.required()?, 256, "pre-load").is_err());
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn rs07_g_rejects_invalid_generalized_geometry() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("rs07-g-invalid-{}.gguf", std::process::id()));
        for bad in [
            SyntheticOpts { heads: Some((25, 4)), ..Default::default() },
            SyntheticOpts { heads: Some((36, 4)), ..Default::default() },
            SyntheticOpts { heads: Some((24, 12)), ..Default::default() },
            SyntheticOpts { ssm_value_heads: 49, ..Default::default() },
        ] {
            write_synthetic_bonsai_gguf(&path, &SyntheticOpts {
                layers: 4, embed: 1024, ff: 2048, hadamard_block: 256, separate_head: true, ..bad
            })?;
            let gguf = crate::gguf::Gguf::open(&path)?;
            let model = Model::load(&gguf)?;
            assert!(super::check_model_profile(&model, 256, 32, true, false).is_err());
        }
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts {
            layers: 4, embed: 1024, ff: 2048, heads: Some((24, 4)), ssm_value_heads: 48,
            hadamard_block: 1024, separate_head: true, ..Default::default()
        })?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let mut model = Model::load(&gguf)?;
        model.cfg.k_interleave = true;
        assert!(super::check_model_profile(&model, 256, 32, true, false).is_err());
        model.cfg.k_interleave = false;
        model.cfg.ssm_d_state = 64;
        assert!(super::check_model_profile(&model, 256, 32, true, false).is_err());
        model.cfg.ssm_d_state = 128;
        model.cfg.n_expert = 8;
        model.cfg.n_expert_used = 2;
        assert!(super::check_model_profile(&model, 256, 32, true, false).is_err());
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires SM 6.1"]
    fn rs07_g_ptq_mixed_inference_24_4_48() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs07-g-ptq-mix-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let q2_path = dir.join("q2.gguf");
        let ptq_path = dir.join("ptq.gguf");
        let base_opts = SyntheticOpts {
            name: "Synthetic 24/4/48",
            layers: 4,
            vocab: 128,
            embed: 1024,
            ff: 2048,
            heads: Some((24, 4)),
            head_dim: 256,
            ssm_value_heads: 48,
            hadamard_block: 1024,
            separate_head: true,
            ..Default::default()
        };
        write_synthetic_bonsai_gguf(&q2_path, &base_opts)?;
        write_synthetic_bonsai_gguf(&ptq_path, &SyntheticOpts {
            ptq_tensors: &["token_embd.weight", "output.weight", "blk.0.ssm_out.weight", "blk.3.attn_output.weight"],
            ..base_opts
        })?;
        let (q2_gguf, ptq_gguf) = (crate::gguf::Gguf::open(&q2_path)?, crate::gguf::Gguf::open(&ptq_path)?);
        let (q2_model, ptq_model) = (Model::load(&q2_gguf)?, Model::load(&ptq_gguf)?);
        let prompt = [1u32, 7, 19, 3, 25];
        let mut q2 = GpuModel::load_pascal_with_ptq_unpack(&q2_model, 0, 256, 32, 64 << 20, Some(0), None, false)?;
        let want_prefill = q2.prefill(&prompt)?;
        q2.save_state()?;
        let want_decode = q2.step(11)?;
        q2.restore_state()?;
        let want_replay = q2.step(11)?;
        compare("rs07-g q2 restore", &want_replay, &want_decode, 1e-6, 1e-5)?;
        drop(q2);

        for resident in [0, 2] {
            let mut ptq = GpuModel::load_pascal_with_ptq_unpack(&ptq_model, 0, 256, 32, 64 << 20, Some(resident), None, true)?;
            compare(&format!("rs07-g ptq r{resident} prefill"), &ptq.prefill(&prompt)?, &want_prefill, 1e-6, 1e-5)?;
            ptq.save_state()?;
            compare(&format!("rs07-g ptq r{resident} decode"), &ptq.step(11)?, &want_decode, 1e-6, 1e-5)?;
            ptq.restore_state()?;
            compare(&format!("rs07-g ptq r{resident} restore"), &ptq.step(11)?, &want_decode, 1e-6, 1e-5)?;
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

}
