//! The SM 6.1 tiled attention geometry shared by source generation, registration and launch.
use std::fmt::Write;

pub(super) const THREADS: u32 = 256;
const BK: usize = 32;
pub(super) const SEGMENTS: [usize; 2] = [64, 128];

pub(super) fn segment_from_env() -> anyhow::Result<usize> {
    match std::env::var("STRATA_PASCAL_ATTN_SEGMENT").as_deref() {
        Ok("64") => Ok(64),
        Ok("128") => Ok(128),
        Ok("256") | Err(std::env::VarError::NotPresent) => Ok(256),
        _ => anyhow::bail!("STRATA_PASCAL_ATTN_SEGMENT must be 64, 128 or 256"),
    }
}

pub(super) fn check_segment(segment: usize, validate: bool, nh: usize, nkv: usize, hd: usize) -> anyhow::Result<()> {
    anyhow::ensure!(segment == 256 || (validate && (nh, nkv, hd) == (16, 4, 256)),
        "STRATA_PASCAL_ATTN_SEGMENT={segment} requires Pascal geometry validation and 16 Q / 4 KV / HD256");
    Ok(())
}

pub(super) fn segment_name(phase: &str, segment: usize) -> String {
    format!("attn_{phase}_pascal_256_s{segment}")
}

pub(super) const fn segment_prefill_shared(segment: usize) -> u32 {
    let bq = TILES[2].bq;
    (4 * (bq * segment + bq * BK + BK * (segment / 2 + 1))) as u32
}

pub(super) const fn segment_decode_shared(segment: usize) -> usize {
    4 * (THREADS as usize / 32) * segment
}

#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub(super) hd: usize,
    bq: usize,
}

pub(super) const TILES: [Tile; 3] = [
    Tile { hd: 64, bq: 32 },
    Tile { hd: 128, bq: 32 },
    Tile { hd: 256, bq: 16 },
];

impl Tile {
    pub(super) fn name(self) -> String {
        format!("attn_prefill_pascal_{}", self.hd)
    }

    pub(super) const fn shared(self) -> u32 {
        (4 * (self.bq * self.hd + self.bq * BK + BK * (self.hd / 2 + 1))) as u32
    }
}

pub(super) fn append_source(source: &mut String) {
    writeln!(source, "#define PASCAL_PREFILL_THREADS {THREADS}").unwrap();
    writeln!(source, "#define PASCAL_PREFILL_BK {BK}").unwrap();
    source.push_str(include_str!("pascal_prefill.cu"));
    for tile in TILES {
        writeln!(source, "DEF_PASCAL_PREFILL({}, {})", tile.hd, tile.bq).unwrap();
    }
    for segment in SEGMENTS {
        writeln!(source, "DEF_PASCAL_SEGMENT({segment})").unwrap();
    }
}

pub(super) mod launch {
    use anyhow::{Context, ensure};
    use cudarc::driver::LaunchConfig;
    #[cfg(test)]
    use {
        cudarc::driver::{CudaFunction, CudaSlice, CudaStream, PushKernelArg, sys},
        std::collections::HashMap,
    };

    use super::{THREADS, TILES, Tile};
    use crate::cuda::cfg;
    use crate::backend::PrefillLengths as Lengths;

    #[derive(Clone, Copy)]
    pub(in crate::cuda) struct Request {
        pub(in crate::cuda) start: usize,
        pub(in crate::cuda) queries: usize,
        pub(in crate::cuda) nh: usize,
        pub(in crate::cuda) nkv: usize,
        pub(in crate::cuda) hd: usize,
        pub(in crate::cuda) scale: f32,
    }

    #[derive(Clone, Copy, Default)]
    pub(in crate::cuda) struct Options {
        pub(in crate::cuda) k_mode: u32,
        pub(in crate::cuda) v_mode: u32,
        pub(in crate::cuda) qm: u64,
        pub(in crate::cuda) mw: usize,
        pub(in crate::cuda) sink: u64,
        pub(in crate::cuda) win: usize,
    }

    pub(in crate::cuda) struct Plan {
        pub(in crate::cuda) tile: Tile,
        pub(in crate::cuda) config: LaunchConfig,
        pub(in crate::cuda) queries: i32,
        pub(in crate::cuda) nh: i32,
        pub(in crate::cuda) nkv: i32,
        pub(in crate::cuda) end: i32,
    }

    pub(in crate::cuda) fn check_addresses(q: u64, k: u64, v: u64, gate: u64, out: u64, step: u64) -> anyhow::Result<()> {
        for (name, addr, align) in [
            ("Q", q, 8), ("K", k, 4), ("V", v, 4), ("gate", gate, 4), ("output", out, 8), ("step", step, 4),
        ] {
            ensure!(addr != 0 && addr.is_multiple_of(align), "Pascal prefill {name} pointer must be non-null and {align}-byte aligned");
        }
        Ok(())
    }

    fn elements(rows: usize, heads: usize, width: usize, element_bytes: usize) -> anyhow::Result<usize> {
        let count = rows.checked_mul(heads).and_then(|n| n.checked_mul(width))
            .context("Pascal prefill element count overflow")?;
        ensure!(count <= isize::MAX as usize / element_bytes, "Pascal prefill byte count overflow");
        Ok(count)
    }

    impl Request {
        #[cfg(test)]
        pub(in crate::cuda) fn model_plan(self, lengths: Lengths, options: Options) -> anyhow::Result<Plan> {
            self.model_plan_for_validation(lengths, options, false, 256)
        }

        pub(in crate::cuda) fn model_plan_for_validation(self, lengths: Lengths, options: Options, validate: bool, segment: usize) -> anyhow::Result<Plan> {
            use crate::cuda::{PASCAL_MAX_CHUNK, PASCAL_MAX_CONTEXT};

            if validate {
                crate::cuda::check_pascal_model_attention(self.nh, self.nkv, self.hd, true)?;
            } else {
                crate::cuda::check_pascal_prefill_admission(self.nh, self.nkv, self.hd)?;
            }
            ensure!((1..=PASCAL_MAX_CHUNK).contains(&self.queries)
                && self.start.checked_add(self.queries).is_some_and(|end| end <= PASCAL_MAX_CONTEXT),
                "Pascal model prefill requires 1..={PASCAL_MAX_CHUNK} queries within {PASCAL_MAX_CONTEXT} rows");
            ensure!(lengths.gate.is_some(), "Pascal prefill requires gate buffer extent");
            super::check_segment(segment, validate, self.nh, self.nkv, self.hd)?;
            let mut plan = self.plan(lengths, options)?.context("empty Pascal model prefill plan")?;
            if segment != 256 {
                plan.config.shared_mem_bytes = super::segment_prefill_shared(segment);
            }
            Ok(plan)
        }

        pub(in crate::cuda) fn plan(self, lengths: Lengths, options: Options) -> anyhow::Result<Option<Plan>> {
            ensure!(options.k_mode == 0 && options.v_mode == 0, "Pascal prefill requires FP16 K and V");
            ensure!(options.qm == 0 && options.mw == 0 && options.sink == 0 && options.win == 0,
                "Pascal prefill supports dense causal attention without QSA, sinks or windows");
            crate::cuda::check_pascal_attention_geometry(self.nh, self.nkv, self.hd)?;
            let tile = TILES.into_iter().find(|tile| tile.hd == self.hd)
                .context("missing Pascal prefill tile")?;
            ensure!(self.scale.is_finite(), "Pascal prefill scale must be finite");
            if self.queries == 0 {
                return Ok(None);
            }
            let end = self.start.checked_add(self.queries).context("Pascal prefill position overflow")?;
            let end_arg = i32::try_from(end).context("Pascal prefill position exceeds the kernel ABI")?;
            let q_len = elements(self.queries, self.nh, self.hd, 4)?;
            let kv_len = elements(end, self.nkv, self.hd, 2)?;
            ensure!(lengths.q >= q_len && lengths.out >= q_len, "Pascal prefill Q/output buffer too small");
            ensure!(lengths.k >= kv_len && lengths.v >= kv_len, "Pascal prefill KV allocation too small");
            ensure!(lengths.step >= 2, "Pascal prefill requires a two-int step buffer");
            if let Some(len) = lengths.gate {
                let gate_len = elements(self.queries, self.nh, 2 * self.hd, 4)?;
                ensure!(len >= gate_len, "Pascal prefill gate buffer too small");
            }
            let blocks_x = self.queries.div_ceil(tile.bq) as u32;
            Ok(Some(Plan {
                tile,
                config: cfg((blocks_x, self.nh as u32), THREADS, tile.shared()),
                queries: self.queries as i32,
                nh: self.nh as i32,
                nkv: self.nkv as i32,
                end: end_arg,
            }))
        }
    }

    /// The caller supplies the same-stream step and the initialized linear KV prefix through start + queries.
    ///
    /// # Safety
    /// All buffers and functions must belong to the stream's context. The allocations must be aligned
    /// for pairs of f32 in Q/out and u16 in KV. The step buffer must contain [start, sequence] when
    /// the kernel runs and its contents and KV must stay valid until the stream finishes reading them.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn prefill(
        stream: &CudaStream, functions: &HashMap<String, CudaFunction>, request: Request,
        q: &CudaSlice<f32>, k: &CudaSlice<u16>, v: &CudaSlice<u16>, gate: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>, step: &CudaSlice<i32>, options: Options,
    ) -> anyhow::Result<()> {
        let lengths = Lengths {
            q: q.len(), k: k.len(), v: v.len(), gate: gate.map(|buffer| buffer.len()),
            out: out.len(), step: step.len(),
        };
        let Some(plan) = request.plan(lengths, options)? else { return Ok(()); };
        ensure!(stream.capture_status()? == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "Pascal prefill CUDA graph capture is unsupported");
        let name = plan.tile.name();
        let fun = functions.get(&name).with_context(|| format!("experimental Pascal kernel {name} unavailable"))?;
        let null = 0u64;
        let mut launch = stream.launch_builder(fun);
        launch.arg(q).arg(k).arg(v);
        if let Some(gate) = gate {
            launch.arg(gate);
        } else {
            launch.arg(&null);
        }
        launch.arg(out).arg(step).arg(&plan.queries).arg(&plan.nh).arg(&plan.nkv)
            .arg(&request.scale).arg(&plan.end);
        // SAFETY: the caller supplies valid buffers with the documented layouts, and plan
        // checks their sizes, launch geometry and the kernel ABI's integer ranges.
        unsafe { launch.launch(plan.config) }.with_context(|| format!("launch {name}"))?;
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn rs05_b_checks_bonsai_prefill_boundary() {
        let request = Request { start: 255, queries: 1, nh: 8, nkv: 2, hd: 256, scale: 0.0625 };
        let lengths = Lengths { q: 2048, out: 2048, k: 256 * 512, v: 256 * 512, gate: Some(4096), step: 2 };
        let plan = request.plan(lengths, Options::default()).unwrap().unwrap();
        assert_eq!(plan.end, 256);
        assert_eq!(plan.config.grid_dim, (1, 8, 1));
        assert!((Request { start: 256, ..request }).plan(lengths, Options::default()).is_err());
        assert!(check_addresses(8, 4, 4, 4, 8, 4).is_ok());
        assert!(check_addresses(4, 4, 4, 4, 8, 4).is_err());
        assert!(check_addresses(8, 2, 4, 4, 8, 4).is_err());
        assert!(check_addresses(8, 4, 4, 0, 8, 4).is_err());
    }

    #[cfg(test)]
    #[test]
    fn rs06_h_checks_model_prefill_dispatch_and_extents() -> anyhow::Result<()> {
        for (hd, shared) in [(64, 16_512), (128, 28_800), (256, 34_944)] {
            for nkv in [1, 2, 4, 8] {
                for group in crate::cuda::PASCAL_GQA_GROUPS {
                    let nh = nkv * group;
                    let request = Request { start: 4064, queries: 32, nh, nkv, hd, scale: 1.0 };
                    let q = request.queries * nh * hd;
                    let kv = 4096 * nkv * hd;
                    let lengths = Lengths { q, out: q, k: kv, v: kv, gate: Some(2 * q), step: 2 };
                    let options = Options::default();
                    let plan = request.plan(lengths, options)?.context("missing candidate kernel plan")?;
                    assert_eq!(plan.nkv, nkv as i32);
                    assert_eq!(plan.config.grid_dim.1, nh as u32);
                    assert_eq!(plan.config.shared_mem_bytes, shared);
                    assert_eq!(plan.end, 4096);
                    assert!(request.plan(Lengths { v: kv - 1, ..lengths }, options).is_err());
                    assert_eq!(request.model_plan(lengths, options).is_ok(), nkv == 2);
                }
            }
            for nh in [2, 4, 8, 16] {
                for ctx in [256, 512, 1024, 2048, 4096] {
                    let request = Request { start: ctx - 32, queries: 32, nh, nkv: 2, hd, scale: 1.0 };
                    let q = 32 * nh * hd;
                    let kv = ctx * 2 * hd;
                    let lengths = Lengths { q, out: q, k: kv, v: kv, gate: Some(2 * q), step: 2 };
                    let options = Options::default();
                    let plan = request.model_plan(lengths, options)?;
                    assert_eq!(plan.tile.name(), format!("attn_prefill_pascal_{hd}"));
                    assert_eq!(plan.config.shared_mem_bytes, shared);
                    assert_eq!(plan.end as usize, ctx);

                    let last = Request { start: ctx - 1, queries: 1, ..request };
                    assert_eq!(last.model_plan(lengths, options)?.end as usize, ctx);
                    assert!((Request { start: ctx, ..last }).model_plan(lengths, options).is_err());
                    assert!((Request { queries: 33, ..request }).model_plan(lengths, options).is_err());
                    assert!((Request { nh: 6, ..request }).model_plan(lengths, options).is_err());
                    assert!(request.model_plan(Lengths { k: kv - 1, ..lengths }, options).is_err());
                    assert!(request.model_plan(Lengths { v: kv - 1, ..lengths }, options).is_err());
                    assert!(request.model_plan(Lengths { gate: None, ..lengths }, options).is_err());
                    assert!(request.model_plan(lengths, Options { qm: 1, ..options }).is_err());
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn rs04_b_checks_pascal_launch_contract() {
        let options = Options::default();
        let request = Request { start: 31, queries: 33, nh: 4, nkv: 2, hd: 256, scale: 0.0625 };
        let lengths = Lengths { q: 33 * 4 * 256, out: 33 * 4 * 256, k: 64 * 2 * 256,
            v: 64 * 2 * 256, gate: Some(33 * 4 * 512), step: 2 };
        let plan = request.plan(lengths, options).unwrap().unwrap();
        assert_eq!(plan.config.grid_dim, (3, 4, 1));
        assert_eq!(plan.config.block_dim, (256, 1, 1));
        assert_eq!(plan.config.shared_mem_bytes, 34_944);
        assert_eq!(plan.end, 64);
        for invalid in [
            Request { nh: 3, ..request }, Request { nkv: 0, ..request },
            Request { nh: 65_536, ..request }, Request { hd: 512, ..request },
            Request { start: usize::MAX, ..request }, Request { start: i32::MAX as usize, ..request },
            Request { scale: f32::NAN, ..request },
        ] {
            assert!(invalid.plan(lengths, options).is_err());
        }
        for short in [
            Lengths { q: lengths.q - 1, ..lengths }, Lengths { k: lengths.k - 1, ..lengths },
            Lengths { v: lengths.v - 1, ..lengths }, Lengths { out: lengths.out - 1, ..lengths },
            Lengths { gate: Some(lengths.gate.unwrap() - 1), ..lengths }, Lengths { step: 1, ..lengths },
        ] {
            assert!(request.plan(short, options).is_err());
        }
        for unsupported in [
            Options { k_mode: 1, ..options }, Options { v_mode: 1, ..options },
            Options { qm: 1, ..options }, Options { mw: 1, ..options },
            Options { sink: 1, ..options }, Options { win: 16, ..options },
        ] {
            assert!(request.plan(lengths, unsupported).is_err());
        }
        assert!((Request { queries: 0, ..request }).plan(lengths, options).unwrap().is_none());
        assert!(elements(usize::MAX, 2, 256, 4).is_err());
        assert!(elements(isize::MAX as usize, 1, 1, 4).is_err());
    }

    #[cfg(test)]
    #[test]
    fn rs07_g_checks_gqa6_and_integer_ratio_prefill_plans() -> anyhow::Result<()> {
        let options = Options::default();
        for (nh, nkv, hd, shared) in [(24, 4, 256, 34_944), (6, 2, 128, 28_800), (20, 4, 64, 16_512), (28, 4, 256, 34_944)] {
            let request = Request { start: 4064, queries: 32, nh, nkv, hd, scale: 1.0 };
            let q = 32 * nh * hd;
            let kv = 4096 * nkv * hd;
            let lengths = Lengths { q, out: q, k: kv, v: kv, gate: Some(2 * q), step: 2 };
            let plan = request.model_plan_for_validation(lengths, options, true, 256)?;
            assert_eq!(plan.nh, nh as i32);
            assert_eq!(plan.nkv, nkv as i32);
            assert_eq!(plan.config.grid_dim, (32u32.div_ceil(plan.tile.bq as u32), nh as u32, 1));
            assert_eq!(plan.config.shared_mem_bytes, shared);
            assert_eq!(plan.end, 4096);
            assert!(request.model_plan(lengths, options).is_err());
            assert!(request.model_plan_for_validation(Lengths { v: kv - 1, ..lengths }, options, true, 256).is_err());
        }
        assert!((Request { start: 0, queries: 32, nh: 36, nkv: 4, hd: 256, scale: 1.0 })
            .model_plan_for_validation(Lengths {
                q: 32 * 36 * 256, out: 32 * 36 * 256, k: 32 * 4 * 256, v: 32 * 4 * 256,
                gate: Some(2 * 32 * 36 * 256), step: 2,
            }, options, true, 256).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod hardware;
