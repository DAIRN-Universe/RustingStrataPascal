mod device;

use anyhow::{Result, ensure};
use cudarc::driver::{CudaContext, sys::CUfunction_attribute as Attr};
use rusting_strata::quant::{dequant_row,GgmlType};
use std::{path::PathBuf,time::Instant};

/// Enumerate base-3 tuples before encoding, so the expected bytes do not
/// depend on the decoder's reciprocal/truncation arithmetic.
fn fixture() -> (Vec<u8>, Vec<u8>) {
    let mut src = vec![0;243*28];
    let mut dst = vec![0;243*36];
    for (i,(p,q)) in src.chunks_exact_mut(28).zip(dst.chunks_exact_mut(36)).enumerate() {
        let scale = [0x3c00u16,0xb555,0x0001,0x7bff,0x8000][i%5].to_le_bytes();
        p[26..].copy_from_slice(&scale);
        q[..2].copy_from_slice(&scale);
        q[18..20].copy_from_slice(&scale);
        for (start,width,digits,base) in [(0,16,5,0),(16,8,5,80),(24,2,4,120)] {
            for j in 0..width {
                let radix = 3usize.pow(digits as u32);
                let tuple = (i+37*(start+j))%radix;
                p[start+j] = (256*tuple).div_ceil(radix) as u8;
                let mut value = tuple;
                for d in (0..digits).rev() {
                    let k = base+d*width+j;
                    q[k/64*18+2+k%64/4] |= ((value%3) as u8) << (2*(k%4));
                    value /= 3;
                }
            }
        }
        let mut a = [0.;128];
        let mut b = [0.;128];
        dequant_row(GgmlType::PTQ1_0,p,&mut a);
        dequant_row(GgmlType::Q2_0,q,&mut b);
        assert_eq!(a,b,"block {i}");
    }
    (src,dst)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let (p,q) = fixture();
    if mode == "fixture" {
        let dir = PathBuf::from(args.next().expect("fixture directory"));
        std::fs::write(dir.join("ptq.bin"),p)?;
        std::fs::write(dir.join("q2.bin"),q)?;
        return Ok(())
    }
    ensure!(mode=="bench" || mode=="verify","use fixture DIR | verify CACHE | bench CACHE BLOCKS");
    let cache = PathBuf::from(args.next().expect("cache root"));
    let ctx = CudaContext::new(0)?;
    let gpu = device::Unpacker::new(ctx.clone(),&cache)?;
    let stream = &gpu.stream;
    verify(&gpu,&p,&q)?;
    if mode=="verify" {return Ok(())}
    let n:usize = args.next().expect("block count").parse()?;
    ensure!(n>0 && n<=isize::MAX as usize/36,"invalid size");
    let packed:Vec<_> = p.iter().copied().cycle().take(28*n).collect();
    let expanded:Vec<_> = q.iter().copied().cycle().take(36*n).collect();
    // Both DMA paths start with populated, page-locked host buffers.
    let mut host_ptq = unsafe { ctx.alloc_pinned::<u8>(packed.len())? };
    let mut host_q2 = unsafe { ctx.alloc_pinned::<u8>(expanded.len())? };
    host_ptq.as_mut_slice()?.copy_from_slice(&packed);
    host_q2.as_mut_slice()?.copy_from_slice(&expanded);
    let mut dst = stream.alloc_zeros::<u8>(36*n)?;
    stream.synchronize()?;
    let before = ctx.mem_get_info()?.0;
    let mut src = stream.alloc_zeros::<u8>(28*n)?;
    stream.synchronize()?;
    let after = ctx.mem_get_info()?.0;
    println!("blocks={n} staging_bytes={} free_delta={} regs={} shared_bytes={} local_bytes={}",
        28*n,before as i128-after as i128,gpu.kernel.get_attribute(Attr::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
        gpu.kernel.get_attribute(Attr::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,gpu.kernel.get_attribute(Attr::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?);
    stream.memcpy_htod(&host_ptq,&mut src)?;
    gpu.unpack(&src,&mut dst,n)?;
    ensure!(stream.clone_dtoh(&dst)?==expanded,"benchmark fixture mismatch");
    let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let begin = ctx.new_event(flags)?;
    let end = ctx.new_event(flags)?;
    begin.record(stream)?;
    for _ in 0..100 {
        gpu.unpack(&src, &mut dst, n)?;
    }
    end.record(stream)?;
    end.synchronize()?;
    let kernel_ms = begin.elapsed_ms(&end)? as f64 / 100.;
    println!("stream_unpack_us={:.3} output_GB_s={:.3}", kernel_ms*1000., 36.*n as f64/kernel_ms/1e6);
    let mut samples = [Vec::new(),Vec::new(),Vec::new()];
    for round in 0..22 {
        for offset in 0..3 {
            let case = (round+offset)%3;
            let start = Instant::now();
            if case==0 { stream.memcpy_htod(&host_q2,&mut dst)?; }
            else {
                if case==1 {stream.memcpy_htod(&host_ptq,&mut src)?;}
                gpu.unpack(&src,&mut dst,n)?;
            }
            stream.synchronize()?;
            if round>=2 {samples[case].push(start.elapsed().as_secs_f64());}
        }
    }
    for (name,mut times) in ["q2_h2d","ptq_h2d_unpack","unpack"].into_iter().zip(samples) {
        times.sort_by(f64::total_cmp);
        let median=(times[9]+times[10])/2.;
        println!("{name} median_us={:.3} output_GB_s={:.3}",median*1e6,36.0*n as f64/median/1e9);
    }
    Ok(())
}

#[test]
fn exhaustive_fixture() { fixture(); }

fn verify(gpu:&device::Unpacker,p:&[u8],q:&[u8]) -> Result<()> {
    let stream=&gpu.stream;
    let src = stream.clone_htod(p)?;
    let mut dst = stream.alloc_zeros::<u8>(q.len())?;
    for n in [0,1,3,4,5,243,17] {
        stream.memcpy_htod(&vec![0xff;q.len()],&mut dst)?;
        gpu.unpack(&src,&mut dst,n)?;
        let out = stream.clone_dtoh(&dst)?;
        ensure!(out[..36*n]==q[..36*n] && out[36*n..].iter().all(|&b|b==255),"GPU mismatch at n={n}");
    }
    println!("verified all 243 five-trit and 81 four-trit tuples per position");
    Ok(())
}

#[test]
#[ignore = "requires Lenovo SM 6.1"]
fn gpu_exhaustive() -> Result<()> {
    let (p,q)=fixture();
    let cache=PathBuf::from(std::env::var_os("XDG_CACHE_HOME").expect("revision cache"));
    verify(&device::Unpacker::new(CudaContext::new(0)?,&cache)?,&p,&q)
}
