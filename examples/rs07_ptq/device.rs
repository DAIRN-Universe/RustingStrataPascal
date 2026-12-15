#[allow(dead_code)]
#[path = "../../src/cuda/nvrtc.rs"]
mod nvrtc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::{fs, hash::{DefaultHasher, Hash, Hasher}, path::Path, sync::Arc};

pub struct Unpacker {
    pub stream: Arc<CudaStream>,
    pub kernel: CudaFunction,
}

impl Unpacker {
    pub fn new(ctx: Arc<CudaContext>, cache_root: &Path) -> Result<Self> {
        ensure!(ctx.compute_capability()? == (6,1), "requires SM 6.1");
        let version = nvrtc::version().context("NVRTC unavailable")?;
        ensure!(version == (12,9), "requires Lenovo NVRTC 12.9");
        ensure!(nvrtc::extra_opts().is_empty(), "use default NVRTC options");
        let source = include_str!("unpack.cu");
        let mut key = DefaultHasher::new();
        (source, "sm_61", version).hash(&mut key);
        let dir = cache_root.join("rs07-ptq");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{:016x}.cubin",key.finish()));
        let image = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let bytes = nvrtc::cubin(source,"sm_61")?;
                let tmp = path.with_extension(format!("{}.tmp",std::process::id()));
                let mut file = fs::File::create_new(&tmp)?;
                std::io::Write::write_all(&mut file,&bytes)?;
                fs::rename(tmp,&path)?;
                bytes
            }
            Err(e) => return Err(e.into()),
        };
        println!("cubin={}",path.display());
        let kernel = ctx.load_module(Ptx::from_binary(image))?.load_function("unpack")?;
        Ok(Self {stream:ctx.default_stream(),kernel})
    }

    /// Queue conversion of the first n blocks. Both buffers belong to this context.
    pub fn unpack(&self, src:&CudaSlice<u8>, dst:&mut CudaSlice<u8>, n:usize) -> Result<()> {
        ensure!(Arc::ptr_eq(src.context(),self.stream.context()) && Arc::ptr_eq(dst.context(),self.stream.context()),"wrong CUDA context");
        ensure!(n <= src.len()/28 && n <= dst.len()/36,"buffer too small");
        if n == 0 {return Ok(())}
        let cfg = LaunchConfig {grid_dim:(n.div_ceil(4).min(65535) as u32,1,1),block_dim:(128,1,1),shared_mem_bytes:0};
        let count = n as u64;
        unsafe {self.stream.launch_builder(&self.kernel).arg(src).arg(dst).arg(&count).launch(cfg)?;}
        Ok(())
    }
}
