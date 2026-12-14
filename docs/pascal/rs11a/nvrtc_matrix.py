#!/usr/bin/env python3
import concurrent.futures
import ctypes
import json
import os
import struct
import subprocess
import time

NVRTC_LIB = "/opt/cuda/nvrtc-12.4/lib/libnvrtc.so.12"
REPO = "/home/svininykh-av/DAIRN/RustingStrata-pascal-native"
OUT_JSON = "/home/svininykh-av/DAIRN/RustingStrata/.rs11a-recovery/nvrtc-matrix.json"

LUT_HEADER = """
__device__ const unsigned long long iq2xs_grid[512] = {0};
__device__ const unsigned long long iq2xxs_grid[256] = {0};
__device__ const unsigned long long iq2s_grid[1024] = {0};
__device__ const unsigned long long iq1s_grid[2048] = {0};
__device__ const unsigned int iq3xxs_grid[256] = {0};
__device__ const unsigned int iq3s_grid[512] = {0};
__device__ const unsigned char ksigns_iq2xs[128] = {0};
__device__ const signed char kvalues_iq4nl[16] = {0};
__device__ const float tq_lut[4096] = {0};
"""

KEY_KERNELS = [
    "attn_prefill_64",
    "attn_prefill_128",
    "attn_prefill_256",
    "attn_decode_128",
    "attn_decode_256",
    "attn_decode_gqa_128",
    "gemv_q4_k",
    "moe_gemv_q4_k",
    "moe_route",
    "moe_combine",
]

def build_source(kernels_cu: str, gemm_tc: bool, mma_fma: bool) -> str:
    defines = (
        "#define LLAMA_Q8 0\n"
        "#define KV_MODE 0\n"
        "#define K_MODE 0\n"
        "#define V_MODE 0\n"
        "#define TQ_KBITS 0\n"
        "#define TQ_VBITS 0\n"
        f"#define GEMM_TC {int(gemm_tc)}\n"
        "#define GEMM_BM 64\n"
        "#define GEMM_BK 64\n"
        "#define GEMM_MIN_BLOCKS 1\n"
        "#define GEMV_LOADW 0\n"
        "#define FA_BQ 64\n"
        "#define FA_BK 32\n"
        "#define STRATA_HIP 0\n"
    )
    src = LUT_HEADER + defines + kernels_cu
    if mma_fma:
        src = "#define MMA_FMA 1\n" + src
    return src

def parse_cubin_elf(cubin: bytes) -> dict:
    # Minimal ELF64 parser for CUBIN .text.<fn>, .nv.shared.<fn>, .nv.info.<fn>
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", cubin, off)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_info))
    str_off, str_size = sections[e_shstrndx][2], sections[e_shstrndx][3]
    shstr = cubin[str_off:str_off + str_size]

    def get_name(idx: int) -> str:
        end = shstr.find(b"\x00", idx)
        return shstr[idx:end].decode("ascii", errors="replace")

    sec_map = {get_name(s[0]): s for s in sections}
    text_count = sum(1 for n in sec_map if n.startswith(".text."))
    kernels = {}
    for k in KEY_KERNELS:
        info = {}
        if f".text.{k}" in sec_map:
            info["text_bytes"] = sec_map[f".text.{k}"][3]
        if f".nv.shared.{k}" in sec_map:
            info["shared_bytes"] = sec_map[f".nv.shared.{k}"][3]
        else:
            info["shared_bytes"] = 0
        if f".nv.local.{k}" in sec_map:
            info["local_bytes"] = sec_map[f".nv.local.{k}"][3]
        else:
            info["local_bytes"] = 0
        # Parse .nv.info.<k> for EIATTR_REGCOUNT (attr=0x2f, fmt=0x04)
        if f".nv.info.{k}" in sec_map:
            _, _, ioff, isize, _ = sec_map[f".nv.info.{k}"]
            pos = 0
            data = cubin[ioff:ioff + isize]
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 0x04:
                    if pos + val_or_sz <= len(data):
                        if attr == 0x2F and val_or_sz == 4:
                            info["regs"] = struct.unpack_from("<I", data, pos)[0]
                        elif attr == 0x0A and val_or_sz == 8:  # EIATTR_MIN_STACK_SIZE
                            info["min_stack"] = struct.unpack_from("<II", data, pos)[1]
                    pos += (val_or_sz + 3) & ~3
        kernels[k] = info
    return {"cubin_bytes": len(cubin), "kernel_count": text_count, "kernels": kernels}

def compile_one(task: tuple) -> tuple:
    label, rev, arch, gemm_tc, mma_fma, kernels_cu = task
    lib = ctypes.CDLL(NVRTC_LIB)
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    src = build_source(kernels_cu, gemm_tc, mma_fma).encode("utf-8")
    prog = ctypes.c_void_p()
    t0 = time.time()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"kernels.cu", 0, None, None)
    if rc != 0:
        return (label, rev, arch, {"status": "CREATE_FAIL", "rc": rc})
    opts = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"-std=c++17")
    rc = lib.nvrtcCompileProgram(prog, 2, opts)
    elapsed = time.time() - t0
    if rc != 0:
        lsz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
        buf = ctypes.create_string_buffer(max(1, lsz.value))
        lib.nvrtcGetProgramLog(prog, buf)
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        return (label, rev, arch, {"status": "COMPILE_FAIL", "rc": rc, "elapsed_s": round(elapsed, 2), "log": buf.value.decode(errors="replace")[:2000]})
    csz = ctypes.c_size_t()
    lib.nvrtcGetCUBINSize(prog, ctypes.byref(csz))
    cbuf = ctypes.create_string_buffer(csz.value)
    lib.nvrtcGetCUBIN(prog, cbuf)
    cubin = cbuf.raw
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    parsed = parse_cubin_elf(cubin)
    parsed["status"] = "PASS"
    parsed["elapsed_s"] = round(elapsed, 2)
    return (label, rev, arch, parsed)

def main():
    up_cu = subprocess.check_output(["git", "-C", REPO, "show", "cf011c88:src/cuda/kernels.cu"]).decode("utf-8")
    rs_cu = subprocess.check_output(["git", "-C", REPO, "show", "e030514c:src/cuda/kernels.cu"]).decode("utf-8")

    tasks = [
        ("rs11a", "e030514c", "sm_61", False, True, rs_cu),
    ]
    for arch, tc, fma in [
        ("sm_70", True, False),
        ("sm_75", False, False),
        ("sm_80", False, False),
        ("sm_86", False, False),
        ("sm_89", False, False),
        ("sm_90", False, False),
    ]:
        tasks.append(("upstream", "cf011c88", arch, tc, fma, up_cu))
        tasks.append(("rs11a", "e030514c", arch, tc, fma, rs_cu))

    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for label, rev, arch, res in pool.map(compile_one, tasks):
            print(f"[{label}:{rev}] {arch}: {res['status']} ({res.get('elapsed_s')}s, {res.get('cubin_bytes', 0)} B, {res.get('kernel_count', 0)} kernels)", flush=True)
            results.setdefault(arch, {})[label] = res
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {OUT_JSON}")

if __name__ == "__main__":
    main()
