"""Check the Rust fixture and host-executed kernel indexing against pinned PrismML C."""
import ctypes
import hashlib
import pathlib
import subprocess
import sys
import tempfile

fixture, reference = map(pathlib.Path, sys.argv[1:])
data = reference.read_bytes()
if hashlib.sha256(data).hexdigest() != "ef8484e699e9b4c514967c04c53946ecd8bc7d70b6a4c30f303273359185fd20":
    raise ValueError("expected ggml-quants.c from PrismML cefef7c9")
source = data.decode()
header = """
#include <stdint.h>
#include <assert.h>
#include <stddef.h>
#define GGML_RESTRICT
#define GGML_FP16_TO_FP32(d) ((float)(d))
#define QK_PTQ1_0 128
#define QK2_0 64
typedef struct { uint8_t qs[24], qh[2]; _Float16 d; } block_ptq1_0;
typedef struct { _Float16 d; uint8_t qs[16]; } block_q2_0;
"""
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    lines = [header, next(line for line in source.splitlines()
                          if line.startswith("static const size_t ptq1_0_stages"))]
    for fmt in ("ptq1_0", "q2_0"):
        start = source.index(f"void dequantize_row_{fmt}(")
        lines.append(source[start:source.index("\n}", start) + 2])
    subprocess.run(["gcc", "-x", "c", "-shared", "-fPIC", "-o", tmp/"ref.so", "-"],
                   input="\n".join(lines), text=True, check=True)
    ref = ctypes.CDLL(str(tmp/"ref.so"))
    p = (fixture/"ptq.bin").read_bytes()
    q = (fixture/"q2.bin").read_bytes()
    count = 243
    if (len(p), len(q)) != (28*count, 36*count):
        raise ValueError("incomplete fixture")
    def decode(fn, blob):
        out = (ctypes.c_float * (count*128))()
        fn(blob, out, ctypes.c_int64(len(out)))
        return bytes(out)
    if decode(ref.dequantize_row_ptq1_0, p) != decode(ref.dequantize_row_q2_0, q):
        raise ValueError("PrismML dequantization mismatch")

    # Exercise actual kernel byte arithmetic on Acer, including the grid-stride loop.
    wrapper = """
#define __global__
#define __device__
struct Dim { unsigned x; };
static Dim blockIdx, blockDim{128}, gridDim{2}, threadIdx;
#include "unpack.cu"
extern "C" void emulate(const unsigned char *p, unsigned char *q, unsigned n) {
    for (blockIdx.x=0; blockIdx.x<gridDim.x; ++blockIdx.x)
        for (threadIdx.x=0; threadIdx.x<blockDim.x; ++threadIdx.x)
            unpack(p,q,n);
}
"""
    subprocess.run(["g++", "-x", "c++", "-shared", "-fPIC", "-I",
                    pathlib.Path(__file__).resolve().parent, "-o", tmp/"kernel.so", "-"],
                   input=wrapper, text=True, check=True)
    out = ctypes.create_string_buffer(len(q))
    ctypes.CDLL(str(tmp/"kernel.so")).emulate(p, out, count)
    if out.raw != q:
        raise ValueError("host kernel byte mismatch")
print("PASS: 31,104 weights, PrismML C reference and host kernel byte comparison")
