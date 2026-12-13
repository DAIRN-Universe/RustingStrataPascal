// One warp writes the 32 payload bytes of a pair of contiguous Q2_0 blocks.
template<unsigned power>
__device__ unsigned digit(unsigned byte) {
    return (((byte * power) & 255u) * 3u) >> 8;
}

extern "C" __global__ void unpack(const unsigned char *src, unsigned char *dst,
                                  unsigned long long count) {
    const unsigned lane = threadIdx.x & 31;
    for (unsigned long long i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
         i < count; i += gridDim.x * (blockDim.x / 32)) {
        const unsigned char *b = src + 28*i;
        unsigned char *q = dst + 36*i + 18*(lane / 16);
        unsigned packed = 0;
        if (lane < 30) {
            const unsigned group = lane < 20 ? lane / 4 : (lane - 20) / 2;
            const unsigned offset = lane < 20 ? 4*(lane % 4) : 16 + 4*(lane % 2);
            const unsigned powers[] = {1, 3, 9, 27, 81};
            const unsigned power = powers[group];
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                packed |= ((((b[offset+j] * power) & 255u) * 3u) >> 8) << (2*j);
        } else {
            const unsigned power = lane == 30 ? 1 : 9;
            unsigned a = b[24]*power, c = b[25]*power;
            packed = digit<1>(a) | (digit<1>(c)<<2) | (digit<3>(a)<<4) | (digit<3>(c)<<6);
        }
        q[2 + lane % 16] = packed;
        if ((lane % 16) < 2) q[lane % 16] = b[26 + lane % 16];
    }
}
