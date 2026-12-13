// Adapted from ik_llama.cpp ggml/src/ggml-cuda/fattn-tile-f32.cu at
// 93fcd517074fc767d8c903beb89ebaf5be269fb7 (PRs #2142 and #2580).
// SPDX-License-Identifier: MIT
//
// Copyright (c) 2023-2024 The ggml authors (https://github.com/ggml-org/ggml/blob/master/AUTHORS)
// Copyright (c) 2023-2024 The llama.cpp authors (https://github.com/ggml-org/llama.cpp/blob/master/AUTHORS)
// Copyright (c) 2024-2025 The ik_llama.cpp authors (https://github.com/ikawrakow/ik_llama.cpp/blob/main/AUTHORS)
// Copyright (C) 2024 Iwan Kawrakow
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if STRATA_HIP || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 610) || K_MODE || V_MODE
#error Pascal tiled prefill requires the SM 6.1 FP16 KV CUDA profile
#endif

template<int HD, int BQ>
__device__ __forceinline__ void pascal_prefill(
    const float2* q, const u32* k, const u32* v, const float* qg, float2* out,
    const int* step, int queries, int nh, int nkv, float scale, int end) {
    constexpr int BK = PASCAL_PREFILL_BK, NW = PASCAL_PREFILL_THREADS / 32;
    constexpr int PAIRS = HD / 2, KP = PAIRS + 1, ROWS = BQ / NW, DIMS = PAIRS / 32;
    static_assert(BK == 32 && PAIRS % 32 == 0 && BQ % NW == 0, "incompatible Pascal prefill tile");

    extern __shared__ __align__(16) unsigned char pascal_shared[];
    auto* qs = reinterpret_cast<float2*>(pascal_shared);
    auto* probs = reinterpret_cast<float*>(qs + BQ * PAIRS);
    auto* kv = reinterpret_cast<u32*>(probs + BQ * BK);

    const int start = step[0];
    if (start < 0 || queries > end || start != end - queries) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t q0 = (size_t)blockIdx.x * BQ, h = blockIdx.y;
    const size_t kvh = h / (nh / nkv);
    const size_t remaining = (size_t)queries - q0;
    const size_t tile_queries = remaining < BQ ? remaining : BQ;
    const size_t tile_end = (size_t)start + tile_queries + q0;
    const size_t live_end = (size_t)end;
    const size_t kv_stride = (size_t)nkv * PAIRS;
    const size_t head_offset = kvh * PAIRS;
    for (int j = 0; j < ROWS; ++j) {
        const int r = warp + j * NW;
        for (int i = lane; i < PAIRS; i += 32) {
            qs[r * PAIRS + i] = (size_t)r < tile_queries
                ? q[((q0 + r) * nh + h) * PAIRS + i] : make_float2(0.0f, 0.0f);
        }
    }
    float maxima[ROWS], sums[ROWS] = {};
    float2 values[ROWS][DIMS] = {};
    #pragma unroll
    for (int j = 0; j < ROWS; ++j) maxima[j] = -INFINITY;
    __syncthreads();

    for (size_t k0 = 0; k0 < tile_end; k0 += BK) {
        // Each (warp, lane) loads aligned FP16 pairs for its assigned key rows.
        for (int row = warp; row < BK; row += NW) {
            const size_t key = k0 + row;
            for (int i = lane; i < PAIRS; i += 32) {
                kv[row * KP + i] = key < tile_end && key < live_end
                    ? k[key * kv_stride + head_offset + i] : 0u;
            }
        }
        __syncthreads();

        float scores[ROWS] = {};
        // At fixed i, lanes read distinct K rows from distinct banks.
        for (int i = 0; i < PAIRS; ++i) {
            const float2 key = ink_h2f2(kv[lane * KP + i]);
            #pragma unroll
            for (int j = 0; j < ROWS; ++j) {
                const int r = warp + j * NW;
                const float2 query = qs[r * PAIRS + i];
                scores[j] = fmaf(query.x, key.x, scores[j]);
                scores[j] = fmaf(query.y, key.y, scores[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < ROWS; ++j) {
            const int r = warp + j * NW;
            const size_t key = k0 + lane;
            const bool visible = (size_t)r < tile_queries && key < live_end && key <= (size_t)start + q0 + r;
            const float score = visible ? scores[j] * scale : -INFINITY;
            const float tile_max = warp_max(score);
            float weight = 0.0f;
            if (tile_max != -INFINITY) {
                const float next_max = fmaxf(maxima[j], tile_max);
                const float alpha = maxima[j] == -INFINITY ? 0.0f : expf(maxima[j] - next_max);
                weight = visible ? expf(score - next_max) : 0.0f;
                sums[j] = fmaf(alpha, sums[j], weight);
                #pragma unroll
                for (int i = 0; i < DIMS; ++i) {
                    values[j][i].x *= alpha;
                    values[j][i].y *= alpha;
                }
                maxima[j] = next_max;
            }
            probs[r * BK + lane] = weight;
        }
        __syncthreads();

        for (int row = warp; row < BK; row += NW) {
            const size_t key = k0 + row;
            for (int i = lane; i < PAIRS; i += 32) {
                kv[row * KP + i] = key < tile_end && key < live_end
                    ? v[key * kv_stride + head_offset + i] : 0u;
            }
        }
        __syncthreads();

        for (int row = 0; row < BK; ++row) {
            #pragma unroll
            for (int i = 0; i < DIMS; ++i) {
                const float2 value = ink_h2f2(kv[row * KP + 32 * i + lane]);
                #pragma unroll
                for (int j = 0; j < ROWS; ++j) {
                    const float w = probs[(warp + j * NW) * BK + row];
                    if (w != 0.0f) {
                        values[j][i].x = fmaf(w, value.x, values[j][i].x);
                        values[j][i].y = fmaf(w, value.y, values[j][i].y);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int r = warp + j * NW;
        if ((size_t)r >= tile_queries) continue; // Same for all lanes in the warp.
        const float denom = warp_sum(sums[j]);
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        const size_t head = (q0 + r) * nh + h;
        #pragma unroll
        for (int i = 0; i < DIMS; ++i) {
            const int pair = 32 * i + lane;
            float2 result = make_float2(values[j][i].x * inv, values[j][i].y * inv);
            if (qg) {
                const size_t d = head * 2 * HD + HD + 2 * pair;
                result.x *= sigmoid(qg[d]);
                result.y *= sigmoid(qg[d + 1]);
            }
            out[head * PAIRS + pair] = result;
        }
    }
}

#define DEF_PASCAL_PREFILL(HD, BQ) \
    extern "C" __global__ void __launch_bounds__(PASCAL_PREFILL_THREADS) attn_prefill_pascal_##HD( \
        const float2* q, const u32* k, const u32* v, const float* qg, float2* out, \
        const int* step, int queries, int nh, int nkv, float scale, int end) { \
        pascal_prefill<HD, BQ>(q, k, v, qg, out, step, queries, nh, nkv, scale, end); \
    }

template<int SEG>
__device__ __forceinline__ void pascal_prefill_segmented(
    const float2* q, const u32* k, const u32* v, const float* qg, float2* out,
    const int* step, int queries, int nh, int nkv, float scale, int end) {
    constexpr int HD = 256, BQ = 16, SP = SEG / 2;
    constexpr int BK = PASCAL_PREFILL_BK, NW = PASCAL_PREFILL_THREADS / 32;
    constexpr int PAIRS = HD / 2, KP = SP + 1, ROWS = BQ / NW, DIMS = PAIRS / 32;
    static_assert(BK == 32 && PAIRS % 32 == 0 && BQ % NW == 0, "incompatible Pascal prefill tile");

    extern __shared__ __align__(16) unsigned char pascal_shared[];
    auto* qs = reinterpret_cast<float2*>(pascal_shared);
    auto* probs = reinterpret_cast<float*>(qs + BQ * SP);
    auto* kv = reinterpret_cast<u32*>(probs + BQ * BK);

    const int start = step[0];
    if (start < 0 || queries > end || start != end - queries) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t q0 = (size_t)blockIdx.x * BQ, h = blockIdx.y;
    const size_t kvh = h / (nh / nkv);
    const size_t remaining = (size_t)queries - q0;
    const size_t tile_queries = remaining < BQ ? remaining : BQ;
    const size_t tile_end = (size_t)start + tile_queries + q0;
    const size_t live_end = (size_t)end;
    const size_t kv_stride = (size_t)nkv * PAIRS;
    const size_t head_offset = kvh * PAIRS;
    float maxima[ROWS], sums[ROWS] = {};
    float2 values[ROWS][DIMS] = {};
    #pragma unroll
    for (int j = 0; j < ROWS; ++j) maxima[j] = -INFINITY;

    for (size_t k0 = 0; k0 < tile_end; k0 += BK) {
        float scores[ROWS] = {};
        // Keep the FP32 dot products live across all segments before scaling.
        for (int pair0 = 0; pair0 < PAIRS; pair0 += SP) {
            for (int j = 0; j < ROWS; ++j) {
                const int r = warp + j * NW;
                for (int i = lane; i < SP; i += 32) {
                    qs[r * SP + i] = (size_t)r < tile_queries
                        ? q[((q0 + r) * nh + h) * PAIRS + pair0 + i] : make_float2(0.0f, 0.0f);
                }
            }
            for (int row = warp; row < BK; row += NW) {
                const size_t key = k0 + row;
                for (int i = lane; i < SP; i += 32) {
                    kv[row * KP + i] = key < tile_end
                        ? k[key * kv_stride + head_offset + pair0 + i] : 0u;
                }
            }
            __syncthreads();
            for (int i = 0; i < SP; ++i) {
                const float2 key = ink_h2f2(kv[lane * KP + i]);
                #pragma unroll
                for (int j = 0; j < ROWS; ++j) {
                    const float2 query = qs[(warp + j * NW) * SP + i];
                    scores[j] = fmaf(query.x, key.x, scores[j]);
                    scores[j] = fmaf(query.y, key.y, scores[j]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < ROWS; ++j) {
            const int r = warp + j * NW;
            const size_t key = k0 + lane;
            const bool visible = (size_t)r < tile_queries && key < live_end && key <= (size_t)start + q0 + r;
            const float score = visible ? scores[j] * scale : -INFINITY;
            const float tile_max = warp_max(score);
            float weight = 0.0f;
            if (tile_max != -INFINITY) {
                const float next_max = fmaxf(maxima[j], tile_max);
                const float alpha = maxima[j] == -INFINITY ? 0.0f : expf(maxima[j] - next_max);
                weight = visible ? expf(score - next_max) : 0.0f;
                sums[j] = fmaf(alpha, sums[j], weight);
                #pragma unroll
                for (int i = 0; i < DIMS; ++i) {
                    values[j][i].x *= alpha;
                    values[j][i].y *= alpha;
                }
                maxima[j] = next_max;
            }
            probs[r * BK + lane] = weight;
        }
        __syncthreads();

        // All V segments consume the same tile weights and online normalizer.
        #pragma unroll
        for (int pair0 = 0; pair0 < PAIRS; pair0 += SP) {
            for (int row = warp; row < BK; row += NW) {
                const size_t key = k0 + row;
                for (int i = lane; i < SP; i += 32) {
                    kv[row * KP + i] = key < tile_end
                        ? v[key * kv_stride + head_offset + pair0 + i] : 0u;
                }
            }
            __syncthreads();
            for (int row = 0; row < BK; ++row) {
                #pragma unroll
                for (int i = 0; i < SP / 32; ++i) {
                    const float2 value = ink_h2f2(kv[row * KP + 32 * i + lane]);
                    #pragma unroll
                    for (int j = 0; j < ROWS; ++j) {
                        const float weight = probs[(warp + j * NW) * BK + row];
                        auto& acc = values[j][pair0 / 32 + i];
                        if (weight != 0.0f) {
                            acc.x = fmaf(weight, value.x, acc.x);
                            acc.y = fmaf(weight, value.y, acc.y);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int r = warp + j * NW;
        if ((size_t)r >= tile_queries) continue; // Same for all lanes in the warp.
        const float denom = warp_sum(sums[j]);
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        const size_t head = (q0 + r) * nh + h;
        #pragma unroll
        for (int i = 0; i < DIMS; ++i) {
            const int pair = 32 * i + lane;
            float2 result = make_float2(values[j][i].x * inv, values[j][i].y * inv);
            if (qg) {
                const size_t d = head * 2 * HD + HD + 2 * pair;
                result.x *= sigmoid(qg[d]);
                result.y *= sigmoid(qg[d + 1]);
            }
            out[head * PAIRS + pair] = result;
        }
    }
}

// Same one-head position splits and partial ABI as attn_decode_256.
template<int SEG>
__device__ __forceinline__ void pascal_decode_segmented(
    const float* q, const u16* k, const u16* v, float* part, const int* step,
    int nh, int nkv, float scale) {
    constexpr int HD = 256, NW = PASCAL_PREFILL_THREADS / 32, C = 32, J = C / NW;
    const int head = blockIdx.x, kvh = head / (nh / nkv);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int npos = step[0] + 1, splits = gridDim.y;
    const int per_split = max((npos + splits - 1) / splits, 16);
    const int p0 = blockIdx.y * per_split, p1 = min(npos, p0 + per_split);
    float* partial = part + ((size_t)head * splits + blockIdx.y) * (HD + 2);
    if (p0 >= p1) {
        for (int i = threadIdx.x; i < HD + 2; i += blockDim.x)
            partial[i] = i == HD ? -INFINITY : 0.0f;
        return;
    }

    extern __shared__ float segment_workspace[];
    __shared__ float weights[C], rescale;
    float values[HD / 32] = {};
    float maximum = -INFINITY, sum = 0.0f;
    for (int start = p0; start < p1; start += C) {
        float scores[J] = {};
        #pragma unroll
        for (int d0 = 0; d0 < HD; d0 += SEG) {
            if (threadIdx.x < SEG) segment_workspace[threadIdx.x] = q[head * HD + d0 + threadIdx.x];
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const int pos = start + warp * J + j;
                if (pos < p1) {
                    const size_t row = ((size_t)pos * nkv + kvh) * HD;
                    #pragma unroll
                    for (int i = lane; i < SEG; i += 32)
                        scores[j] = fmaf(segment_workspace[i], h2f(k[row + d0 + i]), scores[j]);
                }
            }
            __syncthreads();
        }
        constexpr int L = 32 / J;
        const float score = warp_sum_scatter<J>(scores);
        if (lane % L == 0) {
            const int key = warp * J + lane / L;
            weights[key] = start + key < p1 ? score * scale : -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            const float score = weights[lane];
            const float next = fmaxf(maximum, warp_max(score));
            const float weight = expf(score - next);
            const float alpha = expf(maximum - next);
            sum = fmaf(alpha, sum, warp_sum(weight));
            maximum = next;
            if (lane == 0) rescale = alpha;
            weights[lane] = weight;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < HD / 32; ++i) values[i] *= rescale;
        #pragma unroll
        for (int d0 = 0; d0 < HD; d0 += SEG) {
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const int key = warp * J + j;
                if (start + key < p1) {
                    const size_t row = ((size_t)(start + key) * nkv + kvh) * HD;
                    #pragma unroll
                    for (int i = 0; i < SEG / 32; ++i) {
                        auto& acc = values[d0 / 32 + i];
                        acc = fmaf(weights[key], h2f(v[row + d0 + 32 * i + lane]), acc);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reuse one segment of shared memory per warp to combine its V accumulators.
    #pragma unroll
    for (int d0 = 0; d0 < HD; d0 += SEG) {
        #pragma unroll
        for (int i = 0; i < SEG / 32; ++i)
            segment_workspace[warp * SEG + 32 * i + lane] = values[d0 / 32 + i];
        __syncthreads();
        if (threadIdx.x < SEG) {
            float value = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w)
                value += segment_workspace[w * SEG + threadIdx.x];
            partial[d0 + threadIdx.x] = value;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[HD] = maximum;
        partial[HD + 1] = sum;
    }
}

#define DEF_PASCAL_SEGMENT(SEG) \
    extern "C" __global__ void __launch_bounds__(PASCAL_PREFILL_THREADS) attn_prefill_pascal_256_s##SEG( \
        const float2* q, const u32* k, const u32* v, const float* qg, float2* out, \
        const int* step, int queries, int nh, int nkv, float scale, int end) { \
        pascal_prefill_segmented<SEG>(q, k, v, qg, out, step, queries, nh, nkv, scale, end); \
    } \
    extern "C" __global__ void __launch_bounds__(PASCAL_PREFILL_THREADS) attn_decode_pascal_256_s##SEG(ATT_ARGS) { \
        pascal_decode_segmented<SEG>(q, kc, vc, part, step, nh, nkv, scale); \
    }
