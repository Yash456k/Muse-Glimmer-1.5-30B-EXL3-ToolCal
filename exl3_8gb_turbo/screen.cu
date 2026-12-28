// SPDX-License-Identifier: Apache-2.0
// Muse Glimmer 1.5, 6656 hidden channels and 202048 valid vocabulary IDs.
constexpr int D = 6656, V = 202048, THREADS = 256;
using u16 = unsigned short;
using u32 = unsigned int;

__device__ __forceinline__ float fp(u16 bits) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ __forceinline__ float reduce(float x) {
    #pragma unroll
    for (int s = 16; s; s >>= 1)
        x += __shfl_down_sync(0xffffffff, x, s);
    return x;
}

extern "C" __global__ void pack(const u16* weights, u32* bits) {
    int i = THREADS * blockIdx.x + threadIdx.x;
    u32 word = __ballot_sync(0xffffffff, fp(weights[i]) >= 0.f);
    if (!(i & 31)) bits[i / 32] = word;
}

// Each column of 16 entries enumerates signs for four adjacent activations.
extern "C" __global__ void lut(const u16* x, float* table) {
    int i = THREADS * blockIdx.x + threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = fp(x[(i / 16) * 4 + j]);
        sum += (i & (1 << j)) ? a : -a;
    }
    table[i] = sum;
}

// Each warp reuses one packed vocabulary row for up to four queries.
extern "C" __global__ void score(const u32* __restrict__ bits, const float* scales,
                                const float* __restrict__ table, float* out, int q) {
    int row = (blockIdx.x * THREADS + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    const int base = 4 * blockIdx.y;
    float acc[4] = {};
    #pragma unroll
    for (int j = lane; j < D / 32; j += 32) {
        u32 word = bits[row * (D / 32) + j];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int k = (8 * j + p) * 16 + ((word >> (4 * p)) & 15);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                if (base + r < q) acc[r] += table[(base + r) * D * 4 + k];
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (base + r < q) {
            float sum = reduce(acc[r]);
            if (!lane) out[(base + r) * V + row] = sum * scales[row];
        }
    }
}

// X[q,D] @ W[unique,D]^T, with the gather fused into the multiply.
// One CTA per unique token. Only this first loop accesses mapped host rows.
// Shared memory keeps the whole 13 KiB row available across all queries.
// Each query uses the same FP32 summation order as the single-row kernel.
extern "C" __global__ void project(const u32* __restrict__ host, const long long* ids,
                                  const u16* x, float* out, int q) {
    __shared__ u32 row[D / 2];
    __shared__ float partial[8];
    const int t = threadIdx.x;
    const long long id = ids[blockIdx.x];
    if (id < 0 || id >= V) return;
    const u32* src = host + id * (D / 2);
    #pragma unroll
    for (int j = t; j < D / 2; j += THREADS) row[j] = src[j];
    __syncthreads();
    for (int r = 0; r < q; ++r) {
        float sum = 0.f;
        #pragma unroll
        for (int j = t; j < D / 2; j += THREADS) {
            u32 w = row[j];
            sum += fp(w) * fp(x[r * D + 2 * j]);
            sum += fp(w >> 16) * fp(x[r * D + 2 * j + 1]);
        }
        sum = reduce(sum);
        if (!(t & 31)) partial[t / 32] = sum;
        __syncthreads();
        if (t < 32) {
            float dot = reduce(t < 8 ? partial[t] : 0.f);
            if (!t) out[r * gridDim.x + blockIdx.x] = dot;
        }
        __syncthreads();
    }
}

// topk is sorted, so only a tie spanning positions k-1 and k can change
// membership. Resolve such rare rows in ID order without a host round trip.
extern "C" __global__ void fix_ties(const float* scores, const float* values, long long* ids, int k) {
    if (threadIdx.x != 0) return;
    int start = blockIdx.x * (k + 1);
    float cutoff = values[start + k];
    if (values[start + k - 1] != cutoff) return;
    int i = k - 1;
    while (i > 0 && values[start + i - 1] == cutoff) --i;
    for (int j = 0; j < V && i < k; ++j) {
        if (scores[blockIdx.x * V + j] == cutoff) ids[start + i++] = j;
    }
}
