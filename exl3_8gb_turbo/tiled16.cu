// SPDX-License-Identifier: Apache-2.0
// A nibble and its complement have opposite sums. Store half the 16
// possible signed sums for 6,144 channels, leaving a 512-channel tail.
// Each lookup bank is selected by the warp lane, independent of weights.
extern "C" __global__ void tiled_score(const u32* __restrict__ bits,
                                  const float* __restrict__ scales,
                                  const float* __restrict__ table,
                                  float* __restrict__ out) {
    __shared__ float tile[8 * 1536];
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < 8 * 1536; i += blockDim.x) {
        const int group = i / 8;
        const int column = group % 8;
        const int stripe = group / 256;
        const int slot = (group / 8) % 32;
        tile[(i % 8) * 1536 + stripe * 256 + column * 32 + slot] = table[16 * group + i % 8];
    }
    __syncthreads();
    const int warps = blockDim.x / 32;
    for (int row = blockIdx.x * warps + threadIdx.x / 32; row < V; row += gridDim.x * warps) {
        const u32* src = bits + row * (D / 32);
        float acc = 0.f;
        #pragma unroll
        for (int stripe = 0; stripe < 6; ++stripe) {
            u32 word = src[lane + stripe * 32];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned int nib = (word >> (4*j)) & 15u;
                unsigned int mask = 0u - (nib >> 3);
                unsigned int idx = (nib ^ mask) & 7u;
                float val = tile[idx * 1536 + stripe * 256 + j * 32 + lane];
                acc += __uint_as_float(__float_as_uint(val) ^ (mask << 31));
            }
        }
        if (lane < 16) {
            const int k = 192 + lane;
            u32 word = src[k];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc += table[(k * 8 + j) * 16 + ((word >> (4*j)) & 15u)];
        }
        acc = reduce(acc);
        if (!lane) out[row] = acc * scales[row];
    }
}
