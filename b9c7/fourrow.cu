#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
constexpr int packed_width = 2048 / 4;
constexpr int vocab_size = 49152;
constexpr int warps = 8;

__device__ void dot4(const int* inputs, const int* weights, const float* scales,
                     float* output, int word, int stride, int local_word) {
    const int lane = threadIdx.x % 32;
    int sums[4] = {};
    for (int k = lane; k < packed_width; k += 32) {
        const int weight = weights[word * packed_width + k];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            sums[r] = __dp4a(inputs[r * packed_width + k], weight, sums[r]);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        for (int delta = 16; delta > 0; delta /= 2)
            sums[r] += __shfl_down_sync(0xffffffff, sums[r], delta);
        if (lane == 0)
            output[r * stride + local_word] = static_cast<float>(sums[r]) * scales[word];
    }
}

__global__ void score_rows(const int* inputs, const int* weights, const float* scales,
                           float* output) {
    const int word = blockIdx.x * warps + threadIdx.x / 32;
    dot4(inputs, weights, scales, output, word, vocab_size, word);
}

constexpr int tile = 128;
constexpr int keep = 8;
__global__ void score_candidates(const int* inputs, const int* weights, const float* scales,
                                 float* values, int* ids) {
    __shared__ float scores[4][tile];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x * tile;
    for (int j = warp; j < tile; j += warps)
        dot4(inputs, weights, scales, &scores[0][0], first+j, tile, j);
    __syncthreads();
    if (warp >= 4) return;
    for (int k = 0; k < keep; ++k) {
        float best = -CUDART_INF_F;
        int idx = tile;
        for (int j = lane; j < tile; j += 32) {
            const float value = scores[warp][j];
            if (value > best || (value == best && j < idx)) {
                best = value;
                idx = j;
            }
        }
        for (int d = 16; d > 0; d /= 2) {
            const float other = __shfl_xor_sync(0xffffffff, best, d);
            const int pos = __shfl_xor_sync(0xffffffff, idx, d);
            if (other > best || (other == best && pos < idx)) {
                best = other;
                idx = pos;
            }
        }
        if (lane == 0) {
            const int off = (warp * (vocab_size / tile) + blockIdx.x) * keep + k;
            ids[off] = first + idx;
            values[off] = best;
            scores[warp][idx] = -CUDART_INF_F;
        }
        __syncwarp();
    }
}

}
extern "C" int fourrow(const int* inputs, const int* weights, const float* scales,
                        float* output, cudaStream_t stream) {
    score_rows<<<vocab_size / warps, 32 * warps, 0, stream>>>(inputs, weights, scales, output);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fourtop(const int* inputs, const int* weights, const float* scales,
                       float* values, int* ids, cudaStream_t stream) {
    score_candidates<<<vocab_size / tile, 32 * warps, 0, stream>>>(inputs,weights,scales,values,ids);
    return static_cast<int>(cudaGetLastError());
}
