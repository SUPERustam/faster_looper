#include <cuda_runtime.h>

namespace {
constexpr int packed_width = 2048 / 4;
constexpr int vocab_size = 49152;
constexpr int warps = 8;

__global__ void score_rows(const int* inputs, const int* weights, const float* scales,
                           float* output) {
    const int lane = threadIdx.x % 32;
    const int word = blockIdx.x * warps + threadIdx.x / 32;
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
            output[r * vocab_size + word] = static_cast<float>(sums[r]) * scales[word];
    }
}
}
extern "C" int fourrow(const int* inputs, const int* weights, const float* scales,
                        float* output, cudaStream_t stream) {
    score_rows<<<vocab_size / warps, 32 * warps, 0, stream>>>(inputs, weights, scales, output);
    return static_cast<int>(cudaGetLastError());
}
