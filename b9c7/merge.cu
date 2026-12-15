#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <limits.h>

namespace {
constexpr int inputs = 384 * 8;
struct Entry { float score; int token; int pos; };
__device__ Entry best(Entry a, Entry b) {
    return (b.score > a.score || (b.score == a.score && b.token < a.token)) ? b : a;
}
__device__ Entry warp_best(Entry a) {
    for (int d = 16; d; d >>= 1) {
        Entry b = {__shfl_xor_sync(0xffffffff, a.score, d),
                   __shfl_xor_sync(0xffffffff, a.token, d),
                   __shfl_xor_sync(0xffffffff, a.pos, d)};
        a = best(a, b);
    }
    return a;
}
__global__ void finish(const float* scores, const int* ids, const __nv_bfloat16* h,
                       const __nv_bfloat16* weights, long long* draft,
                       int* audit_ids, __nv_bfloat16* audit_values) {
    __shared__ float vals[inputs];
    __shared__ int tokens[inputs];
    __shared__ Entry leaders[8];
    __shared__ int chosen[8];
    __shared__ float exact[8];
    int row = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    for (int i=t; i<inputs; i+=blockDim.x) {
        vals[i] = scores[row*inputs+i];
        tokens[i] = ids[row*inputs+i];
    }
    __syncthreads();
    for (int k=0; k<8; ++k) {
        Entry e = {-CUDART_INF_F, INT_MAX, -1};
        for (int i=t; i<inputs; i+=blockDim.x)
            e = best(e, {vals[i],tokens[i],i});
        e = warp_best(e);
        if (!lane) leaders[warp] = e;
        __syncthreads();
        if (!warp) {
            Entry empty = {-CUDART_INF_F, INT_MAX, -1};
            e = warp_best(lane<8 ? leaders[lane] : empty);
            if (!lane) {
                chosen[k] = e.token;
                vals[e.pos] = -CUDART_INF_F;
            }
        }
        __syncthreads();
    }
    int id = chosen[warp];
    float sum = 0;
    for (int d=lane; d<2048; d+=32)
        sum += __bfloat162float(h[row*2048+d]) * __bfloat162float(weights[id*2048+d]);
    for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (!lane) {
        __nv_bfloat16 rounded = __float2bfloat16_rn(sum);
        exact[warp] = __bfloat162float(rounded);
        if (audit_ids) {
            audit_ids[row*8+warp] = id;
            audit_values[row*8+warp] = rounded;
        }
    }
    __syncthreads();
    if (!t) {
        Entry winner = {-CUDART_INF_F, INT_MAX, -1};
        for (int i=0; i<8; ++i) winner = best(winner,{exact[i],chosen[i],i});
        draft[row] = winner.token;
    }
}
}
extern "C" int merge8(const float* scores, const int* ids, const __nv_bfloat16* h,
                      const __nv_bfloat16* w, long long* out, int* audit_ids,
                      __nv_bfloat16* audit_vals, cudaStream_t stream) {
    finish<<<4,256,0,stream>>>(scores,ids,h,w,out,audit_ids,audit_vals);
    return static_cast<int>(cudaGetLastError());
}

__global__ void encode_wave_status(const long long* slots, const long long* done, int* result) {
    unsigned code = static_cast<unsigned>(*done) << 20;
    for (unsigned i = 0; i < 4; ++i) {
        code |= static_cast<unsigned>(slots[i] + 1) << (5 * i);
    }
    *result = static_cast<int>(code);
}

extern "C" int wave_status(const long long* slots, const long long* done,
                           int* result, cudaStream_t stream) {
    encode_wave_status<<<1, 1, 0, stream>>>(slots, done, result);
    return static_cast<int>(cudaGetLastError());
}
