#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B = __nv_bfloat16;

template<int W>
__global__ void ordered(const B* __restrict__ x, const B* __restrict__ w, B* y, float* raw) {
    // CUDA FP32 mean over a 2048-element contiguous row with four-way input vectorization.
    int tid=threadIdx.x;
    int row=blockIdx.x;
    int base=row*2048;
    constexpr int groups=512/W;
    alignas(8) B vals[groups][4];
    float sum[4]={};
    #pragma unroll
    for(int i=0;i<groups;i++) {
        int off=4*(tid+i*W);
        *reinterpret_cast<unsigned long long*>(&vals[i][0])=*reinterpret_cast<const unsigned long long*>(x+base+off);
        #pragma unroll
        for(int p=0;p<4;p++) {
            float a=__bfloat162float(vals[i][p]);
            sum[p]=__fadd_rn(sum[p],__fmul_rn(a,a));
        }
    }
    float s=__fadd_rn(__fadd_rn(__fadd_rn(sum[0],sum[1]),sum[2]),sum[3]);
    __shared__ float buf[W];
    buf[tid]=s;
    #pragma unroll
    for(int step=W/2;step>=32;step>>=1){
        __syncthreads();
        if(tid<step)buf[tid]=s=__fadd_rn(s,buf[tid+step]);
    }
    if(tid<32){
        #pragma unroll
        for(int step=16;step>=1;step>>=1)s=__fadd_rn(s,__shfl_down_sync(0xffffffff,s,step));
        if(tid==0){
            float mean=__fmul_rn(s,1.0f/2048);
            if(raw)raw[row]=mean;
            buf[0]=rsqrtf(__fadd_rn(mean,1.e-6f));
        }
    }
    __syncthreads();
    float scale=buf[0];
    #pragma unroll
    for(int i=0;i<groups;i++){
        int off=4*(tid+i*W);
        #pragma unroll
        for(int p=0;p<4;p++){
            B unit=__float2bfloat16_rn(__fmul_rn(__bfloat162float(vals[i][p]),scale));
            y[base+off+p]=__hmul(unit,w[off+p]);
        }
    }
}
extern "C" int single(const B* x,const B* w,B* y,float* raw,int rows,int width,cudaStream_t stream) {
    if(width==512)ordered<512><<<rows,512,0,stream>>>(x,w,y,raw);
    else if(width==128)ordered<128><<<rows,128,0,stream>>>(x,w,y,raw);
    else if(width==64)ordered<64><<<rows,64,0,stream>>>(x,w,y,raw);
    else if(width==32)ordered<32><<<rows,32,0,stream>>>(x,w,y,raw);
    else return -1;
    return (int)cudaPeekAtLastError();
}





template<int W>
__global__ void paired(const B* __restrict__ x, const B* __restrict__ w, B* y, const B* w2,B* z,const B* res) {
    // CUDA FP32 mean over a 2048-element contiguous row with four-way input vectorization.
    int tid=threadIdx.x;
    int row=blockIdx.x;
    int base=row*2048;
    constexpr int groups=512/W;
    alignas(8) B vals[groups][4];
    float sum[4]={};
    #pragma unroll
    for(int i=0;i<groups;i++) {
        int off=4*(tid+i*W);
        *reinterpret_cast<unsigned long long*>(&vals[i][0])=*reinterpret_cast<const unsigned long long*>(x+base+off);
        #pragma unroll
        for(int p=0;p<4;p++) {
            float a=__bfloat162float(vals[i][p]);
            sum[p]=__fadd_rn(sum[p],__fmul_rn(a,a));
        }
    }
    float s=__fadd_rn(__fadd_rn(__fadd_rn(sum[0],sum[1]),sum[2]),sum[3]);
    __shared__ float buf[W];
    buf[tid]=s;
    #pragma unroll
    for(int step=W/2;step>=32;step>>=1){
        __syncthreads();
        if(tid<step)buf[tid]=s=__fadd_rn(s,buf[tid+step]);
    }
    if(tid<32){
        #pragma unroll
        for(int step=16;step>=1;step>>=1)s=__fadd_rn(s,__shfl_down_sync(0xffffffff,s,step));
        if(tid==0){
            float mean=__fmul_rn(s,1.0f/2048);
        
            buf[0]=rsqrtf(__fadd_rn(mean,1.e-6f));
        }
    }
    __syncthreads();
    float scale=buf[0];
    #pragma unroll
    for(int i=0;i<groups;i++){
        int off=4*(tid+i*W);
        #pragma unroll
        for(int p=0;p<4;p++){
            B unit=__float2bfloat16_rn(__fmul_rn(__bfloat162float(vals[i][p]),scale));
            B weighted=__hmul(unit,w[off+p]);
            vals[i][p]=__hadd(weighted,res[base+off+p]);
            y[base+off+p]=vals[i][p];
        }
    }
    __syncthreads();
    {
    float sum[4]={};
    #pragma unroll
    for(int i=0;i<groups;i++) {
        int off=4*(tid+i*W);

        #pragma unroll
        for(int p=0;p<4;p++) {
            float a=__bfloat162float(vals[i][p]);
            sum[p]=__fadd_rn(sum[p],__fmul_rn(a,a));
        }
    }
    float s=__fadd_rn(__fadd_rn(__fadd_rn(sum[0],sum[1]),sum[2]),sum[3]);

    buf[tid]=s;
    #pragma unroll
    for(int step=W/2;step>=32;step>>=1){
        __syncthreads();
        if(tid<step)buf[tid]=s=__fadd_rn(s,buf[tid+step]);
    }
    if(tid<32){
        #pragma unroll
        for(int step=16;step>=1;step>>=1)s=__fadd_rn(s,__shfl_down_sync(0xffffffff,s,step));
        if(tid==0){
            float mean=__fmul_rn(s,1.0f/2048);
        
            buf[0]=rsqrtf(__fadd_rn(mean,1.e-6f));
        }
    }
    __syncthreads();
    float scale=buf[0];
    #pragma unroll
    for(int i=0;i<groups;i++){
        int off=4*(tid+i*W);
        #pragma unroll
        for(int p=0;p<4;p++){
            B unit=__float2bfloat16_rn(__fmul_rn(__bfloat162float(vals[i][p]),scale));
            z[base+off+p]=__hmul(unit,w2[off+p]);
        }
    }
    }
}
extern "C" int pair(const B* x,const B* w,B* y,const B* w2,B* z,const B* res,int rows,int width,cudaStream_t stream) {
    if(width==512)paired<512><<<rows,512,0,stream>>>(x,w,y,w2,z,res);
    else if(width==128)paired<128><<<rows,128,0,stream>>>(x,w,y,w2,z,res);
    else if(width==64)paired<64><<<rows,64,0,stream>>>(x,w,y,w2,z,res);
    else return -1;
    return (int)cudaPeekAtLastError();
}



