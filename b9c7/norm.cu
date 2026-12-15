#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
struct alignas(8) V4 {bf x[4];};
template<int W> __global__ void norm(const V4* x,const V4* w,V4* out){
    constexpr int N=512/W;
    int i=threadIdx.x, base=blockIdx.x*512+i;
    V4 v[N],wt[N];
    float sum[4]={};
    #pragma unroll
    for(int j=0;j<N;j++){
        v[j]=x[base+j*W]; wt[j]=w[i+j*W];
        #pragma unroll
        for(int k=0;k<4;k++){
            float a=float(v[j].x[k]);
            sum[k]=__fadd_rn(sum[k],__fmul_rn(a,a));
        }
    }
    float s=sum[0];
    #pragma unroll
    for(int k=1;k<4;k++)s=__fadd_rn(s,sum[k]);
    __shared__ float buf[W];
    buf[i]=s;
    #pragma unroll
    for(int off=W/2;off>=32;off/=2){
        __syncthreads();
        if(i<off)buf[i]=s=__fadd_rn(s,buf[i+off]);
    }
    if(i<32){
        #pragma unroll
        for(int off=16;off;off/=2)s=__fadd_rn(s,__shfl_down_sync(0xffffffff,s,off));
        if(!i)buf[0]=rsqrtf(__fadd_rn(s*(1.0f/2048),1e-6f));
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<N;j++){
        #pragma unroll
        for(int k=0;k<4;k++){
            bf a=__float2bfloat16_rn(float(v[j].x[k])*buf[0]);
            v[j].x[k]=__float2bfloat16_rn(float(wt[j].x[k])*float(a));
        }
        out[base+j*W]=v[j];
    }
}
extern "C" int rms(const V4* x,const V4* w,V4* y,int rows,int width,cudaStream_t stream){
    if(width==512)norm<512><<<rows,512,0,stream>>>(x,w,y);
    else if(width==128)norm<128><<<rows,128,0,stream>>>(x,w,y);
    else norm<32><<<rows,32,0,stream>>>(x,w,y);
    return cudaGetLastError();
}
