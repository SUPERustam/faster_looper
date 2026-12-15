// Host-only wrapper around the exported FA2 2.8.3 BF16 kernels.
// Use the upstream parameter declaration. Only contiguous, noncausal,
// d=128 input, no dropout, no local window, no padding, and no ALiBi.
#include <cuda_runtime.h>
#include <cmath>
#include "flash.h"
namespace cutlass { struct bfloat16_t; }
template<int,int,int,int,class> struct Flash_kernel_traits;
template<int,int,int,int,bool,bool,class,class> struct Flash_fwd_kernel_traits;
using T=cutlass::bfloat16_t;
using Traits=Flash_fwd_kernel_traits<128,64,128,4,false,false,T,Flash_kernel_traits<128,64,128,4,T>>;
namespace flash {
template<class K,bool C,bool L,bool A,bool M,bool E,bool S,bool P,bool U>
void flash_fwd_splitkv_kernel(const Flash_fwd_params);
template<class K,int Block,int LogMax,bool E>
void flash_fwd_splitkv_combine_kernel(const Flash_fwd_params);
}
using Params=flash::Flash_fwd_params;
static const void* partial=(const void*)flash::flash_fwd_splitkv_kernel<Traits,false,false,false,false,true,false,true,false>;
constexpr int shared_bytes=(64+128*2)*128*2;
extern "C" int prepare(){
    return cudaFuncSetAttribute(partial,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
}
static Params config(void* q,void* k,void* v,void* o,float* accum,float* lse,float* stats,int* lengths,int* addr,int rows,int width,int n,int splits) {
    Params p{};
    p.q_ptr=q; p.k_ptr=k; p.v_ptr=v; p.o_ptr=o;
    p.oaccum_ptr=accum; p.softmax_lse_ptr=lse; p.softmax_lseaccum_ptr=stats;
    p.cu_seqlens_k=lengths; p.cache_batch_idx=addr;
    p.q_batch_stride=p.o_batch_stride=width*128;
    p.k_batch_stride=p.v_batch_stride=n*128;
    p.q_row_stride=p.k_row_stride=p.v_row_stride=p.o_row_stride=128;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=128;
    p.h=p.h_k=p.h_h_k_ratio=1;
    p.b=rows/width; p.seqlen_q=width; p.total_q=rows;
    p.seqlen_k=n; p.d=p.d_rounded=p.seqlen_q_rounded=128;
    p.seqlen_k_rounded=(n+127)/128*128;
    p.scale_softmax=float(1.0/std::sqrt(128.0));p.scale_softmax_log2=p.scale_softmax*M_LOG2E;
    p.p_dropout=p.rp_dropout=1; p.p_dropout_in_uint8_t=255;
    p.scale_softmax_rp_dropout=p.scale_softmax;
    p.window_size_left=p.window_size_right=-1;
    p.is_bf16=true;p.is_seqlens_k_cumulative=false;
    p.num_splits=splits;
    return p;
}
extern "C" int sibling(void* q,void* k,void* v,void* kt,void* vt,void* o,float* acc,float* lse,float* stats,
                       int* head_lens,int* tail_lens,int* addr,int rows,int width,int n,int splits,int layout,cudaStream_t stream) {
    // All full splits contain the same number of 128-row KV tiles.
    int before=splits-1;
    if(n%128 || n%(128*before) || rows%width || (splits!=3 && splits!=5 && splits!=33)) return -1;
    auto p=config(q,k,v,o,acc,lse,stats,head_lens,addr,rows,width,n,before);
    if (layout>0) {
        // addr stores offsets in units of one head vector. A request
        // occupies 16 interleaved heads per token in the native cache.
        p.k_batch_stride=p.v_batch_stride=128;
        p.k_row_stride=p.v_row_stride=16*128;
    }
    void* args[]={&p};
    auto err=cudaLaunchKernel(partial,dim3(1,before,rows/width),128,args,shared_bytes,stream);
    if(err!=cudaSuccess)return err;
    p=config(q,kt,vt,o,acc+before*rows*128,lse,stats+before*rows,tail_lens,nullptr,rows,1,32,1);
    err=cudaLaunchKernel(partial,dim3(1,1,rows),128,args,shared_bytes,stream);
    if(err!=cudaSuccess)return err;
    p.num_splits=splits; p.oaccum_ptr=acc; p.softmax_lseaccum_ptr=stats;
    if (layout) {
        if (layout<0)layout=-layout;
        // Native combine flattens b,h,q. Only change the destination
        // strides to emit b,q,h in place, avoiding a separate transpose.
        p.b=rows/(16*layout); p.h=16; p.seqlen_q=layout;
        p.o_batch_stride=layout*16*128;
        p.o_head_stride=128;
        p.o_row_stride=16*128;
    }
    const void* combine= (splits==33 ? (const void*)flash::flash_fwd_splitkv_combine_kernel<Traits,4,6,true>
                        : splits==5 ? (const void*)flash::flash_fwd_splitkv_combine_kernel<Traits,4,3,true>
                        : (const void*)flash::flash_fwd_splitkv_combine_kernel<Traits,4,2,true>);
    return cudaLaunchKernel(combine,dim3((rows+3)/4),128,args,0,stream);
}
