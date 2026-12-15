#include <cuda_runtime.h>
#include <cstdint>
// Raw logits are finite BF16 values. Compare their order-preserving
// encodings. Negative and positive zero tie, lowest exact token wins.
using I=int64_t;
using U=uint32_t;
using Short=uint16_t;
constexpr int V=49152, groups=48, threads=256;
template<int W> __global__ void shortlist(const Short* logits,U* out) {
    constexpr int R=V/groups;
    const int row=blockIdx.y*groups+blockIdx.x;
    unsigned t=threadIdx.x;
    U best[W]={};
    #pragma unroll
    for(int w=0;w<R;w+=threads){
        unsigned i=t+w;
        U raw=logits[row*R+i];
        raw=raw==0x8000?0:raw;
        U ord=raw^(raw>>15?0xffffu:0x8000u);
        U key=(ord<<16)|(65535-(blockIdx.x*R+i));
        #pragma unroll
        for(int k=0;k<W;k++){
            U m=max(key,best[k]);key=min(key,best[k]);best[k]=m;
        }
    }
    __shared__ U sm[8*W];
    #pragma unroll
    for(int k=0;k<W;k++){
        U z=__reduce_max_sync(0xffffffff,best[0]);
        if(!(t&31))sm[(t>>5)*W+k]=z;
        if(best[0]==z){
            #pragma unroll
            for(int j=0;j<W-1;j++)best[j]=best[j+1];
            best[W-1]=0;
        }
    }
    __syncthreads();
    if(t<32){
        U value=t<8*W?sm[t]:0;
        #pragma unroll
        for(int k=0;k<W;k++){
            U z=__reduce_max_sync(0xffffffff,value);
            if(t==0)out[row*W+k]=z;
            if(value==z)value=0;
        }
    }
}
template<int W> __global__ void choose(
    int B,const U* partial,const uint4* h,const uint4* logits,
    I* pos,I* token,I* ids,uint4* log,I* done,const I* teach,const bool* recover,
    const I* override_id,const I* force_second,I* swaps,I* first_swap,
    I* route,uint4* next_h) {
    int b=blockIdx.x;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    __shared__ int top[4*W][W],lev,col,outpos;
    if(warp<4*W) {
        int row=((warp/W)*B+b)*W+warp%W;
        constexpr int tiles=(groups*W+31)/32;
        U cand[tiles];
        #pragma unroll
        for(int i=0;i<tiles;i++)cand[i]=i*32+lane<groups*W?partial[row*groups*W+i*32+lane]:0;
        #pragma unroll
        for(int k=0;k<W;k++){
            U m=0;
            #pragma unroll
            for(int i=0;i<tiles;i++)m=max(m,cand[i]);
            m=__reduce_max_sync(0xffffffff,m);
            if(!lane)top[warp][k]=65535-(m&65535);
            #pragma unroll
            for(int i=0;i<tiles;i++)if(cand[i]==m)cand[i]=0;
        }
    }
    __syncthreads();
    if(!threadIdx.x){
        int p[4],draft[4],old[4][W];
        int final_id=top[3*W][0];
        #pragma unroll
        for(int a=0;a<4;a++){
            p[a]=pos[a*B+b];
            #pragma unroll
            for(int k=0;k<W;k++)old[a][k]=token[(a*B+b)*W+k];
            I y=teach[33*b+(p[a]>=0?p[a]+1:32)];
            if(y>=0)for(int k=0;k<W;k++)top[a*W+k][0]=int(y);
            draft[a]=top[a*W][0];
        }
        // The final output logit is saved separately. IDs on a forced
        // teacher call need only drive subsequent token inputs.
        outpos=p[3]>=0?p[3]+1:32;
        ids[33*b+outpos]=final_id;
        done[b]+=(p[3]>=0);
        if(force_second[b]>=0 && p[1]==0)draft[1]=int(force_second[b]);
        int pick=-1;
        #pragma unroll
        for(int a=0;a<4;a++){
            bool keep=false;
            #pragma unroll
            for(int s=0;s<4;s++)keep|=p[a]+1==p[s]&&old[s][0]==draft[a];
            if(p[a]>=0&&!keep)pick=a;
        }
        int a=pick<0?0:pick,j=p[a]+1,c=0,s=a;
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int k=1;k<W;k++)if(pick>=0&&p[i]==j&&old[i][k]==draft[a]){c=k;s=i;}
        }
        lev=s;col=c;
        route[b]=j;route[B+b]=s;route[2*B+b]=c;
        swaps[b]+=(c>0);first_swap[b]+=(c>0&&j==1);
        #pragma unroll
        for(int i=0;i<3;i++){
            pos[(i+1)*B+b]=i>=s?p[i]:-1;
            #pragma unroll
            for(int k=0;k<W;k++){
                int oldcol=(i==s ? (!k?c:k==c?0:k) : k);
                token[((i+1)*B+b)*W+k]=old[i][oldcol];
            }
        }
        int next=j+(c>0);
        pos[b]=pick>=0 && next<31?next:-1;
        int bad=override_id[b]>=0 ? int(override_id[b]):(top[s*W+c][0]+1)%V;
        #pragma unroll
        for(int k=0;k<W;k++){
            int poison=k==1&&force_second[b]>=0 ? int(force_second[b]):(bad+k)%V;
            token[b*W+k]=recover[0]?poison:top[s*W+c][k];
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<V/8;i+=blockDim.x)
        log[(b*33+outpos)*(V/8)+i]=logits[((3*B+b)*W)*(V/8)+i];
    for(int t=threadIdx.x;t<3*W*256;t+=blockDim.x){
        int stage=t/(W*256),k=(t/256)%W;
        int oldcol=stage==lev?(!k?col:k==col?0:k):k;
        next_h[((stage*B+b)*W+k)*256+t%256]=h[((stage*B+b)*W+oldcol)*256+t%256];
    }
}
extern "C" int advance(int B,int w,U* partial,const uint4* h,const uint4* logits,
    I* pos,I* token,I* ids,uint4* log,I* done,const I* teach,const bool* recover,
    const I* over,const I* second,I* swaps,I* first,I* route,uint4* next_h,cudaStream_t stream){
    #define DISPATCH(W) case W: \
        shortlist<W><<<dim3(groups,4*B*W),threads,0,stream>>>((const Short*)logits,partial); \
        choose<W><<<B,512,0,stream>>>(B,partial,h,logits,pos,token,ids,log,done,teach,recover,over,second,swaps,first,route,next_h); break
    switch(w){DISPATCH(1);DISPATCH(2);DISPATCH(3);DISPATCH(4);default:return -1;}
    return cudaGetLastError();
}
