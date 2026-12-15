#include <cublasLt.h>
#include <vector>
#include <array>
#include <cstring>
#include <cstdio>
namespace {
constexpr int N=2048, K=5632;
constexpr uint64_t cap=32u*1024u*1024u;
cublasLtHandle_t handle;
cublasLtMatmulDesc_t desc;
cublasLtMatmulPreference_t pref;
cublasLtMatrixLayout_t lm;
using Algo=cublasLtMatmulAlgo_t;
struct Shape {
    cublasLtMatrixLayout_t x,y;
    std::vector<Algo> algorithms;
    std::vector<int> source;
};
Shape shapes[65];
bool shared=false;
int get(const Algo& a,int attr){
    int v=0; size_t n=0;
    auto status=cublasLtMatmulAlgoConfigGetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)attr,&v,sizeof(v),&n);
    return status==CUBLAS_STATUS_SUCCESS?v:-1;
}
void offer(Shape& shape,int r,const Algo& a) {
    cublasLtMatmulHeuristicResult_t res{};
    for(auto& prev:shape.algorithms)if(std::memcmp(&a,&prev,sizeof(Algo))==0)return;
    auto status=cublasLtMatmulAlgoCheck(handle,desc,lm,shape.x,shape.y,shape.y,&a,&res);
    if(status==CUBLAS_STATUS_SUCCESS&&res.state==CUBLAS_STATUS_SUCCESS&&res.workspaceSize<=cap){
        shape.algorithms.push_back(a);shape.source.push_back(r);
    }
}
}
extern "C" int ltversion(){return int(cublasLtGetVersion());}
extern "C" int configure(int m){
    #define OK(x) if((x)!=CUBLAS_STATUS_SUCCESS)return -__LINE__
    if(m<1||m>64)return -1;
    auto& t=shapes[m];
    if(!t.algorithms.empty())return int(t.algorithms.size());
    if(!shared){
        OK(cublasLtCreate(&handle));
        OK(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t op=CUBLAS_OP_T;
        OK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&op,sizeof(op)));
        OK(cublasLtMatrixLayoutCreate(&lm,CUDA_R_16BF,K,N,K));
        OK(cublasLtMatmulPreferenceCreate(&pref));
        OK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
        shared=true;
    }
    OK(cublasLtMatrixLayoutCreate(&t.x,CUDA_R_16BF,K,m,K));
    OK(cublasLtMatrixLayoutCreate(&t.y,CUDA_R_16BF,N,m,N));
    for(int r:{4,16,32,64,8}){
        cublasLtMatrixLayout_t x,y;
        OK(cublasLtMatrixLayoutCreate(&x,CUDA_R_16BF,K,r,K));
        OK(cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,N,r,N));
        cublasLtMatmulHeuristicResult_t results[24];
        int count=0;
        OK(cublasLtMatmulAlgoGetHeuristic(handle,desc,lm,x,y,y,pref,24,results,&count));
        for(int i=0;i<count;i++){
            if(results[i].state!=CUBLAS_STATUS_SUCCESS)continue;
            auto a=results[i].algo;offer(t,r,a);
            for(unsigned k:{2,3,4,5,6,8,11,16,22,32}){
                unsigned scheme=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&k,sizeof(k)))continue;
                if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&scheme,sizeof(scheme)))continue;
                offer(t,r,a);
            }
        }
        cublasLtMatrixLayoutDestroy(x);cublasLtMatrixLayoutDestroy(y);
    }
    return int(t.algorithms.size());
}
extern "C" int attributes(int m,int idx,int* attrs){
    auto &s=shapes[m];if(idx<0||idx>=int(s.algorithms.size()))return -1;
    attrs[0]=s.source[idx];
    for(int j=0;j<9;j++)attrs[j+1]=get(s.algorithms[idx],j);
    return 0;
}
extern "C" int apply(int m,int idx,void* x,void* w,void* y,void* buf,cudaStream_t stream){
    auto &s=shapes[m];float one=1.0,zero=0.0;
    if(idx<0||idx>=int(s.algorithms.size()))return -1;
    return cublasLtMatmul(handle,desc,&one,w,lm,x,s.x,&zero,y,s.y,y,s.y,&s.algorithms[idx],buf,cap,stream);
}
