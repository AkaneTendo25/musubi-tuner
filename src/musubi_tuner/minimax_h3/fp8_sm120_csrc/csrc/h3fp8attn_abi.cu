// SPDX-License-Identifier: Apache-2.0
#include "backward.cuh"

using namespace h3;

using KeyValue = Tile<128, 64, 3, true>;
using Query = Tile<128, 128, 3, false>;

extern "C" int h3_setup() {
    auto status=cudaFuncSetAttribute(backward<true,KeyValue,255>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,KeyValue::bytes);
    if (status!=cudaSuccess) return status;
    return cudaFuncSetAttribute(backward<false,Query,255>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,Query::bytes);
}

static CUresult encode(CUtensorMap &map, void *ptr, int bh, int pad, int rows) {
    cuuint64_t dims[]={128ull, cuuint64_t(bh)*pad};
    cuuint64_t strides[]={128};
    cuuint32_t box[]={128,cuuint32_t(rows)}, step[]={1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,ptr,dims,strides,box,step,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// All tensor maps are prepared before enqueueing either kernel. Negative
// status indicates a driver descriptor error, positive a CUDA runtime error.
template<bool KV, bool Q, class K=KeyValue, class D=Query>
static int launch(void **ptr, int batch, int seq, int heads, long long sb,
                           long long ss, long long sh, int had, int bf16, cudaStream_t stream) {
    int bh=batch*heads, pad=((seq+127)/128)*128;
    Params p{static_cast<float*>(ptr[7]),static_cast<float*>(ptr[8]),static_cast<float*>(ptr[9]),
             static_cast<float*>(ptr[10]),static_cast<float*>(ptr[11]),static_cast<float*>(ptr[12]),
             ptr[13],ptr[14],ptr[15],sb,ss,sh,seq,pad,heads,had,bf16};
    // Keep ABI slots 1,3,6 for the Triton fallback. Native only reads normal tiles.
    CUtensorMap q, k, v, dout, q_stream, dout_stream;
    constexpr int qrows=Q?D::rows:K::step, krows=KV?K::rows:D::step;
    static_assert(!KV || !Q || K::rows==D::step);
    CUresult e=encode(q,ptr[0],bh,pad,qrows);
    if (e!=CUDA_SUCCESS) return -int(e);
    e=encode(k,ptr[2],bh,pad,krows);
    if (e!=CUDA_SUCCESS) return -int(e);
    e=encode(v,ptr[4],bh,pad,krows);
    if (e!=CUDA_SUCCESS) return -int(e);
    e=encode(dout,ptr[5],bh,pad,qrows);
    if (e!=CUDA_SUCCESS) return -int(e);
    if constexpr (KV && Q) {
        // dK/dV stream shorter Q and dO tiles than the fixed operands of dQ.
        e=encode(q_stream,ptr[0],bh,pad,K::step);
        if (e!=CUDA_SUCCESS) return -int(e);
        e=encode(dout_stream,ptr[5],bh,pad,K::step);
        if (e!=CUDA_SUCCESS) return -int(e);
    }
    if (KV) {
        int grid=bh*((seq+K::rows-1)/K::rows);
        backward<true,K,255><<<grid,K::rows*2,K::bytes,stream>>>(
            p,k,v,Q?q_stream:q,Q?dout_stream:dout);
        cudaError_t status=cudaGetLastError();
        if (status!=cudaSuccess) return status;
    }
    if (Q) {
        int grid=bh*((seq+D::rows-1)/D::rows);
        backward<false,D,255><<<grid,D::rows*2,D::bytes,stream>>>(p,q,dout,k,v);
        return cudaGetLastError();
    }
    return 0;
}

#define H3_EXPORT(name, ...) \
extern "C" int name(void **ptr, int batch, int seq, int heads, long long sb, \
                    long long ss, long long sh, int had, int bf16, cudaStream_t stream) { \
    return launch<__VA_ARGS__>(ptr,batch,seq,heads,sb,ss,sh,had,bf16,stream); \
}
H3_EXPORT(h3_backward, true, true)
H3_EXPORT(h3_backward_dkdv, true, false)
H3_EXPORT(h3_backward_dq, false, true)
#undef H3_EXPORT
