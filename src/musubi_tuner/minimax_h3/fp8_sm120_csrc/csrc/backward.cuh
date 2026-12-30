// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include "warp.cuh"

namespace h3 {
struct Params {
    const float *qs, *ks, *vs, *dos, *lse, *delta;
    void *dq, *dk, *dv;
    long long sb, ss, sh;
    int seq, pad, heads, had, bf16;
};

__device__ __forceinline__ void expect(U bar, U bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar),"r"(bytes) : "memory");
}

__device__ __forceinline__ void issue(U dst, const CUtensorMap &map, int x, int y, U bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];"
                 :: "r"(dst),"l"(&map),"r"(x),"r"(y),"r"(bar) : "memory");
}

__device__ __forceinline__ void wait_ready(U bar, U parity) {
    U ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                     " selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready) : "r"(bar),"r"(parity) : "memory");
    } while (!ready);
}

__device__ __forceinline__ void dot16(const Frag (&a)[4], U base, int offset, C (&out)[4], int j) {
    #pragma unroll
    for (int k=0; k<4; ++k) {
        Frag b=load_b(base,offset+16*j,32*k);
        out[2*j]=mma(a[k],b.x,b.z,out[2*j]);
        out[2*j+1]=mma(a[k],b.y,b.w,out[2*j+1]);
    }
}

template<int Chunks>
__device__ __forceinline__ float row_max(float (&x)[Chunks][2][8], int row) {
    float a=1e-12f;
    #pragma unroll
    for (int i=0; i<8*Chunks; ++i) a=fmaxf(a,fabsf(x[i/8][row][i%8]));
    a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
    return fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));
}

__device__ __forceinline__ void store(Grad &g, const Params &p, void *ptr, int row, int bh) {
    long long base=(bh/p.heads)*p.sb+(bh%p.heads)*p.sh;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        if (p.had) unrotate(g.row[i]); // all lanes participate, even on a tail
        int r=row+8*i;
        if (r<p.seq) {
            long long start=base+r*p.ss+4*(threadIdx.x&3);
            #pragma unroll
            for (int j=0; j<8; ++j) {
                unsigned short *dst=static_cast<unsigned short*>(ptr)+start+16*j;
                float *v=g.row[i]+4*j;
                uint2 packed{};
                #pragma unroll
                for (int k=0; k<2; ++k) {
                    U bits;
                    if (p.bf16) {
                        auto b=__floats2bfloat162_rn(v[2*k],v[2*k+1]);
                        bits=__bfloat16_as_ushort(b.x) | (U(__bfloat16_as_ushort(b.y))<<16);
                    } else {
                        auto h=__floats2half2_rn(v[2*k],v[2*k+1]);
                        bits=__half_as_ushort(h.x) | (U(__half_as_ushort(h.y))<<16);
                    }
                    if (k) packed.y=bits;
                    else packed.x=bits;
                }
                if ((reinterpret_cast<uintptr_t>(dst)&7)==0)
                    *reinterpret_cast<uint2*>(dst)=packed;
                else {
                    dst[0]=packed.x; dst[1]=packed.x>>16;
                    dst[2]=packed.y; dst[3]=packed.y>>16;
                }
            }
        }
    }
}

// Fixed operands alias the ring only until the initial register load.
template<int Rows, int Step, int Stages, bool Stats>
struct Tile {
    static constexpr int rows=Rows, step=Step, stages=Stages;
    static constexpr bool has_stats=Stats;
    static constexpr int stride=Step*256;
    static_assert(Rows*256<=Stages*stride && 128%Rows==0 && 128%Step==0);
    static constexpr int bytes=Stages*stride+8*(Stages+1)+(Stats?16*Step:0);
    static_assert(bytes<=101376); // SM120 max opt-in dynamic SMEM (99 KiB)
};

template<bool KV, class T, int Limit>
__global__ void __maxnreg__(Limit) backward(const __grid_constant__ Params p,
    const __grid_constant__ CUtensorMap left, const __grid_constant__ CUtensorMap right,
    const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap y) {
    extern __shared__ __align__(1024) unsigned char storage[];
    constexpr int n=T::stages, stride=T::stride, rows=T::rows, step=T::step;
    constexpr int chunks=step/32;
    // Keep dK/dV at K=64; dQ streams K=128 split into two 64-column halves for exact row_max parity.
    static_assert(KV ? (step==64 && n==3 && T::has_stats)
                     : (step==128 && n==3 && !T::has_stats));
    constexpr float sm_scale=0.08838834764831845f;
    U sm=static_cast<U>(__cvta_generic_to_shared(storage));
    U bars=sm+n*stride;
    volatile float *buffers=reinterpret_cast<float*>(storage+n*stride+8*(n+1));
    int tiles=(p.seq+rows-1)/rows;
    int bh=blockIdx.x/tiles;
    int tile=blockIdx.x%tiles;
    int r0=tile*rows;
    int warp=threadIdx.x/32, lane=threadIdx.x&31;
    int row=r0+16*warp+lane/4;
    int base=bh*p.pad;
    if (threadIdx.x==0) {
        #pragma unroll
        for (int i=0; i<=n; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars+8*i) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(bars+8*n,rows*256);
        issue(sm,left,0,base+r0,bars+8*n);
        issue(sm+rows*128,right,0,base+r0,bars+8*n);
    }
    __syncthreads();
    wait_ready(bars+8*n,0);
    Frag a[4], b[4];
    #pragma unroll
    for (int k=0; k<4; ++k) {
        a[k]=load16(sm,16*warp,32*k);
        b[k]=load16(sm+rows*128,16*warp,32*k);
    }
    Grad dx={}, dy={};
    int fixed=(base+r0)/128;
    float scale=(KV?p.ks[fixed]:p.qs[fixed])*0.12751743082459868f;
    float vs=p.vs[bh];
    constexpr float log2e=1.4426950408889634f;
    float lse[2]={}, delta[2]={};
    if (!KV) {
        #pragma unroll
        for (int i=0; i<2; ++i) {
            lse[i]=p.lse[base+row+8*i]*log2e;
            delta[i]=p.delta[base+row+8*i]*sm_scale;
        }
    }
    int count=(p.seq+step-1)/step;
    auto prefetch = [&](int next) {
        U bar=bars+8*(next%n);
        U dst=sm+stride*(next%n);
        expect(bar,stride);
        issue(dst,x,0,base+step*next,bar);
        issue(dst+step*128,y,0,base+step*next,bar);
    };
    auto compute = [&]<bool Mask>(int t) {
        // Alternate stats buffers so the ring barrier also publishes LSE and
        // delta. The previous barrier retired all reads of tile t-2.
        volatile float *stats=KV?buffers+(t&1)*2*step:nullptr;
        if (KV && threadIdx.x<step) {
            int q=base+step*t+threadIdx.x;
            stats[threadIdx.x]=p.lse[q]*log2e;
            stats[step+threadIdx.x]=p.delta[q]*sm_scale;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x==0) {
            if (t==0) {
                #pragma unroll
                for (int i=0; i<n-1; ++i) if (i<count) prefetch(i);
            }
            if (t+n-1<count) prefetch(t+n-1);
        }
        int idx=(base+step*t)/128;
        float xs=KV?p.qs[idx]:p.ks[idx];
        float ds=p.dos[KV?idx:fixed];
        U normal=sm+stride*(t%n);
        wait_ready(bars+8*(t%n),(t/n)&1);
        float scale_xs=scale*xs, ds_vs_sm=ds*vs*sm_scale;

        if constexpr (!KV) {
            // Split the 128-row K/V tile into two 64-column halves so row_max,
            // FP8 dS scaling, FP16 MMA K=64 accumulation, and FP32 summation order
            // match 64x64 h3_backward_dq bit-for-bit.
            float grad[2][2][8];
            Frag g[2];
            #pragma unroll
            for (int half=0; half<2; ++half) {
                if (!Mask || step*t+64*half<p.seq) {
                    int row_off=64*half;
                    #pragma unroll
                    for (int sub=0; sub<2; ++sub) {
                        C qk[4]={}, dp[4]={};
                        #pragma unroll
                        for (int j=0; j<2; ++j) dot16(a,normal,row_off+32*sub,qk,j);
                        auto &prob=grad[sub];
                        #pragma unroll
                        for (int j=0; j<4; ++j) {
                            if (j&1) dot16(b,normal+step*128,row_off+32*sub,dp,j/2);
                            #pragma unroll
                            for (int z=0; z<2; ++z) {
                                int col=row_off+32*sub+8*j+2*(lane&3)+z;
                                #pragma unroll
                                for (int i=0; i<2; ++i) {
                                    float2 u=unpack(i?qk[j].hi:qk[j].lo);
                                    float val=exp2f(fmaf(z?u.y:u.x,scale_xs,-lse[i]));
                                    if (Mask && step*t+col>=p.seq) val=0;
                                    prob[i][2*j+z]=val;
                                }
                            }
                        }
                        #pragma unroll
                        for (int j=0; j<4; ++j) {
                            #pragma unroll
                            for (int z=0; z<2; ++z) {
                                #pragma unroll
                                for (int i=0; i<2; ++i) {
                                    float2 v=unpack(i?dp[j].hi:dp[j].lo);
                                    prob[i][2*j+z]*=fmaf(z?v.y:v.x,ds_vs_sm,-delta[i]);
                                }
                            }
                        }
                    }
                    float m0=row_max(grad,0), m1=row_max(grad,1);
                    #pragma unroll
                    for (int sub=0; sub<2; ++sub) g[sub]=as_a(grad[sub],16.f/m0,16.f/m1);
                    accumulate<2>(dx,g,normal+row_off*128,xs*(m0/16.f),xs*(m1/16.f));
                }
            }
        } else {
            float grad[chunks][2][8];
            Frag w[2], g[chunks];
            #pragma unroll
            for (int sub=0; sub<chunks; ++sub) {
                C qk[4]={}, dp[4]={};
                #pragma unroll
                for (int j=0; j<2; ++j) dot16(a,normal,32*sub,qk,j);
                auto &prob=grad[sub];
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    // Interleave the two dP fragments with the exponentials.
                    if (j&1) dot16(b,normal+step*128,32*sub,dp,j/2);
                    #pragma unroll
                    for (int z=0; z<2; ++z) {
                        int col=32*sub+8*j+2*(lane&3)+z;
                        float shared_value=stats[col];
                        #pragma unroll
                        for (int i=0; i<2; ++i) {
                            float2 u=unpack(i?qk[j].hi:qk[j].lo);
                            float val=exp2f(fmaf(z?u.y:u.x,scale_xs,-shared_value));
                            if (Mask && step*t+col>=p.seq) val=0;
                            prob[i][2*j+z]=val;
                        }
                    }
                }
                w[sub]=as_a(prob,120.f,120.f);
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    #pragma unroll
                    for (int z=0; z<2; ++z) {
                        int col=32*sub+8*j+2*(lane&3)+z;
                        float shared_value=stats[step+col];
                        #pragma unroll
                        for (int i=0; i<2; ++i) {
                            float2 v=unpack(i?dp[j].hi:dp[j].lo);
                            prob[i][2*j+z]*=fmaf(z?v.y:v.x,ds_vs_sm,-shared_value);
                        }
                    }
                }
            }
            float m0=row_max(grad,0), m1=row_max(grad,1);
            #pragma unroll
            for (int sub=0; sub<chunks; ++sub) g[sub]=as_a(grad[sub],16.f/m0,16.f/m1);
            accumulate<2>(dy,w,normal+step*128,ds/120.f,ds/120.f);
            accumulate<chunks>(dx,g,normal,xs*(m0/16.f),xs*(m1/16.f));
        }
    };
    // Output rows are independent and store() predicates the last CTA.
    int full=p.seq/step;
    #pragma unroll 1
    for (int t=0; t<full; ++t) compute.template operator()<false>(t);
    if (full<count) compute.template operator()<true>(full);
    if constexpr (KV) {
        // Rematerialize the output row after the loop rather than keeping it live.
        U tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
        row=r0+16*(tid/32)+(tid%32)/4;
    }
    store(dx,p,KV?p.dk:p.dq,row,bh);
    if (KV) store(dy,p,p.dv,row,bh);
}
} // namespace h3
