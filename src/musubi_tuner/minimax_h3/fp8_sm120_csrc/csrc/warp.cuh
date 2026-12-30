// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace h3 {
using U = unsigned;
struct Frag { U x, y, z, w; };
struct C { U lo, hi; };

// A TMA tile starts on a 1024-byte boundary. XOR the sector with row mod 8.
__host__ __device__ constexpr U swizzle(U offset) {
    return offset ^ (((offset >> 7) & 7) << 4);
}

__host__ __device__ constexpr U trans_offset(U lane, U n) {
    return swizzle(lane*128+n);
}

constexpr bool valid_trans_addresses() {
    for (U lane=0; lane<32; ++lane)
        for (U n=0; n<128; n+=16)
            if (trans_offset(lane,n)!=128*lane+16*((n/16)^(lane%8))) return false;
    return true;
}
static_assert(valid_trans_addresses());

__device__ __forceinline__ Frag load_trans(U base, int k, int n) {
    // Each octet supplies eight row addresses. k is a multiple of 32.
    U addr=base+k*128+trans_offset(threadIdx.x&31,n);
    Frag f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x),"=r"(f.y),"=r"(f.z),"=r"(f.w) : "r"(addr) : "memory");
    return f;
}

// 1024-byte aligned base, eight rows per swizzle period.
// x4 supplies (row, k), (row+8, k), (row, k+16), (row+8, k+16).
// For two adjacent B fragments these are (x,z) and (y,w).
__device__ __forceinline__ Frag load16(U base, int row, int k) {
    int r = threadIdx.x & 15;
    int col = k + (threadIdx.x & 16);
    U offset = r * 128 + col;
    // All row origins are multiples of 16, hence whole swizzle periods.
    U addr = base + row * 128 + swizzle(offset);
    Frag f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x),"=r"(f.y),"=r"(f.z),"=r"(f.w) : "r"(addr) : "memory");
    return f;
}

__device__ __forceinline__ Frag load_b(U base, int row, int k) {
    // Swap octets 1 and 2 to put both halves of each MMA operand together.
    int r=(threadIdx.x&7)+((threadIdx.x&16)>>1);
    U offset=r*128+k+((threadIdx.x&8)<<1);
    U addr=base+row*128+swizzle(offset);
    Frag f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x),"=r"(f.z),"=r"(f.y),"=r"(f.w) : "r"(addr) : "memory");
    return f;
}

__device__ __forceinline__ C mma(Frag a, U b0, U b1, C c = {}) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c.lo), "+r"(c.hi) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    return c;
}

__device__ __forceinline__ float2 unpack(U bits) {
    return __half22float2(__halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16)));
}

__device__ __forceinline__ U pack(float a, float b, float c, float d) {
    U result;
    asm("{ .reg .b16 lo,hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo,hi}; }"
        : "=r"(result) : "f"(a),"f"(b),"f"(c),"f"(d));
    return result;
}

// Columns 16*j + 4*(lane%4) + i. Bits 0,1,4,5,6 are local,
// bits 2,3 cross the quad. High lanes need peer - self.
template<int Bit>
__device__ __forceinline__ void butterfly(float (&x)[32]) {
    #pragma unroll
    for (int i=0; i<32; ++i) {
        if (!(i & Bit)) {
            float a=x[i], b=x[i+Bit];
            x[i]=a+b;
            x[i+Bit]=a-b;
        }
    }
}

__device__ __forceinline__ void unrotate(float (&x)[32]) {
    butterfly<1>(x);
    butterfly<2>(x);
    butterfly<4>(x);
    butterfly<8>(x);
    butterfly<16>(x);
    #pragma unroll
    for (int i=0; i<32; ++i) {
        float a=x[i];
        #pragma unroll
        for (int bit=1; bit<=2; bit*=2) {
            float b=__shfl_xor_sync(0xffffffff, a, bit);
            a=b+((threadIdx.x & bit) ? -a : a);
        }
        x[i]=a*0.08838834764831845f;
    }
}

struct Grad { float row[2][32]; };

// Pack score pairs in place. Apply the same K permutation to B instead
// of exchanging A across lanes. Even and odd N use separate MMAs.
template<int Chunks>
__device__ __forceinline__ void accumulate(Grad &g, const Frag *a, U base, float s0, float s1) {
    #pragma unroll
    for (int j=0; j<8; ++j) {
        C c[2]={};
        #pragma unroll
        for (int k=0; k<Chunks; ++k) {
            Frag b=load_trans(base,32*k,16*j);
            c[0]=mma(a[k],__byte_perm(b.x,b.y,0x6420),__byte_perm(b.z,b.w,0x6420),c[0]);
            c[1]=mma(a[k],__byte_perm(b.x,b.y,0x7531),__byte_perm(b.z,b.w,0x7531),c[1]);
        }
        #pragma unroll
        for (int i=0; i<2; ++i) {
            float2 u=unpack(c[i].lo), v=unpack(c[i].hi);
            int t=4*j+i;
            g.row[0][t]+=u.x*s0;
            g.row[0][t+2]+=u.y*s0;
            g.row[1][t]+=v.x*s1;
            g.row[1][t+2]+=v.y*s1;
        }
    }
}

__device__ __forceinline__ Frag as_a(float (&x)[2][8], float s0, float s1) {
    U p[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float s=(i&1)?s1:s0;
        float *v=&x[i&1][(i/2)*4];
        p[i]=pack(v[0]*s,v[1]*s,v[2]*s,v[3]*s);
    }
    return {p[0],p[1],p[2],p[3]};
}
} // namespace h3
