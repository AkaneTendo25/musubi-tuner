// Self-contained C ABI for the h3-tuner vendored Quartet-II NVFP4 kernels.
// SPDX-License-Identifier: Apache-2.0
//
// This file replaces the upstream nanobind/DLPack binding (csrc/binding.cpp in
// https://github.com/IST-DASLab/Quartet-II @5f2a47e8 with the h3-tuner
// current-stream port). It is new code: it exports the same launcher functions
// behind a small extern "C" ABI that takes raw device pointers and an explicit
// CUDA stream, so the runtime can be driven through ctypes without nanobind,
// DLPack, scikit-build or CMake.
//
// Argument validation lives on the Python side (see ../quant.py), which
// restores the device/dtype/shape/capacity/contiguity checks of the audited
// nanobind binding. Seeds arrive as int64 scalars by value, so no tensor
// pointer is ever dereferenced on the host (the upstream binding dereferenced
// a required-CPU seed tensor). Each export forwards to the vendored launcher
// and translates C++ exceptions into a thread-local error string (nullptr
// return = success), so a CUDA failure can never unwind through ctypes.

#include <cstdint>
#include <climits>
#include <stdexcept>
#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <string>

// Vendored launchers (upstream declarations in csrc/binding.cpp).
extern void four_six_fp4(__nv_fp4x4_e2m1* y_ptr, __nv_fp8_e4m3* scale_ptr, float* global_scale_ptr,
                         const nv_bfloat16* x_ptr, const float* amax_ptr, float scale_override,
                         long rows, long cols, cudaStream_t stream);
extern void four_six_fp4_padded(__nv_fp4x4_e2m1* y_ptr, __nv_fp8_e4m3* scale_ptr, float* global_scale_ptr,
                                const nv_bfloat16* x_ptr, const float* amax_ptr, float scale_override,
                                long padded_rows, long valid_rows, long cols, cudaStream_t stream);
extern void rtn_fp4(__nv_fp4x4_e2m1* y_ptr, __nv_fp8_e4m3* scale_ptr, float* global_scale_ptr,
                    const nv_bfloat16* x_ptr, const float* amax_ptr, float scale_override,
                    long rows, long cols, cudaStream_t stream);
extern void eden_fp4(__nv_fp4x4_e2m1* y_ptr, __nv_fp8_e4m3* scale_ptr, float* global_scale_ptr,
                     const nv_bfloat16* x_ptr, const float* amax_ptr, float scale_override,
                     long seed, long rows, long cols, cudaStream_t stream);
extern void transform_rht128_eden(__nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales_fp8, float* global_scale_ptr,
                                  nv_bfloat16* scratch_scales, unsigned* max_scale,
                                  const nv_bfloat16* h, const nv_bfloat16* x,
                                  long seed, float fp4_max, float fp8_max, int M, int N,
                                  bool transpose, int device, cudaStream_t stream);
extern void transform_rht128_eden_padded(__nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales_fp8, float* global_scale_ptr,
                                         nv_bfloat16* scratch_scales, unsigned* max_scale,
                                         const nv_bfloat16* h, const nv_bfloat16* x,
                                         long seed, float fp4_max, float fp8_max, int M, int valid_M, int N,
                                         bool transpose, int device, cudaStream_t stream);
extern void rht128_requant(__nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales_fp8, float* global_scale_ptr,
                           nv_bfloat16* scratch_scales, unsigned* max_scale, const nv_bfloat16* h,
                           const __nv_fp4x2_storage_t* x, const __nv_fp8_e4m3* x_scales,
                           const float* x_global_scale,
                           long seed, float fp4_max, float fp8_max, int M, int N, int device, cudaStream_t stream);

namespace {
thread_local std::string h3nvfp4_error;

void check_pointer(const void* ptr, unsigned alignment) {
    if (!ptr || reinterpret_cast<std::uintptr_t>(ptr) % alignment != 0)
        throw std::invalid_argument("null or misaligned NVFP4 pointer (requires " + std::to_string(alignment) + " bytes)");
}

int64_t checked_elements(long long rows, long long cols) {
    if (rows <= 0 || cols <= 0 || rows > INT32_MAX || cols > INT32_MAX || rows % 128 || cols % 128)
        throw std::invalid_argument("NVFP4 dimensions must be positive int32 multiples of 128");
    return static_cast<int64_t>(rows) * cols;
}

void check_quant(long long rows, long long cols, void* y, void* scales, void* global_scale,
                 const void* x, const void* amax) {
    if (checked_elements(rows, cols) / (8 * 256) > INT32_MAX)
        throw std::invalid_argument("NVFP4 quantization exceeds CUDA grid.x limit");
    check_pointer(y, 4);
    check_pointer(scales, 1);
    check_pointer(global_scale, 4);
    check_pointer(x, 16);
    check_pointer(amax, 4);
}

void check_rht(long long rows, long long cols, bool transpose, void* y, void* scales,
               void* global_scale, void* scratch, void* max_scale, const void* h, const void* x) {
    const int64_t elements = checked_elements(rows, cols);
    // The flattened TMA axis uses signed int32 coordinates. The two
    // transposed maps instead have separate, already checked row/column axes.
    if (!transpose && elements / 128 > (int64_t{1} << 31))
        throw std::invalid_argument("RHT128 flattened TMA dimension exceeds signed coordinate range");
    if ((transpose ? cols : rows) / 64 > 65535)
        throw std::invalid_argument("RHT128 scale conversion exceeds CUDA grid.y limit");
    check_pointer(y, 8);
    check_pointer(scales, 8);
    check_pointer(global_scale, 4);
    check_pointer(scratch, 16);
    check_pointer(max_scale, 4);
    check_pointer(h, 16);
    check_pointer(x, 16);
}
}

#define H3NVFP4_GUARD(...)                                     \
    do {                                                       \
        try {                                                  \
            __VA_ARGS__;                                       \
            return nullptr;                                    \
        } catch (const std::exception& e) {                    \
            h3nvfp4_error = e.what();                          \
        } catch (...) {                                        \
            h3nvfp4_error = "unknown h3 nvfp4 native failure"; \
        }                                                      \
        return h3nvfp4_error.c_str();                          \
    } while (0)

extern "C" const char* h3nvfp4_four_six_fp4(
    void* y, void* scales, void* global_scale,
    const void* x, const void* amax,
    double scale_override, long long rows, long long cols,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(check_quant(rows, cols, y, scales, global_scale, x, amax);
    four_six_fp4(
        reinterpret_cast<__nv_fp4x4_e2m1*>(y),
        reinterpret_cast<__nv_fp8_e4m3*>(scales),
        reinterpret_cast<float*>(global_scale),
        reinterpret_cast<const nv_bfloat16*>(x),
        reinterpret_cast<const float*>(amax),
        static_cast<float>(scale_override),
        static_cast<long>(rows), static_cast<long>(cols),
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_four_six_fp4_padded(
    void* y, void* scales, void* global_scale,
    const void* x, const void* amax,
    double scale_override, long long padded_rows, long long valid_rows, long long cols,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(
        check_quant(padded_rows, cols, y, scales, global_scale, x, amax);
        if (valid_rows <= 0 || valid_rows > padded_rows)
            throw std::invalid_argument("NVFP4 valid_rows must be in [1, padded_rows]");
        four_six_fp4_padded(
            reinterpret_cast<__nv_fp4x4_e2m1*>(y),
            reinterpret_cast<__nv_fp8_e4m3*>(scales),
            reinterpret_cast<float*>(global_scale),
            reinterpret_cast<const nv_bfloat16*>(x),
            reinterpret_cast<const float*>(amax),
            static_cast<float>(scale_override),
            static_cast<long>(padded_rows), static_cast<long>(valid_rows), static_cast<long>(cols),
            reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_rtn_fp4(
    void* y, void* scales, void* global_scale,
    const void* x, const void* amax,
    double scale_override, long long rows, long long cols,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(check_quant(rows, cols, y, scales, global_scale, x, amax);
    rtn_fp4(
        reinterpret_cast<__nv_fp4x4_e2m1*>(y),
        reinterpret_cast<__nv_fp8_e4m3*>(scales),
        reinterpret_cast<float*>(global_scale),
        reinterpret_cast<const nv_bfloat16*>(x),
        reinterpret_cast<const float*>(amax),
        static_cast<float>(scale_override),
        static_cast<long>(rows), static_cast<long>(cols),
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_eden_fp4(
    void* y, void* scales, void* global_scale,
    const void* x, const void* amax,
    double scale_override, long long seed,
    long long rows, long long cols,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(check_quant(rows, cols, y, scales, global_scale, x, amax);
    eden_fp4(
        reinterpret_cast<__nv_fp4x4_e2m1*>(y),
        reinterpret_cast<__nv_fp8_e4m3*>(scales),
        reinterpret_cast<float*>(global_scale),
        reinterpret_cast<const nv_bfloat16*>(x),
        reinterpret_cast<const float*>(amax),
        static_cast<float>(scale_override), static_cast<long>(seed),
        static_cast<long>(rows), static_cast<long>(cols),
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_rht128_eden(
    void* y, void* scales, void* global_scale,
    void* scratch_scales, void* max_scale,
    const void* h, const void* x, long long seed,
    long long rows, long long cols,
    double fp4_max, double fp8_max, int transpose, int device,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(check_rht(rows, cols, transpose != 0, y, scales, global_scale, scratch_scales, max_scale, h, x);
    transform_rht128_eden(
        reinterpret_cast<__nv_fp4x2_storage_t*>(y),
        reinterpret_cast<__nv_fp8_e4m3*>(scales),
        reinterpret_cast<float*>(global_scale),
        reinterpret_cast<nv_bfloat16*>(scratch_scales),
        reinterpret_cast<unsigned*>(max_scale),
        reinterpret_cast<const nv_bfloat16*>(h),
        reinterpret_cast<const nv_bfloat16*>(x),
        static_cast<long>(seed), static_cast<float>(fp4_max), static_cast<float>(fp8_max),
        static_cast<int>(rows), static_cast<int>(cols), transpose != 0, device,
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_rht128_eden_padded(
    void* y, void* scales, void* global_scale,
    void* scratch_scales, void* max_scale,
    const void* h, const void* x, long long seed,
    long long padded_rows, long long valid_rows, long long cols,
    double fp4_max, double fp8_max, int transpose, int device,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(
        check_rht(padded_rows, cols, transpose != 0, y, scales, global_scale, scratch_scales, max_scale, h, x);
        if (valid_rows <= 0 || valid_rows > padded_rows)
            throw std::invalid_argument("RHT128 valid_rows must be in [1, padded_rows]");
        if (transpose != 0 && valid_rows != padded_rows)
            throw std::invalid_argument("RHT128 transposed padded rows are unsupported");
        transform_rht128_eden_padded(
            reinterpret_cast<__nv_fp4x2_storage_t*>(y),
            reinterpret_cast<__nv_fp8_e4m3*>(scales),
            reinterpret_cast<float*>(global_scale),
            reinterpret_cast<nv_bfloat16*>(scratch_scales),
            reinterpret_cast<unsigned*>(max_scale),
            reinterpret_cast<const nv_bfloat16*>(h),
            reinterpret_cast<const nv_bfloat16*>(x),
            static_cast<long>(seed), static_cast<float>(fp4_max), static_cast<float>(fp8_max),
            static_cast<int>(padded_rows), static_cast<int>(valid_rows), static_cast<int>(cols),
            transpose != 0, device,
            reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" const char* h3nvfp4_rht128_requant(
    void* y, void* scales, void* global_scale,
    void* scratch_scales, void* max_scale,
    const void* h, const void* x, const void* x_scales, const void* x_global_scale,
    long long seed,
    long long rows, long long cols,
    double fp4_max, double fp8_max, int device,
    std::uintptr_t stream) {
    H3NVFP4_GUARD(check_rht(rows, cols, true, y, scales, global_scale, scratch_scales, max_scale, h, x);
    check_pointer(x_scales, 4);
    check_pointer(x_global_scale, 4);
    rht128_requant(
        reinterpret_cast<__nv_fp4x2_storage_t*>(y),
        reinterpret_cast<__nv_fp8_e4m3*>(scales),
        reinterpret_cast<float*>(global_scale),
        reinterpret_cast<nv_bfloat16*>(scratch_scales),
        reinterpret_cast<unsigned*>(max_scale),
        reinterpret_cast<const nv_bfloat16*>(h),
        reinterpret_cast<const __nv_fp4x2_storage_t*>(x),
        reinterpret_cast<const __nv_fp8_e4m3*>(x_scales),
        reinterpret_cast<const float*>(x_global_scale),
        static_cast<long>(seed), static_cast<float>(fp4_max), static_cast<float>(fp8_max),
        static_cast<int>(rows), static_cast<int>(cols), device,
        reinterpret_cast<cudaStream_t>(stream)));
}
