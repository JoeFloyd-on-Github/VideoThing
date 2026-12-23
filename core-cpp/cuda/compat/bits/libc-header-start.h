/*
 * Compatibility shim for CUDA 12.8 (Pascal sm_61) + glibc >= 2.41 (Ubuntu 26.04).
 * glibc 2.41+ exposes C23 cospi/sinpi/rsqrt with noexcept(true), which collides
 * with CUDA 12.8's crt/math_functions.h declarations.
 * NOTE: Intentionally no include guard — glibc headers include this multiple times.
 */
#include_next <bits/libc-header-start.h>
#ifdef __CUDACC__
#undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
#endif
