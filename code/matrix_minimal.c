/* Companion C11 Implementation: matrix_minimal.c
 *
 * Self-contained publication library implementing:
 *   - Track 1: Exact integer matrix multiplication (int64_t with automatic
 *     certified 128-bit and 256-bit intermediate overflow protection) for
 *     Classical, Winograd (1968), Strassen (1969), Pruned F_5^d Affine-Hyperplane
 *     Incidence, and Blind 4-Term Hybrid Incidence-Additive Decomposition with
 *     per-row residual incidence folding and verified minimum-cost plan selection.
 *   - Track 2: Exact arbitrary IEEE-754 BF16 multi-bank matrix multiplication
 *     for Per-Cell 2^-266, UCNN/Tapson 128-Odd-Bin Reverse Suffix Fold,
 *     Odd-Group Subset-DAG Stream, Shared 4-Column Signed-Ternary Horner (T4),
 *     and true single-rounded Sequential BF16 / FP32 FMA baselines.
 *
 * Compiled with MSVC: /O2 /MT /LD /std:c11 /W4 /WX (0 warnings), and portable
 * ISO C11 / GCC / Clang (-std=c11 -Wall -Wextra -Werror -Wpedantic).
 */

#include "matrix_minimal.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#define MM_HAS_SSE2_I64 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define MM_HAS_SSE2_I64 1
#else
#define MM_HAS_SSE2_I64 0
#endif

/* =========================================================================
 * Common Portable Bit, 128-Bit (mm_i128), and 256-Bit (mm_i256) Helpers
 * ========================================================================= */

static uint32_t mm_ctz32_nonzero(uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    unsigned long idx = 0ul;
    _BitScanForward(&idx, (unsigned long)v);
    return (uint32_t)idx;
#elif defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(v);
#else
    uint32_t c = 0u;
    while ((v & 1u) == 0u) {
        v >>= 1;
        c++;
    }
    return c;
#endif
}

static uint32_t mm_popcount32(uint32_t v) {
    uint32_t c = 0u;
    while (v != 0u) {
        v &= (v - 1u);
        c++;
    }
    return c;
}

static uint32_t mm_bitlen64(uint64_t v) {
    if (v == 0ULL) return 0u;
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    unsigned long idx = 0ul;
    _BitScanReverse64(&idx, v);
    return (uint32_t)idx + 1u;
#elif defined(__GNUC__) || defined(__clang__)
    return 64u - (uint32_t)__builtin_clzll(v);
#else
    uint32_t b = 0u;
    while (v != 0u) {
        v >>= 1;
        b++;
    }
    return b;
#endif
}

static uint32_t mm_ceil_log2_u32(uint32_t n) {
    if (n <= 1u) return 0u;
    uint32_t v = n - 1u;
    uint32_t r = 0u;
    while (v != 0u) {
        v >>= 1;
        r++;
    }
    return r;
}

static uint64_t mm_abs_i64(int64_t v) {
    return (v < 0) ? ((uint64_t)(-(v + 1)) + 1ULL) : (uint64_t)v;
}

static uint64_t mm_max_abs_i64(const int64_t *arr, size_t count) {
    uint64_t m = 0ULL;
    for (size_t i = 0u; i < count; i++) {
        uint64_t a = mm_abs_i64(arr[i]);
        if (a > m) m = a;
    }
    return m;
}

#if defined(__SIZEOF_INT128__) && !defined(MM_FORCE_PORTABLE_I128)
#define MM_HAS_NATIVE_I128 1
__extension__ typedef __int128 mm_native_i128;
__extension__ typedef unsigned __int128 mm_native_u128;
#else
#define MM_HAS_NATIVE_I128 0
#endif

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64) && !defined(MM_FORCE_PORTABLE_I128)
#define MM_HAS_MSVC_X64_INTRINSICS 1
#else
#define MM_HAS_MSVC_X64_INTRINSICS 0
#endif

MM_API int mm_get_build_info(mm_build_info *out_info) {
    if (!out_info) return MM_BAD_ARGUMENT;
#if defined(__clang__)
    out_info->compiler_family = "Clang";
    out_info->compiler_version_major = (uint32_t)__clang_major__;
    out_info->compiler_version_minor = (uint32_t)__clang_minor__;
    out_info->compiler_version_patch = (uint32_t)__clang_patchlevel__;
#elif defined(_MSC_VER)
    out_info->compiler_family = "MSVC";
    out_info->compiler_version_major = (uint32_t)(_MSC_VER / 100);
    out_info->compiler_version_minor = (uint32_t)(_MSC_VER % 100);
#if defined(_MSC_FULL_VER)
    out_info->compiler_version_patch = (uint32_t)(_MSC_FULL_VER % 100000);
#else
    out_info->compiler_version_patch = 0u;
#endif
#elif defined(__GNUC__)
    out_info->compiler_family = "GCC";
    out_info->compiler_version_major = (uint32_t)__GNUC__;
    out_info->compiler_version_minor = (uint32_t)__GNUC_MINOR__;
#if defined(__GNUC_PATCHLEVEL__)
    out_info->compiler_version_patch = (uint32_t)__GNUC_PATCHLEVEL__;
#else
    out_info->compiler_version_patch = 0u;
#endif
#else
    out_info->compiler_family = "ISO-C";
    out_info->compiler_version_major = 0u;
    out_info->compiler_version_minor = 0u;
    out_info->compiler_version_patch = 0u;
#endif
#if defined(__STDC_VERSION__)
    out_info->stdc_version = (uint64_t)__STDC_VERSION__;
#else
    out_info->stdc_version = 0ULL;
#endif
    out_info->has_native_i128 = (uint32_t)MM_HAS_NATIVE_I128;
    out_info->has_msvc_intrinsics = (uint32_t)MM_HAS_MSVC_X64_INTRINSICS;
    out_info->pointer_bits = (uint32_t)(sizeof(void *) * 8u);
    return MM_OK;
}

static uint64_t mm_u128_mul_u64(uint64_t x, uint64_t y, uint64_t *out_hi) {
#if MM_HAS_MSVC_X64_INTRINSICS
    return _umul128(x, y, out_hi);
#elif MM_HAS_NATIVE_I128
    mm_native_u128 p = (mm_native_u128)x * (mm_native_u128)y;
    *out_hi = (uint64_t)(p >> 64);
    return (uint64_t)p;
#else
    uint64_t x0 = x & 0xFFFFFFFFULL;
    uint64_t x1 = x >> 32;
    uint64_t y0 = y & 0xFFFFFFFFULL;
    uint64_t y1 = y >> 32;

    uint64_t p00 = x0 * y0;
    uint64_t p01 = x0 * y1;
    uint64_t p10 = x1 * y0;
    uint64_t p11 = x1 * y1;

    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *out_hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return (mid << 32) | (p00 & 0xFFFFFFFFULL);
#endif
}

static void mm_u128_divmod_u64(
    uint64_t uhi,
    uint64_t ulo,
    uint64_t ud,
    uint64_t *out_qhi,
    uint64_t *out_qlo,
    uint64_t *out_rem
) {
    uint64_t qhi = uhi / ud;
    uint64_t rem = uhi % ud;
#if MM_HAS_MSVC_X64_INTRINSICS && (_MSC_VER >= 1920)
    uint64_t r64 = 0ULL;
    uint64_t qlo = _udiv128(rem, ulo, ud, &r64);
    *out_qhi = qhi;
    *out_qlo = qlo;
    *out_rem = r64;
#elif MM_HAS_NATIVE_I128 && !defined(_WIN32)
    mm_native_u128 num = (((mm_native_u128)rem) << 64) | (mm_native_u128)ulo;
    *out_qhi = qhi;
    *out_qlo = (uint64_t)(num / (mm_native_u128)ud);
    *out_rem = (uint64_t)(num % (mm_native_u128)ud);
#else
    uint64_t qlo = 0ULL;
    for (int bit = 63; bit >= 0; bit--) {
        uint64_t top = (rem >> 63) & 1ULL;
        rem = (rem << 1) | ((ulo >> bit) & 1ULL);
        if (top != 0ULL || rem >= ud) {
            rem -= ud;
            qlo |= (1ULL << bit);
        }
    }
    *out_qhi = qhi;
    *out_qlo = qlo;
    *out_rem = rem;
#endif
}

/* Portable signed 128-bit two's-complement intermediate type `mm_i128` */
#if MM_HAS_NATIVE_I128

typedef mm_native_i128 mm_i128;
typedef mm_native_u128 mm_u128;

static mm_i128 mm_i128_zero(void) { return (mm_i128)0; }
static mm_i128 mm_i128_from_i64(int64_t v) { return (mm_i128)v; }
static int mm_i128_is_zero(mm_i128 a) { return a == (mm_i128)0; }
static int mm_i128_is_neg(mm_i128 a) { return a < (mm_i128)0; }
static mm_i128 mm_i128_add(mm_i128 a, mm_i128 b) { return (mm_i128)((mm_u128)a + (mm_u128)b); }
static mm_i128 mm_i128_sub(mm_i128 a, mm_i128 b) { return (mm_i128)((mm_u128)a - (mm_u128)b); }
static mm_i128 mm_i128_neg(mm_i128 a) { return (mm_i128)(~((mm_u128)a) + (mm_u128)1u); }
static mm_i128 mm_i128_mul_i64(int64_t a, int64_t b) { return (mm_i128)a * (mm_i128)b; }
static mm_i128 mm_i128_mul(mm_i128 a, mm_i128 b) { return (mm_i128)((mm_u128)a * (mm_u128)b); }

static void mm_i128_tc_limbs(mm_i128 a, uint64_t *out_lo, uint64_t *out_hi) {
    mm_u128 u = (mm_u128)a;
    *out_lo = (uint64_t)u;
    *out_hi = (uint64_t)(u >> 64);
}

static void mm_i128_abs_limbs(mm_i128 a, uint64_t *out_lo, uint64_t *out_hi) {
    mm_u128 u = (a < (mm_i128)0) ? (~((mm_u128)a) + (mm_u128)1u) : (mm_u128)a;
    *out_lo = (uint64_t)u;
    *out_hi = (uint64_t)(u >> 64);
}

static void mm_i128_divmod_pos_i64(mm_i128 a, int64_t d, mm_i128 *out_q, int64_t *out_r) {
#if !defined(_WIN32)
    mm_i128 q = a / (mm_i128)d;
    int64_t r = (int64_t)(a % (mm_i128)d);
    if (out_q) *out_q = q;
    if (out_r) *out_r = r;
#else
    int neg = (a < (mm_i128)0);
    uint64_t ulo = 0ULL, uhi = 0ULL;
    mm_i128_abs_limbs(a, &ulo, &uhi);
    uint64_t qhi = 0ULL, qlo = 0ULL, rem = 0ULL;
    mm_u128_divmod_u64(uhi, ulo, (uint64_t)d, &qhi, &qlo, &rem);
    mm_u128 uq = (((mm_u128)qhi) << 64) | (mm_u128)qlo;
    mm_i128 q = neg ? (mm_i128)(~uq + (mm_u128)1u) : (mm_i128)uq;
    int64_t sr = neg ? -(int64_t)rem : (int64_t)rem;
    if (out_q) *out_q = q;
    if (out_r) *out_r = sr;
#endif
}

static int mm_i128_to_i64_checked(mm_i128 a, int64_t *out) {
    if (a < (mm_i128)INT64_MIN || a > (mm_i128)INT64_MAX) {
        return MM_ERR_OVERFLOW;
    }
    *out = (int64_t)a;
    return MM_OK;
}

#else

typedef struct mm_i128 {
    uint64_t lo;
    int64_t  hi;
} mm_i128;

static mm_i128 mm_i128_zero(void) {
    mm_i128 z = {0ULL, 0};
    return z;
}

static mm_i128 mm_i128_from_i64(int64_t v) {
    mm_i128 r;
    r.lo = (uint64_t)v;
    r.hi = (v < 0) ? -1 : 0;
    return r;
}

static int mm_i128_is_zero(mm_i128 a) {
    return (a.lo == 0ULL && a.hi == 0);
}

static int mm_i128_is_neg(mm_i128 a) {
    return (a.hi < 0);
}

static mm_i128 mm_i128_add(mm_i128 a, mm_i128 b) {
    mm_i128 r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = (int64_t)((uint64_t)a.hi + (uint64_t)b.hi + carry);
    return r;
}

static mm_i128 mm_i128_sub(mm_i128 a, mm_i128 b) {
    mm_i128 r;
    uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    r.lo = a.lo - b.lo;
    r.hi = (int64_t)((uint64_t)a.hi - (uint64_t)b.hi - borrow);
    return r;
}

static mm_i128 mm_i128_neg(mm_i128 a) {
    mm_i128 r;
    r.lo = ~a.lo + 1ULL;
    r.hi = (int64_t)(~((uint64_t)a.hi) + ((r.lo == 0ULL) ? 1ULL : 0ULL));
    return r;
}

static void mm_i128_tc_limbs(mm_i128 a, uint64_t *out_lo, uint64_t *out_hi) {
    *out_lo = a.lo;
    *out_hi = (uint64_t)a.hi;
}

static void mm_i128_abs_limbs(mm_i128 a, uint64_t *out_lo, uint64_t *out_hi) {
    if (a.hi < 0) {
        uint64_t lo = ~a.lo + 1ULL;
        uint64_t hi = ~((uint64_t)a.hi) + ((lo == 0ULL) ? 1ULL : 0ULL);
        *out_lo = lo;
        *out_hi = hi;
    } else {
        *out_lo = a.lo;
        *out_hi = (uint64_t)a.hi;
    }
}

static mm_i128 mm_i128_mul_i64(int64_t a, int64_t b) {
#if MM_HAS_MSVC_X64_INTRINSICS
    mm_i128 r;
    r.lo = (uint64_t)_mul128(a, b, &r.hi);
    return r;
#else
    uint64_t ua = mm_abs_i64(a);
    uint64_t ub = mm_abs_i64(b);
    uint64_t hi = 0ULL;
    uint64_t lo = mm_u128_mul_u64(ua, ub, &hi);
    mm_i128 r;
    r.lo = lo;
    r.hi = (int64_t)hi;
    if ((a < 0) ^ (b < 0)) {
        r = mm_i128_neg(r);
    }
    return r;
#endif
}

static mm_i128 mm_i128_mul(mm_i128 a, mm_i128 b) {
    uint64_t hi_prod = 0ULL;
    uint64_t lo_prod = mm_u128_mul_u64(a.lo, b.lo, &hi_prod);
    uint64_t cross = a.lo * (uint64_t)b.hi + (uint64_t)a.hi * b.lo;
    mm_i128 r;
    r.lo = lo_prod;
    r.hi = (int64_t)(hi_prod + cross);
    return r;
}

static void mm_i128_divmod_pos_i64(mm_i128 a, int64_t d, mm_i128 *out_q, int64_t *out_r) {
    int neg = (a.hi < 0);
    uint64_t ulo = 0ULL, uhi = 0ULL;
    mm_i128_abs_limbs(a, &ulo, &uhi);
    uint64_t qhi = 0ULL, qlo = 0ULL, rem = 0ULL;
    mm_u128_divmod_u64(uhi, ulo, (uint64_t)d, &qhi, &qlo, &rem);
    mm_i128 q;
    q.lo = qlo;
    q.hi = (int64_t)qhi;
    int64_t sr = (int64_t)rem;
    if (neg) {
        q = mm_i128_neg(q);
        sr = -sr;
    }
    if (out_q) *out_q = q;
    if (out_r) *out_r = sr;
}

static int mm_i128_to_i64_checked(mm_i128 a, int64_t *out) {
    if (a.hi == 0 && (a.lo >> 63) == 0ULL) {
        *out = (int64_t)a.lo;
        return MM_OK;
    }
    if (a.hi == -1 && (a.lo >> 63) == 1ULL) {
        if (a.lo == 0x8000000000000000ULL) {
            *out = INT64_MIN;
        } else {
            *out = -(int64_t)(~a.lo + 1ULL);
        }
        return MM_OK;
    }
    return MM_ERR_OVERFLOW;
}

#endif

static int mm_checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    return mm_i128_to_i64_checked(mm_i128_add(mm_i128_from_i64(a), mm_i128_from_i64(b)), out);
}

static int mm_checked_sub_i64(int64_t a, int64_t b, int64_t *out) {
    return mm_i128_to_i64_checked(mm_i128_sub(mm_i128_from_i64(a), mm_i128_from_i64(b)), out);
}

static uint32_t mm_i128_mag_bitlen(mm_i128 a) {
    uint64_t lo = 0ULL, hi = 0ULL;
    mm_i128_abs_limbs(a, &lo, &hi);
    if (hi != 0ULL) return 64u + mm_bitlen64(hi);
    return mm_bitlen64(lo);
}

static int64_t gcd_i64(int64_t a, int64_t b) {
    uint64_t ua = mm_abs_i64(a);
    uint64_t ub = mm_abs_i64(b);
    while (ub != 0u) {
        uint64_t r = ua % ub;
        ua = ub;
        ub = r;
    }
    return (int64_t)ua;
}

static int64_t gcd_pos_i64_i128(int64_t g_pos, mm_i128 val) {
    if (g_pos <= 1) return g_pos;
    int64_t rem = 0;
    mm_i128_divmod_pos_i64(val, g_pos, NULL, &rem);
    return gcd_i64(g_pos, rem);
}

/* Portable signed 256-bit two's-complement fallback for extreme dual-64-bit cancellations */
typedef struct mm_i256 {
    uint64_t w[4];
} mm_i256;

static mm_i256 mm_i256_zero(void) {
    mm_i256 z = {{0ULL, 0ULL, 0ULL, 0ULL}};
    return z;
}

static mm_i256 mm_i256_from_i64(int64_t v) {
    uint64_t ext = (v < 0) ? ~0ULL : 0ULL;
    mm_i256 r;
    r.w[0] = (uint64_t)v;
    r.w[1] = ext;
    r.w[2] = ext;
    r.w[3] = ext;
    return r;
}

static mm_i256 mm_i256_add(mm_i256 a, mm_i256 b) {
    mm_i256 r;
    uint64_t c = 0ULL;
    for (int i = 0; i < 4; i++) {
        uint64_t s1 = a.w[i] + b.w[i];
        uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        r.w[i] = s2;
        c = c1 + c2;
    }
    return r;
}

static mm_i256 mm_i256_sub(mm_i256 a, mm_i256 b) {
    mm_i256 r;
    uint64_t brw = 0ULL;
    for (int i = 0; i < 4; i++) {
        uint64_t bi = b.w[i] + brw;
        uint64_t b1 = (bi < b.w[i]) ? 1ULL : 0ULL;
        uint64_t b2 = (a.w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = a.w[i] - bi;
        brw = b1 | b2;
    }
    return r;
}

static mm_i256 mm_i256_neg(mm_i256 a) {
    mm_i256 r;
    uint64_t c = 1ULL;
    for (int i = 0; i < 4; i++) {
        uint64_t inv = ~a.w[i];
        uint64_t s = inv + c;
        c = (s < inv) ? 1ULL : 0ULL;
        r.w[i] = s;
    }
    return r;
}

static mm_i256 mm_i256_mul_i128(mm_i128 a, mm_i128 b) {
    int neg = mm_i128_is_neg(a) ^ mm_i128_is_neg(b);
    uint64_t a_limb[2], b_limb[2];
    mm_i128_abs_limbs(a, &a_limb[0], &a_limb[1]);
    mm_i128_abs_limbs(b, &b_limb[0], &b_limb[1]);

    mm_i256 acc = mm_i256_zero();
    for (int i = 0; i < 2; i++) {
        if (a_limb[i] == 0ULL) continue;
        for (int j = 0; j < 2; j++) {
            if (b_limb[j] == 0ULL) continue;
            uint64_t hi = 0ULL;
            uint64_t lo = mm_u128_mul_u64(a_limb[i], b_limb[j], &hi);
            int k = i + j;
            uint64_t s0 = acc.w[k] + lo;
            uint64_t c = (s0 < acc.w[k]) ? 1ULL : 0ULL;
            acc.w[k] = s0;
            uint64_t s1 = acc.w[k + 1] + hi;
            uint64_t c1 = (s1 < acc.w[k + 1]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + c;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            acc.w[k + 1] = s2;
            c = c1 + c2;
            for (int m = k + 2; c != 0ULL && m < 4; m++) {
                uint64_t sm = acc.w[m] + c;
                c = (sm < acc.w[m]) ? 1ULL : 0ULL;
                acc.w[m] = sm;
            }
        }
    }
    if (neg && (acc.w[0] | acc.w[1] | acc.w[2] | acc.w[3]) != 0ULL) {
        acc = mm_i256_neg(acc);
    }
    return acc;
}

static mm_i256 mm_i256_mul_low(mm_i256 a, mm_i256 b) {
    /* Full 4-limb two's-complement product mod 2^256 (exact whenever result < 2^255) */
    mm_i256 acc = mm_i256_zero();
    for (int i = 0; i < 4; i++) {
        if (a.w[i] == 0ULL) continue;
        for (int j = 0; i + j < 4; j++) {
            if (b.w[j] == 0ULL) continue;
            uint64_t hi = 0ULL;
            uint64_t lo = mm_u128_mul_u64(a.w[i], b.w[j], &hi);
            int k = i + j;
            uint64_t s0 = acc.w[k] + lo;
            uint64_t c = (s0 < acc.w[k]) ? 1ULL : 0ULL;
            acc.w[k] = s0;
            if (k + 1 < 4) {
                uint64_t s1 = acc.w[k + 1] + hi;
                uint64_t c1 = (s1 < acc.w[k + 1]) ? 1ULL : 0ULL;
                uint64_t s2 = s1 + c;
                uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
                acc.w[k + 1] = s2;
                c = c1 + c2;
                for (int m = k + 2; c != 0ULL && m < 4; m++) {
                    uint64_t sm = acc.w[m] + c;
                    c = (sm < acc.w[m]) ? 1ULL : 0ULL;
                    acc.w[m] = sm;
                }
            }
        }
    }
    return acc;
}

static mm_i256 mm_i256_div_pos_i64(mm_i256 a, int64_t d) {
    int neg = ((a.w[3] >> 63) & 1ULL) != 0ULL;
    mm_i256 mag = neg ? mm_i256_neg(a) : a;
    mm_i256 q = mm_i256_zero();
    uint64_t rem = 0ULL;
    uint64_t ud = (uint64_t)d;
    for (int i = 3; i >= 0; i--) {
        uint64_t qhi_unused = 0ULL, qlo = 0ULL, r_next = 0ULL;
        mm_u128_divmod_u64(rem, mag.w[i], ud, &qhi_unused, &qlo, &r_next);
        q.w[i] = qlo;
        rem = r_next;
    }
    if (neg && (q.w[0] | q.w[1] | q.w[2] | q.w[3]) != 0ULL) {
        q = mm_i256_neg(q);
    }
    return q;
}

static int mm_i256_to_i64_checked(mm_i256 a, int64_t *out) {
    if ((a.w[3] >> 63) == 0ULL) {
        if (a.w[3] == 0ULL && a.w[2] == 0ULL && a.w[1] == 0ULL && (a.w[0] >> 63) == 0ULL) {
            *out = (int64_t)a.w[0];
            return MM_OK;
        }
        return MM_ERR_OVERFLOW;
    }
    if (a.w[3] == ~0ULL && a.w[2] == ~0ULL && a.w[1] == ~0ULL && (a.w[0] >> 63) == 1ULL) {
        if (a.w[0] == 0x8000000000000000ULL) {
            *out = INT64_MIN;
        } else {
            *out = -(int64_t)(~a.w[0] + 1ULL);
        }
        return MM_OK;
    }
    return MM_ERR_OVERFLOW;
}

/* =========================================================================
 * Track 1.1: Classical O(M*N*P) Cache-Friendly i-k-j Matrix Product
 * ========================================================================= */

MM_API int matmul_classical_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!a_mat || !b_mat || !out_mat || m_rows == 0u || n_inner == 0u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }

    if (counters) {
        uint64_t muls = (uint64_t)m_rows * (uint64_t)n_inner * (uint64_t)p_cols;
        uint64_t adds = (uint64_t)m_rows * (uint64_t)(n_inner - 1u) * (uint64_t)p_cols;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = muls + adds;
    }

    uint64_t max_a = mm_max_abs_i64(a_mat, (size_t)m_rows * (size_t)n_inner);
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n_inner * (size_t)p_cols);
    if (max_a == 0ULL || max_b == 0ULL) {
        memset(out_mat, 0, (size_t)m_rows * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = mm_bitlen64(max_a) + mm_bitlen64(max_b) + mm_ceil_log2_u32(n_inner + 1u);

    if (req_bits <= 62u) {
        memset(out_mat, 0, (size_t)m_rows * (size_t)p_cols * sizeof(int64_t));
        for (uint32_t i = 0u; i < m_rows; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            const int64_t * __restrict a_row = a_mat + (size_t)i * n_inner;
            for (uint32_t k = 0u; k < n_inner; k++) {
                int64_t aik = a_row[k];
                const int64_t * __restrict b_row = b_mat + (size_t)k * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] += aik * b_row[j];
                }
            }
        }
        return MM_OK;
    }

    if (req_bits <= 126u) {
        mm_i128 *row_acc = (mm_i128 *)malloc((size_t)p_cols * sizeof(mm_i128));
        if (!row_acc) return MM_ALLOCATION_FAILED;
        for (uint32_t i = 0u; i < m_rows; i++) {
            for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i128_zero();
            const int64_t * __restrict a_row = a_mat + (size_t)i * n_inner;
            for (uint32_t k = 0u; k < n_inner; k++) {
                int64_t aik = a_row[k];
                if (aik == 0) continue;
                const int64_t * __restrict b_row = b_mat + (size_t)k * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_acc[j] = mm_i128_add(row_acc[j], mm_i128_mul_i64(aik, b_row[j]));
                }
            }
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                if (mm_i128_to_i64_checked(row_acc[j], &out_row[j]) != MM_OK) {
                    free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        return MM_OK;
    }

    {
        mm_i256 *row_acc = (mm_i256 *)malloc((size_t)p_cols * sizeof(mm_i256));
        if (!row_acc) return MM_ALLOCATION_FAILED;
        for (uint32_t i = 0u; i < m_rows; i++) {
            for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i256_zero();
            const int64_t * __restrict a_row = a_mat + (size_t)i * n_inner;
            for (uint32_t k = 0u; k < n_inner; k++) {
                mm_i128 aik = mm_i128_from_i64(a_row[k]);
                if (mm_i128_is_zero(aik)) continue;
                const int64_t * __restrict b_row = b_mat + (size_t)k * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(aik, mm_i128_from_i64(b_row[j])));
                }
            }
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                if (mm_i256_to_i64_checked(row_acc[j], &out_row[j]) != MM_OK) {
                    free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        return MM_OK;
    }
}

/* =========================================================================
 * Track 1.2: Shmuel Winograd (1968) Inner-Product Pairing
 * ========================================================================= */

MM_API int matmul_winograd1968_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!a_mat || !b_mat || !out_mat || m_rows == 0u || n_inner == 0u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }

    uint32_t h = n_inner >> 1;
    uint32_t is_odd = n_inner & 1u;

    if (counters) {
        uint64_t M = m_rows, P = p_cols, H = h;
        uint64_t muls = 0u, adds = 0u;
        if (H == 0u) {
            muls = M * P;
            adds = 0u;
        } else {
            muls = (M * H) + (P * H) + (M * P * H) + (is_odd ? (M * P) : 0u);
            uint64_t alpha_adds = M * (H - 1u);
            uint64_t beta_adds  = P * (H - 1u);
            uint64_t cell_adds  = M * P * (3u * H + 1u + (is_odd ? 1u : 0u));
            adds = alpha_adds + beta_adds + cell_adds;
        }
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = muls + adds;
    }

    uint64_t max_a = mm_max_abs_i64(a_mat, (size_t)m_rows * (size_t)n_inner);
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n_inner * (size_t)p_cols);
    if (max_a == 0ULL || max_b == 0ULL) {
        memset(out_mat, 0, (size_t)m_rows * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint64_t max_ab = (max_a > max_b) ? max_a : max_b;
    uint32_t req_bits = 2u * mm_bitlen64(max_ab) + mm_ceil_log2_u32(n_inner + 1u) + 3u;

    if (req_bits <= 62u) {
        int64_t *alpha = (int64_t *)calloc(m_rows, sizeof(int64_t));
        int64_t *beta  = (int64_t *)calloc(p_cols, sizeof(int64_t));
        if (!alpha || !beta) {
            free(alpha);
            free(beta);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t i = 0u; i < m_rows; i++) {
            const int64_t * __restrict a_row = a_mat + (size_t)i * n_inner;
            int64_t acc = 0;
            for (uint32_t k = 0u; k < h; k++) {
                acc += a_row[2u * k] * a_row[2u * k + 1u];
            }
            alpha[i] = acc;
        }

        for (uint32_t k = 0u; k < h; k++) {
            const int64_t * __restrict b0 = b_mat + (size_t)(2u * k) * p_cols;
            const int64_t * __restrict b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                beta[j] += b0[j] * b1[j];
            }
        }

        const int64_t *b_last = is_odd ? (b_mat + (size_t)(n_inner - 1u) * p_cols) : NULL;
        for (uint32_t i = 0u; i < m_rows; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            const int64_t * __restrict a_row = a_mat + (size_t)i * n_inner;
            int64_t neg_ai = -alpha[i];

            if (is_odd) {
                int64_t a_tail = a_row[n_inner - 1u];
                if (h == 0u) {
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        out_row[j] = a_tail * b_last[j];
                    }
                } else {
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        out_row[j] = neg_ai - beta[j] + a_tail * b_last[j];
                    }
                }
            } else {
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] = neg_ai - beta[j];
                }
            }

            for (uint32_t k = 0u; k < h; k++) {
                int64_t a0 = a_row[2u * k];
                int64_t a1 = a_row[2u * k + 1u];
                const int64_t * __restrict b0 = b_mat + (size_t)(2u * k) * p_cols;
                const int64_t * __restrict b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] += (a0 + b1[j]) * (a1 + b0[j]);
                }
            }
        }

        free(alpha);
        free(beta);
        return MM_OK;
    }

    if (req_bits <= 126u) {
        mm_i128 *alpha = (mm_i128 *)calloc(m_rows, sizeof(mm_i128));
        mm_i128 *beta  = (mm_i128 *)calloc(p_cols, sizeof(mm_i128));
        mm_i128 *row_acc = (mm_i128 *)malloc((size_t)p_cols * sizeof(mm_i128));
        if (!alpha || !beta || !row_acc) {
            free(alpha); free(beta); free(row_acc);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t i = 0u; i < m_rows; i++) {
            const int64_t *a_row = a_mat + (size_t)i * n_inner;
            mm_i128 acc = mm_i128_zero();
            for (uint32_t k = 0u; k < h; k++) {
                acc = mm_i128_add(acc, mm_i128_mul_i64(a_row[2u * k], a_row[2u * k + 1u]));
            }
            alpha[i] = acc;
        }
        for (uint32_t k = 0u; k < h; k++) {
            const int64_t *b0 = b_mat + (size_t)(2u * k) * p_cols;
            const int64_t *b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                beta[j] = mm_i128_add(beta[j], mm_i128_mul_i64(b0[j], b1[j]));
            }
        }
        const int64_t *b_last = is_odd ? (b_mat + (size_t)(n_inner - 1u) * p_cols) : NULL;
        for (uint32_t i = 0u; i < m_rows; i++) {
            const int64_t *a_row = a_mat + (size_t)i * n_inner;
            mm_i128 neg_ai = mm_i128_neg(alpha[i]);
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i128 v = (h == 0u) ? mm_i128_zero() : mm_i128_sub(neg_ai, beta[j]);
                if (is_odd) {
                    v = mm_i128_add(v, mm_i128_mul_i64(a_row[n_inner - 1u], b_last[j]));
                }
                row_acc[j] = v;
            }
            for (uint32_t k = 0u; k < h; k++) {
                mm_i128 a0 = mm_i128_from_i64(a_row[2u * k]);
                mm_i128 a1 = mm_i128_from_i64(a_row[2u * k + 1u]);
                const int64_t *b0 = b_mat + (size_t)(2u * k) * p_cols;
                const int64_t *b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    mm_i128 s0 = mm_i128_add(a0, mm_i128_from_i64(b1[j]));
                    mm_i128 s1 = mm_i128_add(a1, mm_i128_from_i64(b0[j]));
                    row_acc[j] = mm_i128_add(row_acc[j], mm_i128_mul(s0, s1));
                }
            }
            int64_t *out_row = out_mat + (size_t)i * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                if (mm_i128_to_i64_checked(row_acc[j], &out_row[j]) != MM_OK) {
                    free(alpha); free(beta); free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(alpha); free(beta); free(row_acc);
        return MM_OK;
    }

    {
        mm_i256 *alpha = (mm_i256 *)calloc(m_rows, sizeof(mm_i256));
        mm_i256 *beta  = (mm_i256 *)calloc(p_cols, sizeof(mm_i256));
        mm_i256 *row_acc = (mm_i256 *)malloc((size_t)p_cols * sizeof(mm_i256));
        if (!alpha || !beta || !row_acc) {
            free(alpha); free(beta); free(row_acc);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t i = 0u; i < m_rows; i++) {
            const int64_t *a_row = a_mat + (size_t)i * n_inner;
            mm_i256 acc = mm_i256_zero();
            for (uint32_t k = 0u; k < h; k++) {
                acc = mm_i256_add(
                    acc,
                    mm_i256_mul_i128(mm_i128_from_i64(a_row[2u * k]), mm_i128_from_i64(a_row[2u * k + 1u]))
                );
            }
            alpha[i] = acc;
        }
        for (uint32_t k = 0u; k < h; k++) {
            const int64_t *b0 = b_mat + (size_t)(2u * k) * p_cols;
            const int64_t *b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                beta[j] = mm_i256_add(
                    beta[j],
                    mm_i256_mul_i128(mm_i128_from_i64(b0[j]), mm_i128_from_i64(b1[j]))
                );
            }
        }
        const int64_t *b_last = is_odd ? (b_mat + (size_t)(n_inner - 1u) * p_cols) : NULL;
        for (uint32_t i = 0u; i < m_rows; i++) {
            const int64_t *a_row = a_mat + (size_t)i * n_inner;
            mm_i256 neg_ai = mm_i256_neg(alpha[i]);
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i256 v = (h == 0u) ? mm_i256_zero() : mm_i256_sub(neg_ai, beta[j]);
                if (is_odd) {
                    v = mm_i256_add(
                        v,
                        mm_i256_mul_i128(mm_i128_from_i64(a_row[n_inner - 1u]), mm_i128_from_i64(b_last[j]))
                    );
                }
                row_acc[j] = v;
            }
            for (uint32_t k = 0u; k < h; k++) {
                mm_i128 a0 = mm_i128_from_i64(a_row[2u * k]);
                mm_i128 a1 = mm_i128_from_i64(a_row[2u * k + 1u]);
                const int64_t *b0 = b_mat + (size_t)(2u * k) * p_cols;
                const int64_t *b1 = b_mat + (size_t)(2u * k + 1u) * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    mm_i128 s0 = mm_i128_add(a0, mm_i128_from_i64(b1[j]));
                    mm_i128 s1 = mm_i128_add(a1, mm_i128_from_i64(b0[j]));
                    row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(s0, s1));
                }
            }
            int64_t *out_row = out_mat + (size_t)i * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                if (mm_i256_to_i64_checked(row_acc[j], &out_row[j]) != MM_OK) {
                    free(alpha); free(beta); free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(alpha); free(beta); free(row_acc);
        return MM_OK;
    }
}

/* =========================================================================
 * Track 1.3: Volker Strassen (1969) Recursive 7-Product Matrix Multiplication
 *            with Dynamic Odd-Dimension Border Peeling
 * ========================================================================= */

#define MM_DEFINE_STRASSEN_LANE(SFX, T, ZERO_FN, ADD_FN, SUB_FN, MUL_FN) \
static void mat_add_block_##SFX(uint32_t m, const T *a, size_t lda, const T *b, size_t ldb, T *dst, size_t ldd) { \
    for (uint32_t i = 0u; i < m; i++) { \
        const T * __restrict ar = a + (size_t)i * lda; \
        const T * __restrict br = b + (size_t)i * ldb; \
        T * __restrict dr = dst + (size_t)i * ldd; \
        for (uint32_t j = 0u; j < m; j++) dr[j] = ADD_FN(ar[j], br[j]); \
    } \
} \
static void mat_sub_block_##SFX(uint32_t m, const T *a, size_t lda, const T *b, size_t ldb, T *dst, size_t ldd) { \
    for (uint32_t i = 0u; i < m; i++) { \
        const T * __restrict ar = a + (size_t)i * lda; \
        const T * __restrict br = b + (size_t)i * ldb; \
        T * __restrict dr = dst + (size_t)i * ldd; \
        for (uint32_t j = 0u; j < m; j++) dr[j] = SUB_FN(ar[j], br[j]); \
    } \
} \
static void mat_copy_block_##SFX(uint32_t m, const T *src, size_t lds, T *dst, size_t ldd) { \
    for (uint32_t i = 0u; i < m; i++) { \
        memcpy(dst + (size_t)i * ldd, src + (size_t)i * lds, (size_t)m * sizeof(T)); \
    } \
} \
static void mat_acc_add_block_##SFX(uint32_t m, const T *src, size_t lds, T *dst, size_t ldd) { \
    for (uint32_t i = 0u; i < m; i++) { \
        const T * __restrict sr = src + (size_t)i * lds; \
        T * __restrict dr = dst + (size_t)i * ldd; \
        for (uint32_t j = 0u; j < m; j++) dr[j] = ADD_FN(dr[j], sr[j]); \
    } \
} \
static void mat_acc_sub_block_##SFX(uint32_t m, const T *src, size_t lds, T *dst, size_t ldd) { \
    for (uint32_t i = 0u; i < m; i++) { \
        const T * __restrict sr = src + (size_t)i * lds; \
        T * __restrict dr = dst + (size_t)i * ldd; \
        for (uint32_t j = 0u; j < m; j++) dr[j] = SUB_FN(dr[j], sr[j]); \
    } \
} \
static void strassen_rec_##SFX( \
    uint32_t n, const T *a, size_t lda, const T *b, size_t ldb, T *c, size_t ldc, uint32_t eff_leaf, T *scratch \
) { \
    if (n <= eff_leaf || n <= 1u) { \
        for (uint32_t i = 0u; i < n; i++) { \
            T * __restrict ci = c + (size_t)i * ldc; \
            for (uint32_t j = 0u; j < n; j++) ci[j] = ZERO_FN(); \
            const T * __restrict ai = a + (size_t)i * lda; \
            for (uint32_t k = 0u; k < n; k++) { \
                T aik = ai[k]; \
                const T * __restrict bk = b + (size_t)k * ldb; \
                for (uint32_t j = 0u; j < n; j++) { \
                    ci[j] = ADD_FN(ci[j], MUL_FN(aik, bk[j])); \
                } \
            } \
        } \
        return; \
    } \
    uint32_t m = n >> 1; \
    size_t mm = (size_t)m * (size_t)m; \
    T *t1 = scratch; \
    T *t2 = scratch + mm; \
    T *p  = scratch + 2u * mm; \
    T *child_scratch = scratch + 3u * mm; \
    const T *a11 = a, *a12 = a + m, *a21 = a + (size_t)m * lda, *a22 = a + (size_t)m * lda + m; \
    const T *b11 = b, *b12 = b + m, *b21 = b + (size_t)m * ldb, *b22 = b + (size_t)m * ldb + m; \
    T *c11 = c, *c12 = c + m, *c21 = c + (size_t)m * ldc, *c22 = c + (size_t)m * ldc + m; \
    mat_add_block_##SFX(m, a11, lda, a22, lda, t1, m); \
    mat_add_block_##SFX(m, b11, ldb, b22, ldb, t2, m); \
    strassen_rec_##SFX(m, t1, m, t2, m, p, m, eff_leaf, child_scratch); \
    mat_copy_block_##SFX(m, p, m, c11, ldc); \
    mat_copy_block_##SFX(m, p, m, c22, ldc); \
    mat_add_block_##SFX(m, a21, lda, a22, lda, t1, m); \
    strassen_rec_##SFX(m, t1, m, b11, ldb, p, m, eff_leaf, child_scratch); \
    mat_copy_block_##SFX(m, p, m, c21, ldc); \
    mat_acc_sub_block_##SFX(m, p, m, c22, ldc); \
    mat_sub_block_##SFX(m, b12, ldb, b22, ldb, t2, m); \
    strassen_rec_##SFX(m, a11, lda, t2, m, p, m, eff_leaf, child_scratch); \
    mat_copy_block_##SFX(m, p, m, c12, ldc); \
    mat_acc_add_block_##SFX(m, p, m, c22, ldc); \
    mat_sub_block_##SFX(m, b21, ldb, b11, ldb, t2, m); \
    strassen_rec_##SFX(m, a22, lda, t2, m, p, m, eff_leaf, child_scratch); \
    mat_acc_add_block_##SFX(m, p, m, c11, ldc); \
    mat_acc_add_block_##SFX(m, p, m, c21, ldc); \
    mat_add_block_##SFX(m, a11, lda, a12, lda, t1, m); \
    strassen_rec_##SFX(m, t1, m, b22, ldb, p, m, eff_leaf, child_scratch); \
    mat_acc_sub_block_##SFX(m, p, m, c11, ldc); \
    mat_acc_add_block_##SFX(m, p, m, c12, ldc); \
    mat_sub_block_##SFX(m, a21, lda, a11, lda, t1, m); \
    mat_add_block_##SFX(m, b11, ldb, b12, ldb, t2, m); \
    strassen_rec_##SFX(m, t1, m, t2, m, p, m, eff_leaf, child_scratch); \
    mat_acc_add_block_##SFX(m, p, m, c22, ldc); \
    mat_sub_block_##SFX(m, a12, lda, a22, lda, t1, m); \
    mat_add_block_##SFX(m, b21, ldb, b22, ldb, t2, m); \
    strassen_rec_##SFX(m, t1, m, t2, m, p, m, eff_leaf, child_scratch); \
    mat_acc_add_block_##SFX(m, p, m, c11, ldc); \
    if ((n & 1u) != 0u) { \
        uint32_t e = 2u * m; \
        const T * __restrict b_erow = b + (size_t)e * ldb; \
        for (uint32_t i = 0u; i < e; i++) { \
            T a_ie = a[(size_t)i * lda + e]; \
            T * __restrict ci = c + (size_t)i * ldc; \
            for (uint32_t j = 0u; j < e; j++) ci[j] = ADD_FN(ci[j], MUL_FN(a_ie, b_erow[j])); \
        } \
        T b_ee = b_erow[e]; \
        for (uint32_t i = 0u; i < e; i++) { \
            const T * __restrict ai = a + (size_t)i * lda; \
            T sum = MUL_FN(ai[e], b_ee); \
            for (uint32_t k = 0u; k < e; k++) sum = ADD_FN(sum, MUL_FN(ai[k], b[(size_t)k * ldb + e])); \
            c[(size_t)i * ldc + e] = sum; \
        } \
        const T * __restrict a_erow = a + (size_t)e * lda; \
        T * __restrict c_erow = c + (size_t)e * ldc; \
        T a_ee = a_erow[e]; \
        for (uint32_t j = 0u; j <= e; j++) c_erow[j] = MUL_FN(a_ee, b_erow[j]); \
        for (uint32_t k = 0u; k < e; k++) { \
            T a_ek = a_erow[k]; \
            const T * __restrict bk = b + (size_t)k * ldb; \
            for (uint32_t j = 0u; j <= e; j++) c_erow[j] = ADD_FN(c_erow[j], MUL_FN(a_ek, bk[j])); \
        } \
    } \
}

static int64_t mm_i64_zero_fn(void) { return 0; }
static int64_t mm_i64_add_fn(int64_t a, int64_t b) { return a + b; }
static int64_t mm_i64_sub_fn(int64_t a, int64_t b) { return a - b; }
static int64_t mm_i64_mul_fn(int64_t a, int64_t b) { return a * b; }

MM_DEFINE_STRASSEN_LANE(i64,  int64_t, mm_i64_zero_fn,  mm_i64_add_fn,  mm_i64_sub_fn,  mm_i64_mul_fn)
MM_DEFINE_STRASSEN_LANE(i128, mm_i128, mm_i128_zero,    mm_i128_add,    mm_i128_sub,    mm_i128_mul)
MM_DEFINE_STRASSEN_LANE(i256, mm_i256, mm_i256_zero,    mm_i256_add,    mm_i256_sub,    mm_i256_mul_low)

static size_t strassen_scratch_words(uint32_t n, uint32_t leaf) {
    size_t total = 0u;
    uint32_t cur = n;
    uint32_t eff_leaf = (leaf < 1u) ? 1u : leaf;
    while (cur > eff_leaf && cur > 1u) {
        uint32_t m = cur >> 1;
        total += 3u * (size_t)m * (size_t)m;
        cur = m;
    }
    return (total > 0u) ? total : 1u;
}

static void strassen_count_rec(uint32_t n, uint32_t eff_leaf, uint64_t *out_muls, uint64_t *out_adds) {
    if (n <= eff_leaf || n <= 1u) {
        uint64_t nn = n;
        *out_muls = nn * nn * nn;
        *out_adds = nn * nn * (nn - 1u);
        return;
    }
    uint32_t m = n >> 1;
    uint64_t child_muls = 0u, child_adds = 0u;
    strassen_count_rec(m, eff_leaf, &child_muls, &child_adds);
    uint64_t mm = (uint64_t)m * (uint64_t)m;
    uint64_t muls = 7u * child_muls;
    uint64_t adds = 7u * child_adds + 18u * mm;
    if ((n & 1u) != 0u) {
        muls += 12u * mm + 6u * (uint64_t)m + 1u;
        adds += 12u * mm + 2u * (uint64_t)m;
    }
    *out_muls = muls;
    *out_adds = adds;
}

MM_API int strassen1969_count_ops_c11(
    uint32_t n_order,
    uint32_t leaf_size,
    mm_int_counters *counters
) {
    if (n_order == 0u || !counters) return MM_BAD_ARGUMENT;
    uint32_t eff_leaf = (leaf_size < 1u) ? 1u : leaf_size;
    uint64_t muls = 0u, adds = 0u;
    strassen_count_rec(n_order, eff_leaf, &muls, &adds);
    counters->multiplications = muls;
    counters->additions = adds;
    counters->divisions = 0u;
    counters->total_scalar_ops = muls + adds;
    return MM_OK;
}

MM_API int matmul_strassen1969_c11(
    uint32_t n_order,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t leaf_size,
    mm_int_counters *counters
) {
    if (!a_mat || !b_mat || !out_mat || n_order == 0u) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t eff_leaf = (leaf_size < 1u) ? 1u : leaf_size;
    if (counters) {
        strassen1969_count_ops_c11(n_order, eff_leaf, counters);
    }

    size_t nn = (size_t)n_order * (size_t)n_order;
    uint64_t max_a = mm_max_abs_i64(a_mat, nn);
    uint64_t max_b = mm_max_abs_i64(b_mat, nn);
    if (max_a == 0ULL || max_b == 0ULL) {
        memset(out_mat, 0, nn * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = mm_bitlen64(max_a) + mm_bitlen64(max_b) + 3u * mm_ceil_log2_u32(n_order + 1u);
    size_t sw = strassen_scratch_words(n_order, eff_leaf);

    if (req_bits <= 62u) {
        int64_t *scratch = (int64_t *)malloc(sw * sizeof(int64_t));
        if (!scratch) return MM_ALLOCATION_FAILED;
        strassen_rec_i64(n_order, a_mat, n_order, b_mat, n_order, out_mat, n_order, eff_leaf, scratch);
        free(scratch);
        return MM_OK;
    }

    if (req_bits <= 126u) {
        mm_i128 *a128 = (mm_i128 *)malloc(nn * sizeof(mm_i128));
        mm_i128 *b128 = (mm_i128 *)malloc(nn * sizeof(mm_i128));
        mm_i128 *c128 = (mm_i128 *)malloc(nn * sizeof(mm_i128));
        mm_i128 *scratch = (mm_i128 *)malloc(sw * sizeof(mm_i128));
        if (!a128 || !b128 || !c128 || !scratch) {
            free(a128); free(b128); free(c128); free(scratch);
            return MM_ALLOCATION_FAILED;
        }
        for (size_t i = 0u; i < nn; i++) {
            a128[i] = mm_i128_from_i64(a_mat[i]);
            b128[i] = mm_i128_from_i64(b_mat[i]);
        }
        strassen_rec_i128(n_order, a128, n_order, b128, n_order, c128, n_order, eff_leaf, scratch);
        int st = MM_OK;
        for (size_t i = 0u; i < nn; i++) {
            if (mm_i128_to_i64_checked(c128[i], &out_mat[i]) != MM_OK) {
                st = MM_ERR_OVERFLOW;
                break;
            }
        }
        free(a128); free(b128); free(c128); free(scratch);
        return st;
    }

    {
        mm_i256 *a256 = (mm_i256 *)malloc(nn * sizeof(mm_i256));
        mm_i256 *b256 = (mm_i256 *)malloc(nn * sizeof(mm_i256));
        mm_i256 *c256 = (mm_i256 *)malloc(nn * sizeof(mm_i256));
        mm_i256 *scratch = (mm_i256 *)malloc(sw * sizeof(mm_i256));
        if (!a256 || !b256 || !c256 || !scratch) {
            free(a256); free(b256); free(c256); free(scratch);
            return MM_ALLOCATION_FAILED;
        }
        for (size_t i = 0u; i < nn; i++) {
            a256[i] = mm_i256_from_i64(a_mat[i]);
            b256[i] = mm_i256_from_i64(b_mat[i]);
        }
        strassen_rec_i256(n_order, a256, n_order, b256, n_order, c256, n_order, eff_leaf, scratch);
        int st = MM_OK;
        for (size_t i = 0u; i < nn; i++) {
            if (mm_i256_to_i64_checked(c256[i], &out_mat[i]) != MM_OK) {
                st = MM_ERR_OVERFLOW;
                break;
            }
        }
        free(a256); free(b256); free(c256); free(scratch);
        return st;
    }
}

/* =========================================================================
 * Track 1.4 & 1.5: Projective-Pruned F_5^d Affine-Hyperplane Incidence
 *                  & Blind 4-Term Hybrid Incidence-Additive Decomposition
 * ========================================================================= */

static const uint32_t MM_INV_MOD5[5] = {0u, 1u, 3u, 2u, 4u};

struct HyperplaneIncidenceSource {
    uint32_t dimension;
    uint32_t n;
    uint32_t q;
    uint32_t mu;
    uint32_t num_reps;
    uint32_t *reps;          /* [num_reps] canonical projective representatives */
    uint8_t  *is_prev_rep;   /* [q] 1 if offset is projective rep in dimension d-1 */
    uint32_t *coord_p;       /* [n] representative index p in {0} U reps */
    uint8_t  *coord_t;       /* [n] hyperplane slice t in {0..4} */
    uint8_t  *pair_table;    /* [num_reps * n] <reps[r], j> mod 5 */
    uint32_t *line_cycles;   /* [num_reps * n] disjoint 5-point affine lines (n <= 3125) */
    uint64_t  response_adds_per_vec;
};

static void decode_base5_u32(uint32_t index, uint32_t dim, uint8_t *digits) {
    for (uint32_t s = 0u; s < dim; s++) {
        digits[s] = (uint8_t)(index % 5u);
        index /= 5u;
    }
}

static uint32_t encode_base5_u32(const uint8_t *digits, uint32_t dim) {
    uint32_t acc = 0u;
    uint32_t p5 = 1u;
    for (uint32_t s = 0u; s < dim; s++) {
        acc += (uint32_t)digits[s] * p5;
        p5 *= 5u;
    }
    return acc;
}

static int build_projective_reps_u32(uint32_t dim, uint32_t n_pow5, uint32_t *out_reps, uint8_t *out_flag) {
    uint8_t *seen = (uint8_t *)calloc(n_pow5, sizeof(uint8_t));
    uint8_t digits[16];
    uint8_t scaled[16];
    if (!seen || dim > 15u) {
        free(seen);
        return MM_ALLOCATION_FAILED;
    }
    if (out_flag) {
        memset(out_flag, 0, n_pow5 * sizeof(uint8_t));
    }
    uint32_t count = 0u;
    for (uint32_t p = 1u; p < n_pow5; p++) {
        if (!seen[p]) {
            decode_base5_u32(p, dim, digits);
            for (uint32_t k = 1u; k <= 4u; k++) {
                for (uint32_t s = 0u; s < dim; s++) {
                    scaled[s] = (uint8_t)(((uint32_t)digits[s] * k) % 5u);
                }
                seen[encode_base5_u32(scaled, dim)] = 1u;
            }
            if (out_reps) out_reps[count] = p;
            if (out_flag) out_flag[p] = 1u;
            count++;
        }
    }
    free(seen);
    return MM_OK;
}

/* Fast int64_t pruned forward radix-5 transform (certified when max |x| <= INT64_MAX / (2*N)) */
static uint64_t forward_pruned_chunk_i64(
    const HyperplaneIncidenceSource *src,
    uint32_t wp,
    const int64_t *x_panel,
    uint32_t ld_x,
    int need_slice_zero_on_reps,
    int64_t *cur_slots,
    int64_t *nxt_slots,
    uint8_t *cur_sparse,
    uint8_t *nxt_sparse,
    int64_t *out_buckets
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t adds_per_col = 0u;

    if (d == 1u) {
        const int64_t *v0 = x_panel + 0u * (size_t)ld_x;
        const int64_t *v1 = x_panel + 1u * (size_t)ld_x;
        const int64_t *v2 = x_panel + 2u * (size_t)ld_x;
        const int64_t *v3 = x_panel + 3u * (size_t)ld_x;
        const int64_t *v4 = x_panel + 4u * (size_t)ld_x;
        int64_t *b0_t0 = out_buckets;
        for (uint32_t j = 0u; j < wp; j++) {
            b0_t0[j] = v0[j] + v1[j] + v2[j] + v3[j] + v4[j];
        }
        adds_per_col += 4u;
        memcpy(out_buckets + (size_t)(1u * 5u + 0u) * wp, v0, (size_t)wp * sizeof(int64_t));
        memcpy(out_buckets + (size_t)(1u * 5u + 1u) * wp, v1, (size_t)wp * sizeof(int64_t));
        memcpy(out_buckets + (size_t)(1u * 5u + 2u) * wp, v2, (size_t)wp * sizeof(int64_t));
        memcpy(out_buckets + (size_t)(1u * 5u + 3u) * wp, v3, (size_t)wp * sizeof(int64_t));
        memcpy(out_buckets + (size_t)(1u * 5u + 4u) * wp, v4, (size_t)wp * sizeof(int64_t));
        return adds_per_col;
    }

    for (uint32_t i = 0u; i < n; i++) {
        int64_t *dst = cur_slots + (size_t)(i * 5u) * wp;
        memcpy(dst, x_panel + (size_t)i * ld_x, (size_t)wp * sizeof(int64_t));
        memset(dst + wp, 0, 4u * (size_t)wp * sizeof(int64_t));
        cur_sparse[i] = 1u;
    }

    uint32_t stride = 1u;
    for (uint32_t stage = 0u; stage < d - 1u; stage++) {
        memset(nxt_sparse, 0, (size_t)n * sizeof(uint8_t));
        for (uint32_t start = 0u; start < n; start += 5u * stride) {
            for (uint32_t offset = 0u; offset < stride; offset++) {
                uint32_t base = start + offset;
                uint32_t i0 = base;
                uint32_t i1 = base + stride;
                uint32_t i2 = base + 2u * stride;
                uint32_t i3 = base + 3u * stride;
                uint32_t i4 = base + 4u * stride;

                if (cur_sparse[i0] && cur_sparse[i1] && cur_sparse[i2] && cur_sparse[i3] && cur_sparse[i4]) {
                    const int64_t *v[5] = {
                        cur_slots + (size_t)(i0 * 5u) * wp,
                        cur_slots + (size_t)(i1 * 5u) * wp,
                        cur_slots + (size_t)(i2 * 5u) * wp,
                        cur_slots + (size_t)(i3 * 5u) * wp,
                        cur_slots + (size_t)(i4 * 5u) * wp
                    };
                    int64_t *d0 = nxt_slots + (size_t)((base + 0u) * 5u) * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        d0[j] = v[0][j] + v[1][j] + v[2][j] + v[3][j] + v[4][j];
                    }
                    memset(d0 + wp, 0, 4u * (size_t)wp * sizeof(int64_t));
                    nxt_sparse[base] = 1u;
                    adds_per_col += 4u;

                    for (uint32_t a = 1u; a < 5u; a++) {
                        uint32_t inv = MM_INV_MOD5[a];
                        int64_t *da = nxt_slots + (size_t)((base + a * stride) * 5u) * wp;
                        for (uint32_t t = 0u; t < 5u; t++) {
                            uint32_t k_src = (t * inv) % 5u;
                            memcpy(da + (size_t)t * wp, v[k_src], (size_t)wp * sizeof(int64_t));
                        }
                        nxt_sparse[base + a * stride] = 0u;
                    }
                } else {
                    const int64_t *blk[5] = {
                        cur_slots + (size_t)(i0 * 5u) * wp,
                        cur_slots + (size_t)(i1 * 5u) * wp,
                        cur_slots + (size_t)(i2 * 5u) * wp,
                        cur_slots + (size_t)(i3 * 5u) * wp,
                        cur_slots + (size_t)(i4 * 5u) * wp
                    };
                    for (uint32_t a = 0u; a < 5u; a++) {
                        int64_t *da = nxt_slots + (size_t)((base + a * stride) * 5u) * wp;
                        for (uint32_t t = 0u; t < 5u; t++) {
                            const int64_t *p0 = blk[0] + (size_t)t * wp;
                            const int64_t *p1 = blk[1] + (size_t)((t + 5u - a) % 5u) * wp;
                            const int64_t *p2 = blk[2] + (size_t)((t + 10u - 2u * a) % 5u) * wp;
                            const int64_t *p3 = blk[3] + (size_t)((t + 15u - 3u * a) % 5u) * wp;
                            const int64_t *p4 = blk[4] + (size_t)((t + 20u - 4u * a) % 5u) * wp;
                            int64_t *dt = da + (size_t)t * wp;
                            for (uint32_t j = 0u; j < wp; j++) {
                                dt[j] = p0[j] + p1[j] + p2[j] + p3[j] + p4[j];
                            }
                        }
                        adds_per_col += 20u;
                    }
                }
            }
        }
        int64_t *tmp_s = cur_slots; cur_slots = nxt_slots; nxt_slots = tmp_s;
        uint8_t *tmp_f = cur_sparse; cur_sparse = nxt_sparse; nxt_sparse = tmp_f;
        stride *= 5u;
    }

    uint32_t t_begin = need_slice_zero_on_reps ? 0u : 1u;
    uint32_t adds_branch = need_slice_zero_on_reps ? 20u : 16u;

    for (uint32_t offset = 0u; offset < q; offset++) {
        uint32_t i0 = offset;
        uint32_t i1 = offset + q;
        uint32_t i2 = offset + 2u * q;
        uint32_t i3 = offset + 3u * q;
        uint32_t i4 = offset + 4u * q;

        if (cur_sparse[i0] && cur_sparse[i1] && cur_sparse[i2] && cur_sparse[i3] && cur_sparse[i4]) {
            const int64_t *v0 = cur_slots + (size_t)(i0 * 5u) * wp;
            const int64_t *v1 = cur_slots + (size_t)(i1 * 5u) * wp;
            const int64_t *v2 = cur_slots + (size_t)(i2 * 5u) * wp;
            const int64_t *v3 = cur_slots + (size_t)(i3 * 5u) * wp;
            const int64_t *v4 = cur_slots + (size_t)(i4 * 5u) * wp;
            int64_t *d0 = out_buckets;
            for (uint32_t j = 0u; j < wp; j++) {
                d0[j] = v0[j] + v1[j] + v2[j] + v3[j] + v4[j];
            }
            adds_per_col += 4u;

            int64_t *dq = out_buckets + (size_t)(q * 5u) * wp;
            memcpy(dq + 0u * (size_t)wp, v0, (size_t)wp * sizeof(int64_t));
            memcpy(dq + 1u * (size_t)wp, v1, (size_t)wp * sizeof(int64_t));
            memcpy(dq + 2u * (size_t)wp, v2, (size_t)wp * sizeof(int64_t));
            memcpy(dq + 3u * (size_t)wp, v3, (size_t)wp * sizeof(int64_t));
            memcpy(dq + 4u * (size_t)wp, v4, (size_t)wp * sizeof(int64_t));
        } else {
            const int64_t *blk[5] = {
                cur_slots + (size_t)(i0 * 5u) * wp,
                cur_slots + (size_t)(i1 * 5u) * wp,
                cur_slots + (size_t)(i2 * 5u) * wp,
                cur_slots + (size_t)(i3 * 5u) * wp,
                cur_slots + (size_t)(i4 * 5u) * wp
            };
            if (src->is_prev_rep[offset]) {
                int64_t *d0 = out_buckets + (size_t)(offset * 5u) * wp;
                for (uint32_t t = t_begin; t < 5u; t++) {
                    const int64_t *p0 = blk[0] + (size_t)t * wp;
                    const int64_t *p1 = blk[1] + (size_t)t * wp;
                    const int64_t *p2 = blk[2] + (size_t)t * wp;
                    const int64_t *p3 = blk[3] + (size_t)t * wp;
                    const int64_t *p4 = blk[4] + (size_t)t * wp;
                    int64_t *dt = d0 + (size_t)t * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        dt[j] = p0[j] + p1[j] + p2[j] + p3[j] + p4[j];
                    }
                }
                adds_per_col += adds_branch;
            }
            {
                int64_t *d1 = out_buckets + (size_t)((offset + q) * 5u) * wp;
                for (uint32_t t = t_begin; t < 5u; t++) {
                    const int64_t *p0 = blk[0] + (size_t)t * wp;
                    const int64_t *p1 = blk[1] + (size_t)((t + 4u) % 5u) * wp;
                    const int64_t *p2 = blk[2] + (size_t)((t + 3u) % 5u) * wp;
                    const int64_t *p3 = blk[3] + (size_t)((t + 2u) % 5u) * wp;
                    const int64_t *p4 = blk[4] + (size_t)((t + 1u) % 5u) * wp;
                    int64_t *dt = d1 + (size_t)t * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        dt[j] = p0[j] + p1[j] + p2[j] + p3[j] + p4[j];
                    }
                }
                adds_per_col += adds_branch;
            }
        }
    }
    return adds_per_col;
}

/* Exact 128-bit pruned forward radix-5 transform (handles arbitrary full-range 64-bit inputs) */
static uint64_t forward_pruned_chunk_i128(
    const HyperplaneIncidenceSource *src,
    uint32_t wp,
    const int64_t *x_panel,
    uint32_t ld_x,
    int need_slice_zero_on_reps,
    mm_i128 *cur_slots,
    mm_i128 *nxt_slots,
    uint8_t *cur_sparse,
    uint8_t *nxt_sparse,
    mm_i128 *out_buckets
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t adds_per_col = 0u;
    mm_i128 z128 = mm_i128_zero();

    if (d == 1u) {
        const int64_t *v[5] = {
            x_panel + 0u * (size_t)ld_x,
            x_panel + 1u * (size_t)ld_x,
            x_panel + 2u * (size_t)ld_x,
            x_panel + 3u * (size_t)ld_x,
            x_panel + 4u * (size_t)ld_x
        };
        mm_i128 *b0_t0 = out_buckets;
        for (uint32_t j = 0u; j < wp; j++) {
            mm_i128 s = mm_i128_from_i64(v[0][j]);
            s = mm_i128_add(s, mm_i128_from_i64(v[1][j]));
            s = mm_i128_add(s, mm_i128_from_i64(v[2][j]));
            s = mm_i128_add(s, mm_i128_from_i64(v[3][j]));
            s = mm_i128_add(s, mm_i128_from_i64(v[4][j]));
            b0_t0[j] = s;
        }
        adds_per_col += 4u;
        for (uint32_t t = 0u; t < 5u; t++) {
            mm_i128 *dst = out_buckets + (size_t)(5u + t) * wp;
            for (uint32_t j = 0u; j < wp; j++) dst[j] = mm_i128_from_i64(v[t][j]);
        }
        return adds_per_col;
    }

    for (uint32_t i = 0u; i < n; i++) {
        mm_i128 *dst = cur_slots + (size_t)(i * 5u) * wp;
        const int64_t *xr = x_panel + (size_t)i * ld_x;
        for (uint32_t j = 0u; j < wp; j++) dst[j] = mm_i128_from_i64(xr[j]);
        for (uint32_t j = wp; j < 5u * wp; j++) dst[j] = z128;
        cur_sparse[i] = 1u;
    }

    uint32_t stride = 1u;
    for (uint32_t stage = 0u; stage < d - 1u; stage++) {
        memset(nxt_sparse, 0, (size_t)n * sizeof(uint8_t));
        for (uint32_t start = 0u; start < n; start += 5u * stride) {
            for (uint32_t offset = 0u; offset < stride; offset++) {
                uint32_t base = start + offset;
                uint32_t i0 = base;
                uint32_t i1 = base + stride;
                uint32_t i2 = base + 2u * stride;
                uint32_t i3 = base + 3u * stride;
                uint32_t i4 = base + 4u * stride;

                if (cur_sparse[i0] && cur_sparse[i1] && cur_sparse[i2] && cur_sparse[i3] && cur_sparse[i4]) {
                    const mm_i128 *v[5] = {
                        cur_slots + (size_t)(i0 * 5u) * wp,
                        cur_slots + (size_t)(i1 * 5u) * wp,
                        cur_slots + (size_t)(i2 * 5u) * wp,
                        cur_slots + (size_t)(i3 * 5u) * wp,
                        cur_slots + (size_t)(i4 * 5u) * wp
                    };
                    mm_i128 *d0 = nxt_slots + (size_t)((base + 0u) * 5u) * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        mm_i128 s = mm_i128_add(v[0][j], v[1][j]);
                        s = mm_i128_add(s, v[2][j]);
                        s = mm_i128_add(s, v[3][j]);
                        s = mm_i128_add(s, v[4][j]);
                        d0[j] = s;
                    }
                    for (uint32_t j = wp; j < 5u * wp; j++) d0[j] = z128;
                    nxt_sparse[base] = 1u;
                    adds_per_col += 4u;

                    for (uint32_t a = 1u; a < 5u; a++) {
                        uint32_t inv = MM_INV_MOD5[a];
                        mm_i128 *da = nxt_slots + (size_t)((base + a * stride) * 5u) * wp;
                        for (uint32_t t = 0u; t < 5u; t++) {
                            uint32_t k_src = (t * inv) % 5u;
                            memcpy(da + (size_t)t * wp, v[k_src], (size_t)wp * sizeof(mm_i128));
                        }
                        nxt_sparse[base + a * stride] = 0u;
                    }
                } else {
                    const mm_i128 *blk[5] = {
                        cur_slots + (size_t)(i0 * 5u) * wp,
                        cur_slots + (size_t)(i1 * 5u) * wp,
                        cur_slots + (size_t)(i2 * 5u) * wp,
                        cur_slots + (size_t)(i3 * 5u) * wp,
                        cur_slots + (size_t)(i4 * 5u) * wp
                    };
                    for (uint32_t a = 0u; a < 5u; a++) {
                        mm_i128 *da = nxt_slots + (size_t)((base + a * stride) * 5u) * wp;
                        for (uint32_t t = 0u; t < 5u; t++) {
                            const mm_i128 *p0 = blk[0] + (size_t)t * wp;
                            const mm_i128 *p1 = blk[1] + (size_t)((t + 5u - a) % 5u) * wp;
                            const mm_i128 *p2 = blk[2] + (size_t)((t + 10u - 2u * a) % 5u) * wp;
                            const mm_i128 *p3 = blk[3] + (size_t)((t + 15u - 3u * a) % 5u) * wp;
                            const mm_i128 *p4 = blk[4] + (size_t)((t + 20u - 4u * a) % 5u) * wp;
                            mm_i128 *dt = da + (size_t)t * wp;
                            for (uint32_t j = 0u; j < wp; j++) {
                                mm_i128 s = mm_i128_add(p0[j], p1[j]);
                                s = mm_i128_add(s, p2[j]);
                                s = mm_i128_add(s, p3[j]);
                                s = mm_i128_add(s, p4[j]);
                                dt[j] = s;
                            }
                        }
                        adds_per_col += 20u;
                    }
                }
            }
        }
        mm_i128 *tmp_s = cur_slots; cur_slots = nxt_slots; nxt_slots = tmp_s;
        uint8_t *tmp_f = cur_sparse; cur_sparse = nxt_sparse; nxt_sparse = tmp_f;
        stride *= 5u;
    }

    uint32_t t_begin = need_slice_zero_on_reps ? 0u : 1u;
    uint32_t adds_branch = need_slice_zero_on_reps ? 20u : 16u;

    for (uint32_t offset = 0u; offset < q; offset++) {
        uint32_t i0 = offset;
        uint32_t i1 = offset + q;
        uint32_t i2 = offset + 2u * q;
        uint32_t i3 = offset + 3u * q;
        uint32_t i4 = offset + 4u * q;

        if (cur_sparse[i0] && cur_sparse[i1] && cur_sparse[i2] && cur_sparse[i3] && cur_sparse[i4]) {
            const mm_i128 *v0 = cur_slots + (size_t)(i0 * 5u) * wp;
            const mm_i128 *v1 = cur_slots + (size_t)(i1 * 5u) * wp;
            const mm_i128 *v2 = cur_slots + (size_t)(i2 * 5u) * wp;
            const mm_i128 *v3 = cur_slots + (size_t)(i3 * 5u) * wp;
            const mm_i128 *v4 = cur_slots + (size_t)(i4 * 5u) * wp;
            mm_i128 *d0 = out_buckets;
            for (uint32_t j = 0u; j < wp; j++) {
                mm_i128 s = mm_i128_add(v0[j], v1[j]);
                s = mm_i128_add(s, v2[j]);
                s = mm_i128_add(s, v3[j]);
                s = mm_i128_add(s, v4[j]);
                d0[j] = s;
            }
            adds_per_col += 4u;

            mm_i128 *dq = out_buckets + (size_t)(q * 5u) * wp;
            memcpy(dq + 0u * (size_t)wp, v0, (size_t)wp * sizeof(mm_i128));
            memcpy(dq + 1u * (size_t)wp, v1, (size_t)wp * sizeof(mm_i128));
            memcpy(dq + 2u * (size_t)wp, v2, (size_t)wp * sizeof(mm_i128));
            memcpy(dq + 3u * (size_t)wp, v3, (size_t)wp * sizeof(mm_i128));
            memcpy(dq + 4u * (size_t)wp, v4, (size_t)wp * sizeof(mm_i128));
        } else {
            const mm_i128 *blk[5] = {
                cur_slots + (size_t)(i0 * 5u) * wp,
                cur_slots + (size_t)(i1 * 5u) * wp,
                cur_slots + (size_t)(i2 * 5u) * wp,
                cur_slots + (size_t)(i3 * 5u) * wp,
                cur_slots + (size_t)(i4 * 5u) * wp
            };
            if (src->is_prev_rep[offset]) {
                mm_i128 *d0 = out_buckets + (size_t)(offset * 5u) * wp;
                for (uint32_t t = t_begin; t < 5u; t++) {
                    const mm_i128 *p0 = blk[0] + (size_t)t * wp;
                    const mm_i128 *p1 = blk[1] + (size_t)t * wp;
                    const mm_i128 *p2 = blk[2] + (size_t)t * wp;
                    const mm_i128 *p3 = blk[3] + (size_t)t * wp;
                    const mm_i128 *p4 = blk[4] + (size_t)t * wp;
                    mm_i128 *dt = d0 + (size_t)t * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        mm_i128 s = mm_i128_add(p0[j], p1[j]);
                        s = mm_i128_add(s, p2[j]);
                        s = mm_i128_add(s, p3[j]);
                        s = mm_i128_add(s, p4[j]);
                        dt[j] = s;
                    }
                }
                adds_per_col += adds_branch;
            }
            {
                mm_i128 *d1 = out_buckets + (size_t)((offset + q) * 5u) * wp;
                for (uint32_t t = t_begin; t < 5u; t++) {
                    const mm_i128 *p0 = blk[0] + (size_t)t * wp;
                    const mm_i128 *p1 = blk[1] + (size_t)((t + 4u) % 5u) * wp;
                    const mm_i128 *p2 = blk[2] + (size_t)((t + 3u) % 5u) * wp;
                    const mm_i128 *p3 = blk[3] + (size_t)((t + 2u) % 5u) * wp;
                    const mm_i128 *p4 = blk[4] + (size_t)((t + 1u) % 5u) * wp;
                    mm_i128 *dt = d1 + (size_t)t * wp;
                    for (uint32_t j = 0u; j < wp; j++) {
                        mm_i128 s = mm_i128_add(p0[j], p1[j]);
                        s = mm_i128_add(s, p2[j]);
                        s = mm_i128_add(s, p3[j]);
                        s = mm_i128_add(s, p4[j]);
                        dt[j] = s;
                    }
                }
                adds_per_col += adds_branch;
            }
        }
    }
    return adds_per_col;
}

MM_API int hyperplane_incidence_create_c11(
    uint32_t dimension,
    HyperplaneIncidenceSource **out_src
) {
    if (!out_src || dimension < 1u || dimension > 7u) return MM_BAD_ARGUMENT;
    *out_src = NULL;

    uint32_t n = 1u;
    for (uint32_t s = 0u; s < dimension; s++) n *= 5u;
    uint32_t q = n / 5u;
    uint32_t mu = (q - 1u) / 4u;
    uint32_t num_reps = (n - 1u) / 4u;

    HyperplaneIncidenceSource *src = (HyperplaneIncidenceSource *)calloc(1, sizeof(HyperplaneIncidenceSource));
    if (!src) return MM_ALLOCATION_FAILED;
    src->dimension = dimension;
    src->n = n;
    src->q = q;
    src->mu = mu;
    src->num_reps = num_reps;

    src->reps        = (uint32_t *)malloc((size_t)num_reps * sizeof(uint32_t));
    src->is_prev_rep = (uint8_t *)calloc(q, sizeof(uint8_t));
    src->coord_p     = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    src->coord_t     = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
    src->pair_table  = (uint8_t *)malloc((size_t)num_reps * (size_t)n * sizeof(uint8_t));

    if (!src->reps || !src->is_prev_rep || !src->coord_p || !src->coord_t || !src->pair_table) {
        hyperplane_incidence_destroy_c11(src);
        return MM_ALLOCATION_FAILED;
    }

    if (build_projective_reps_u32(dimension, n, src->reps, NULL) != MM_OK) {
        hyperplane_incidence_destroy_c11(src);
        return MM_ALLOCATION_FAILED;
    }
    if (dimension >= 2u) {
        if (build_projective_reps_u32(dimension - 1u, q, NULL, src->is_prev_rep) != MM_OK) {
            hyperplane_incidence_destroy_c11(src);
            return MM_ALLOCATION_FAILED;
        }
    }

    src->coord_p[0] = 0u;
    src->coord_t[0] = 0u;
    for (uint32_t r = 0u; r < num_reps; r++) {
        for (uint32_t t = 1u; t <= 4u; t++) {
            uint32_t k = 1u + 4u * r + (t - 1u);
            src->coord_p[k] = src->reps[r];
            src->coord_t[k] = (uint8_t)t;
        }
    }

    uint8_t p_dig[16], j_dig[16], s_dig[16];
    for (uint32_t r = 0u; r < num_reps; r++) {
        decode_base5_u32(src->reps[r], dimension, p_dig);
        uint8_t *prow = src->pair_table + (size_t)r * n;
        for (uint32_t j = 0u; j < n; j++) {
            decode_base5_u32(j, dimension, j_dig);
            uint32_t dot = 0u;
            for (uint32_t s = 0u; s < dimension; s++) {
                dot += (uint32_t)p_dig[s] * (uint32_t)j_dig[s];
            }
            prow[j] = (uint8_t)(dot % 5u);
        }
    }

    if (dimension >= 2u && n <= 3125u) {
        src->line_cycles = (uint32_t *)malloc((size_t)num_reps * (size_t)n * sizeof(uint32_t));
        if (!src->line_cycles) {
            hyperplane_incidence_destroy_c11(src);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t r = 0u; r < num_reps; r++) {
            decode_base5_u32(src->reps[r], dimension, p_dig);
            uint32_t top_m = 0u;
            for (uint32_t s = 0u; s < dimension; s++) {
                if (p_dig[s] != 0u) top_m = s;
            }
            uint32_t *lrow = src->line_cycles + (size_t)r * n;
            uint32_t pos = 0u;
            for (uint32_t j = 0u; j < n; j++) {
                decode_base5_u32(j, dimension, j_dig);
                if (j_dig[top_m] != 0u) continue;
                for (uint32_t t = 0u; t < 5u; t++) {
                    for (uint32_t s = 0u; s < dimension; s++) {
                        s_dig[s] = (uint8_t)(((uint32_t)j_dig[s] + t * (uint32_t)p_dig[s]) % 5u);
                    }
                    lrow[pos++] = encode_base5_u32(s_dig, dimension);
                }
            }
        }
    }

    int64_t *dummy_x = (int64_t *)calloc(n, sizeof(int64_t));
    int64_t *dummy_z = (int64_t *)calloc(n, sizeof(int64_t));
    if (!dummy_x || !dummy_z) {
        free(dummy_x);
        free(dummy_z);
        hyperplane_incidence_destroy_c11(src);
        return MM_ALLOCATION_FAILED;
    }
    mm_int_counters cnt = {0u, 0u, 0u, 0u};
    radix5_pruned_incidence_c11(src, dummy_x, dummy_z, &cnt);
    src->response_adds_per_vec = cnt.additions;
    free(dummy_x);
    free(dummy_z);

    *out_src = src;
    return MM_OK;
}

MM_API void hyperplane_incidence_destroy_c11(HyperplaneIncidenceSource *src) {
    if (!src) return;
    free(src->reps);
    free(src->is_prev_rep);
    free(src->coord_p);
    free(src->coord_t);
    free(src->pair_table);
    free(src->line_cycles);
    free(src);
}

/* Internal 128-bit panel transform Z_128[N x P] = R * B[N x P] (never overflows on any int64_t B) */
static int radix5_pruned_incidence_panel_i128(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    mm_i128 *z_mat_128,
    mm_int_counters *counters
) {
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint32_t tile = (p_cols < 64u) ? p_cols : 64u;

    mm_i128 *cur_slots  = (mm_i128 *)malloc((size_t)n * 5u * tile * sizeof(mm_i128));
    mm_i128 *nxt_slots  = (mm_i128 *)malloc((size_t)n * 5u * tile * sizeof(mm_i128));
    mm_i128 *buckets    = (mm_i128 *)calloc((size_t)(2u * q) * 5u * tile, sizeof(mm_i128));
    uint8_t *cur_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
    uint8_t *nxt_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));

    if (!cur_slots || !nxt_slots || !buckets || !cur_sparse || !nxt_sparse) {
        free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t adds_one_col = 0u;
    for (uint32_t col0 = 0u; col0 < p_cols; col0 += tile) {
        uint32_t wp = ((p_cols - col0) < tile) ? (p_cols - col0) : tile;
        adds_one_col = forward_pruned_chunk_i128(
            src, wp, b_mat + col0, p_cols, 0,
            cur_slots, nxt_slots, cur_sparse, nxt_sparse, buckets
        );
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t a = src->coord_p[k];
            uint32_t t = src->coord_t[k];
            const mm_i128 *src_row = buckets + (size_t)(a * 5u + t) * wp;
            memcpy(z_mat_128 + (size_t)k * p_cols + col0, src_row, (size_t)wp * sizeof(mm_i128));
        }
    }

    free(cur_slots);
    free(nxt_slots);
    free(buckets);
    free(cur_sparse);
    free(nxt_sparse);

    if (counters) {
        uint64_t total_adds = adds_one_col * (uint64_t)p_cols;
        counters->multiplications = 0u;
        counters->additions = total_adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = total_adds;
    }
    return MM_OK;
}

MM_API int radix5_pruned_incidence_panel_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *z_mat,
    mm_int_counters *counters
) {
    if (!src || !b_mat || !z_mat || p_cols == 0u) return MM_BAD_ARGUMENT;

    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n * (size_t)p_cols);
    uint64_t fast_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)n));

    if (max_b <= fast_bound) {
        uint32_t tile = (p_cols < 64u) ? p_cols : 64u;
        int64_t *cur_slots  = (int64_t *)malloc((size_t)n * 5u * tile * sizeof(int64_t));
        int64_t *nxt_slots  = (int64_t *)malloc((size_t)n * 5u * tile * sizeof(int64_t));
        int64_t *buckets    = (int64_t *)calloc((size_t)(2u * q) * 5u * tile, sizeof(int64_t));
        uint8_t *cur_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
        uint8_t *nxt_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));

        if (!cur_slots || !nxt_slots || !buckets || !cur_sparse || !nxt_sparse) {
            free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
            return MM_ALLOCATION_FAILED;
        }

        uint64_t adds_one_col = 0u;
        for (uint32_t col0 = 0u; col0 < p_cols; col0 += tile) {
            uint32_t wp = ((p_cols - col0) < tile) ? (p_cols - col0) : tile;
            adds_one_col = forward_pruned_chunk_i64(
                src, wp, b_mat + col0, p_cols, 0,
                cur_slots, nxt_slots, cur_sparse, nxt_sparse, buckets
            );
            for (uint32_t k = 0u; k < n; k++) {
                uint32_t a = src->coord_p[k];
                uint32_t t = src->coord_t[k];
                const int64_t *src_row = buckets + (size_t)(a * 5u + t) * wp;
                memcpy(z_mat + (size_t)k * p_cols + col0, src_row, (size_t)wp * sizeof(int64_t));
            }
        }

        free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);

        if (counters) {
            uint64_t total_adds = adds_one_col * (uint64_t)p_cols;
            counters->multiplications = 0u;
            counters->additions = total_adds;
            counters->divisions = 0u;
            counters->total_scalar_ops = total_adds;
        }
        return MM_OK;
    }

    {
        size_t total = (size_t)n * (size_t)p_cols;
        mm_i128 *z128 = (mm_i128 *)malloc(total * sizeof(mm_i128));
        if (!z128) return MM_ALLOCATION_FAILED;
        int st = radix5_pruned_incidence_panel_i128(src, p_cols, b_mat, z128, counters);
        if (st == MM_OK) {
            for (size_t idx = 0u; idx < total; idx++) {
                if (mm_i128_to_i64_checked(z128[idx], &z_mat[idx]) != MM_OK) {
                    st = MM_ERR_OVERFLOW;
                    break;
                }
            }
        }
        free(z128);
        return st;
    }
}

MM_API int radix5_pruned_incidence_c11(
    const HyperplaneIncidenceSource *src,
    const int64_t *x_vec,
    int64_t *z_out,
    mm_int_counters *counters
) {
    return radix5_pruned_incidence_panel_c11(src, 1u, x_vec, z_out, counters);
}

/* Precomputed residue slot table (inverse[c] * (t + 5 - r)) % 5 for c in 1..4 (indexed by c - 1) */
static const uint8_t MM_PREFIX_SLOT[4][5][5] = {
    /* c = 1, inv = 1 */
    {
        {0u, 4u, 3u, 2u, 1u},
        {1u, 0u, 4u, 3u, 2u},
        {2u, 1u, 0u, 4u, 3u},
        {3u, 2u, 1u, 0u, 4u},
        {4u, 3u, 2u, 1u, 0u}
    },
    /* c = 2, inv = 3 */
    {
        {0u, 2u, 4u, 1u, 3u},
        {3u, 0u, 2u, 4u, 1u},
        {1u, 3u, 0u, 2u, 4u},
        {4u, 1u, 3u, 0u, 2u},
        {2u, 4u, 1u, 3u, 0u}
    },
    /* c = 3, inv = 2 */
    {
        {0u, 3u, 1u, 4u, 2u},
        {2u, 0u, 3u, 1u, 4u},
        {4u, 2u, 0u, 3u, 1u},
        {1u, 4u, 2u, 0u, 3u},
        {3u, 1u, 4u, 2u, 0u}
    },
    /* c = 4, inv = 4 */
    {
        {0u, 1u, 2u, 3u, 4u},
        {4u, 0u, 1u, 2u, 3u},
        {3u, 4u, 0u, 1u, 2u},
        {2u, 3u, 4u, 0u, 1u},
        {1u, 2u, 3u, 4u, 0u}
    }
};

static uint32_t mm_radix5_scale_u32(uint32_t p, uint32_t c) {
    uint32_t out = 0u;
    for (uint32_t radix = 1u; p != 0u; p /= 5u, radix *= 5u) {
        out += radix * (((p % 5u) * c) % 5u);
    }
    return out;
}

static uint64_t mm_projective_prefix_adds_per_vec(uint32_t d) {
    if (d <= 1u) return 4ULL;
    uint64_t n = 1ULL;
    for (uint32_t s = 0u; s < d; s++) n *= 5ULL;
    return ((20ULL * (uint64_t)d - 25ULL) * n + 41ULL) / 4ULL;
}

static void mm_prefix_sum5_i64(
    int64_t * __restrict z,
    const int64_t * __restrict a,
    const int64_t * __restrict b,
    const int64_t * __restrict c,
    const int64_t * __restrict d_in,
    const int64_t * __restrict e,
    uint32_t cols
) {
    for (uint32_t j = 0u; j < cols; j++) {
        z[j] = a[j] + b[j] + c[j] + d_in[j] + e[j];
    }
}

static void mm_prefix_sum5_i32(
    int32_t * __restrict z,
    const int32_t * __restrict a,
    const int32_t * __restrict b,
    const int32_t * __restrict c,
    const int32_t * __restrict d_in,
    const int32_t * __restrict e,
    uint32_t cols
) {
    for (uint32_t j = 0u; j < cols; j++) {
        z[j] = a[j] + b[j] + c[j] + d_in[j] + e[j];
    }
}

static void mm_prefix_sum5_i32_to_i64(
    int64_t * __restrict z,
    const int32_t * __restrict a,
    const int32_t * __restrict b,
    const int32_t * __restrict c,
    const int32_t * __restrict d_in,
    const int32_t * __restrict e,
    uint32_t cols
) {
    for (uint32_t j = 0u; j < cols; j++) {
        int32_t s = a[j] + b[j] + c[j] + d_in[j] + e[j];
        z[j] = (int64_t)s;
    }
}

MM_API int radix5_projective_prefix_panel_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_z_mat,
    mm_int_counters *counters
) {
    if (!src || !b_mat || !out_z_mat || p_cols == 0u || b_mat == out_z_mat) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t d = src->dimension;
    if (d < 1u || d > 7u) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t n = 1u;
    for (uint32_t i = 0u; i < d; i++) n *= 5u;
    if (src->n != n) {
        return MM_BAD_ARGUMENT;
    }

    size_t total_elems = (size_t)n * (size_t)p_cols;
    uint64_t max_b = mm_max_abs_i64(b_mat, total_elems);
    uint64_t limit64 = (uint64_t)(INT64_MAX / (int64_t)n);
    if (max_b > limit64) {
        return -2;
    }

    /* Direct d = 1 base case (N = 5, 4 additions per column, 0 scratch buffers) */
    if (d == 1u) {
        const size_t pitch = (size_t)p_cols;
        const int64_t * __restrict r0 = b_mat;
        const int64_t * __restrict r1 = b_mat + pitch;
        const int64_t * __restrict r2 = b_mat + 2u * pitch;
        const int64_t * __restrict r3 = b_mat + 3u * pitch;
        const int64_t * __restrict r4 = b_mat + 4u * pitch;
        mm_prefix_sum5_i64(out_z_mat, r0, r1, r2, r3, r4, p_cols);
        memcpy(out_z_mat + pitch, r1, 4u * pitch * sizeof(int64_t));
        if (counters) {
            uint64_t total_adds = 4ULL * (uint64_t)p_cols;
            counters->multiplications = 0u;
            counters->additions = total_adds;
            counters->divisions = 0u;
            counters->total_scalar_ops = total_adds;
        }
        return MM_OK;
    }

    /* Optimization A: Precompute stage-independent scaled projective output IDs once per call.
     * For d <= 6, max_groups <= 781 (781 * 4 = 3,124 uint32_ts = 12.2 KB on stack). */
    const uint32_t max_groups = ((n / 5u) - 1u) / 4u;
    uint32_t scaled_stack[781u * 4u];
    uint32_t *scaled_heap = NULL;
    uint32_t *scaled_tbl = scaled_stack;
    if (max_groups > 781u) {
        scaled_heap = (uint32_t *)malloc((size_t)max_groups * 4u * sizeof(uint32_t));
        if (!scaled_heap) return MM_ALLOCATION_FAILED;
        scaled_tbl = scaled_heap;
    }
    {
        uint32_t pivot = 1u;
        for (uint32_t j = 0u; j < max_groups; j++) {
            if (j >= (5u * pivot - 1u) / 4u) pivot *= 5u;
            const uint32_t p = pivot + j - (pivot - 1u) / 4u;
            scaled_tbl[4u * j + 0u] = p;
            scaled_tbl[4u * j + 1u] = mm_radix5_scale_u32(p, 2u);
            scaled_tbl[4u * j + 2u] = mm_radix5_scale_u32(p, 3u);
            scaled_tbl[4u * j + 3u] = mm_radix5_scale_u32(p, 4u);
        }
    }

    const uint32_t tile = (p_cols < 64u) ? p_cols : 64u;
    const size_t scratch_elems = (size_t)(n + n / 4u) * (size_t)tile;
    const uint64_t limit32 = (uint64_t)(INT32_MAX / (int32_t)n);
    uint64_t total_adds = 0ULL;

    /* Optimization B: Certified int32_t SIMD fast lane when max_abs_b <= INT32_MAX / N */
    if (max_b <= limit32) {
        int32_t *a32 = (int32_t *)malloc(scratch_elems * sizeof(int32_t));
        int32_t *b32 = (d >= 3u) ? (int32_t *)malloc(scratch_elems * sizeof(int32_t)) : NULL;
        if (!a32 || (d >= 3u && !b32)) {
            free(a32);
            free(b32);
            free(scaled_heap);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t col0 = 0u; col0 < p_cols; col0 += tile) {
            const uint32_t cols = ((p_cols - col0) < tile) ? (p_cols - col0) : tile;
            uint64_t ops = 0ULL;

            /* Stage 0 (span = 1, groups = 0, last = 0 since d >= 2): narrow int64_t -> int32_t */
            {
                const size_t prev0 = (size_t)p_cols;
                const size_t pitch0 = (size_t)cols;
                const size_t next0 = 6u * pitch0;
                const int64_t * __restrict x_col = b_mat + col0;
                const uint32_t tails0 = n / 5u;
                for (uint32_t tail = 0u; tail < tails0; tail++) {
                    const int64_t * __restrict f0 = x_col + (size_t)tail * 5u * prev0;
                    const int64_t * __restrict f1 = f0 + prev0;
                    const int64_t * __restrict f2 = f0 + 2u * prev0;
                    const int64_t * __restrict f3 = f0 + 3u * prev0;
                    const int64_t * __restrict f4 = f0 + 4u * prev0;
                    int32_t * __restrict out0 = a32 + (size_t)tail * next0;
                    int32_t * __restrict c0 = out0 + 1u * pitch0;
                    int32_t * __restrict c1 = out0 + 2u * pitch0;
                    int32_t * __restrict c2 = out0 + 3u * pitch0;
                    int32_t * __restrict c3 = out0 + 4u * pitch0;
                    int32_t * __restrict c4 = out0 + 5u * pitch0;
                    for (uint32_t k = 0u; k < cols; k++) {
                        int32_t v0 = (int32_t)f0[k];
                        int32_t v1 = (int32_t)f1[k];
                        int32_t v2 = (int32_t)f2[k];
                        int32_t v3 = (int32_t)f3[k];
                        int32_t v4 = (int32_t)f4[k];
                        out0[k] = v0 + v1 + v2 + v3 + v4;
                        c0[k] = v0;
                        c1[k] = v1;
                        c2[k] = v2;
                        c3[k] = v3;
                        c4[k] = v4;
                    }
                    ops += 4ULL;
                }
            }

            /* Intermediate stages 1 .. d - 2 (pure int32_t SIMD scratch ping-pong) */
            const int32_t *cur32 = a32;
            uint32_t span = 5u;
            for (uint32_t stage = 1u; stage + 1u < d; stage++, span *= 5u) {
                const uint32_t groups = (span - 1u) / 4u;
                const size_t prev = (size_t)(1u + 5u * groups) * (size_t)cols;
                const size_t pitch = (size_t)cols;
                const size_t next = (size_t)(1u + 5u * (groups + span)) * pitch;
                int32_t *dest32 = (stage & 1u) ? b32 : a32;
                const uint32_t tails = n / (5u * span);

                for (uint32_t tail = 0u; tail < tails; tail++) {
                    const int32_t *f = cur32 + (size_t)tail * 5u * prev;
                    int32_t *out = dest32 + (size_t)tail * next;
                    mm_prefix_sum5_i32(out, f, f + prev, f + 2u * prev, f + 3u * prev, f + 4u * prev, cols);
                    ops += 4ULL;

                    for (uint32_t t = 0u; t < 5u; t++) {
                        memcpy(
                            out + (size_t)(1u + groups * 5u + t) * pitch,
                            f + (size_t)t * prev,
                            (size_t)cols * sizeof(int32_t)
                        );
                    }

                    for (uint32_t j = 0u; j < groups; j++) {
                        const int32_t *base = f + (size_t)(1u + 5u * j) * pitch;
                        const uint32_t * __restrict sc_j = scaled_tbl + 4u * j;

                        /* c = 0 emits (p, 0) */
                        {
                            int32_t *y0 = out + (size_t)(1u + j * 5u) * pitch;
                            for (uint32_t t = 0u; t < 5u; t++) {
                                const int32_t *bt = base + (size_t)t * pitch;
                                mm_prefix_sum5_i32(
                                    y0 + (size_t)t * pitch,
                                    bt, bt + prev, bt + 2u * prev, bt + 3u * prev, bt + 4u * prev,
                                    cols
                                );
                                ops += 4ULL;
                            }
                        }

                        /* c = 1..4 emits (c*p, 1) from precomputed scaled IDs and residue slots */
                        for (uint32_t c = 1u; c < 5u; c++) {
                            const uint32_t id = groups + sc_j[c - 1u];
                            int32_t *yc = out + (size_t)(1u + id * 5u) * pitch;
                            const uint8_t (*slot_c)[5] = MM_PREFIX_SLOT[c - 1u];
                            for (uint32_t t = 0u; t < 5u; t++) {
                                const uint8_t *sl = slot_c[t];
                                mm_prefix_sum5_i32(
                                    yc + (size_t)t * pitch,
                                    base + (size_t)sl[0] * pitch,
                                    base + prev + (size_t)sl[1] * pitch,
                                    base + 2u * prev + (size_t)sl[2] * pitch,
                                    base + 3u * prev + (size_t)sl[3] * pitch,
                                    base + 4u * prev + (size_t)sl[4] * pitch,
                                    cols
                                );
                                ops += 4ULL;
                            }
                        }
                    }
                }
                cur32 = dest32;
            }

            /* Final stage d - 1 (last = 1, lanes = 4, tail = 0): int32_t SIMD sum + widen to int64_t */
            {
                const uint32_t groups = (span - 1u) / 4u;
                const size_t prev = (size_t)(1u + 5u * groups) * (size_t)cols;
                const size_t pitch_in = (size_t)cols;
                const size_t pitch_out = (size_t)p_cols;
                const int32_t *f = cur32;
                int64_t *out = out_z_mat + col0;

                mm_prefix_sum5_i32_to_i64(out, f, f + prev, f + 2u * prev, f + 3u * prev, f + 4u * prev, cols);
                ops += 4ULL;

                for (uint32_t t = 1u; t < 5u; t++) {
                    const int32_t * __restrict src_t = f + (size_t)t * prev;
                    int64_t * __restrict dst_t = out + (size_t)(1u + groups * 4u + t - 1u) * pitch_out;
                    for (uint32_t k = 0u; k < cols; k++) {
                        dst_t[k] = (int64_t)src_t[k];
                    }
                }

                for (uint32_t j = 0u; j < groups; j++) {
                    const int32_t *base = f + (size_t)(1u + 5u * j) * pitch_in;
                    const uint32_t * __restrict sc_j = scaled_tbl + 4u * j;

                    {
                        int64_t *y0 = out + (size_t)(1u + j * 4u) * pitch_out;
                        for (uint32_t t = 1u; t < 5u; t++) {
                            const int32_t *bt = base + (size_t)t * pitch_in;
                            mm_prefix_sum5_i32_to_i64(
                                y0 + (size_t)(t - 1u) * pitch_out,
                                bt, bt + prev, bt + 2u * prev, bt + 3u * prev, bt + 4u * prev,
                                cols
                            );
                            ops += 4ULL;
                        }
                    }

                    for (uint32_t c = 1u; c < 5u; c++) {
                        const uint32_t id = groups + sc_j[c - 1u];
                        int64_t *yc = out + (size_t)(1u + id * 4u) * pitch_out;
                        const uint8_t (*slot_c)[5] = MM_PREFIX_SLOT[c - 1u];
                        for (uint32_t t = 1u; t < 5u; t++) {
                            const uint8_t *sl = slot_c[t];
                            mm_prefix_sum5_i32_to_i64(
                                yc + (size_t)(t - 1u) * pitch_out,
                                base + (size_t)sl[0] * pitch_in,
                                base + prev + (size_t)sl[1] * pitch_in,
                                base + 2u * prev + (size_t)sl[2] * pitch_in,
                                base + 3u * prev + (size_t)sl[3] * pitch_in,
                                base + 4u * prev + (size_t)sl[4] * pitch_in,
                                cols
                            );
                            ops += 4ULL;
                        }
                    }
                }
            }

            total_adds += ops * (uint64_t)cols;
        }

        free(a32);
        free(b32);
        free(scaled_heap);
    } else {
        /* Certified int64_t fallback lane when INT32_MAX / N < max_abs_b <= INT64_MAX / N */
        int64_t *a64 = (int64_t *)malloc(scratch_elems * sizeof(int64_t));
        int64_t *b64 = (d >= 3u) ? (int64_t *)malloc(scratch_elems * sizeof(int64_t)) : NULL;
        if (!a64 || (d >= 3u && !b64)) {
            free(a64);
            free(b64);
            free(scaled_heap);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t col0 = 0u; col0 < p_cols; col0 += tile) {
            const uint32_t cols = ((p_cols - col0) < tile) ? (p_cols - col0) : tile;
            const int64_t *cur64 = b_mat + col0;
            uint64_t ops = 0ULL;
            uint32_t span = 1u;

            for (uint32_t stage = 0u; stage < d; stage++, span *= 5u) {
                const uint32_t last = (stage + 1u == d) ? 1u : 0u;
                const uint32_t lanes = 5u - last;
                const uint32_t groups = (span - 1u) / 4u;
                const size_t prev = (size_t)(1u + 5u * groups) * (size_t)((stage == 0u) ? p_cols : cols);
                const size_t pitch = (size_t)(last ? p_cols : cols);
                const size_t next = (size_t)(1u + lanes * (groups + span)) * pitch;
                int64_t *dest64 = last ? (out_z_mat + col0) : ((stage & 1u) ? b64 : a64);
                const uint32_t tails = n / (5u * span);

                for (uint32_t tail = 0u; tail < tails; tail++) {
                    const int64_t *f = cur64 + (size_t)tail * 5u * prev;
                    int64_t *out = dest64 + (size_t)tail * next;
                    mm_prefix_sum5_i64(out, f, f + prev, f + 2u * prev, f + 3u * prev, f + 4u * prev, cols);
                    ops += 4ULL;

                    for (uint32_t t = last; t < 5u; t++) {
                        memcpy(
                            out + (size_t)(1u + groups * lanes + t - last) * pitch,
                            f + (size_t)t * prev,
                            (size_t)cols * sizeof(int64_t)
                        );
                    }

                    for (uint32_t j = 0u; j < groups; j++) {
                        const int64_t *base = f + (size_t)(1u + 5u * j) * (size_t)cols;
                        const uint32_t * __restrict sc_j = scaled_tbl + 4u * j;

                        {
                            int64_t *y0 = out + (size_t)(1u + j * lanes) * pitch;
                            for (uint32_t t = last; t < 5u; t++) {
                                const int64_t *bt = base + (size_t)t * (size_t)cols;
                                mm_prefix_sum5_i64(
                                    y0 + (size_t)(t - last) * pitch,
                                    bt, bt + prev, bt + 2u * prev, bt + 3u * prev, bt + 4u * prev,
                                    cols
                                );
                                ops += 4ULL;
                            }
                        }

                        for (uint32_t c = 1u; c < 5u; c++) {
                            const uint32_t id = groups + sc_j[c - 1u];
                            int64_t *yc = out + (size_t)(1u + id * lanes) * pitch;
                            const uint8_t (*slot_c)[5] = MM_PREFIX_SLOT[c - 1u];
                            for (uint32_t t = last; t < 5u; t++) {
                                const uint8_t *sl = slot_c[t];
                                mm_prefix_sum5_i64(
                                    yc + (size_t)(t - last) * pitch,
                                    base + (size_t)sl[0] * (size_t)cols,
                                    base + prev + (size_t)sl[1] * (size_t)cols,
                                    base + 2u * prev + (size_t)sl[2] * (size_t)cols,
                                    base + 3u * prev + (size_t)sl[3] * (size_t)cols,
                                    base + 4u * prev + (size_t)sl[4] * (size_t)cols,
                                    cols
                                );
                                ops += 4ULL;
                            }
                        }
                    }
                }
                cur64 = dest64;
            }
            total_adds += ops * (uint64_t)cols;
        }

        free(a64);
        free(b64);
        free(scaled_heap);
    }

    if (counters) {
        counters->multiplications = 0u;
        counters->additions = total_adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = total_adds;
    }
    return MM_OK;
}

/* Pruned 128-bit transpose response R^T * z_vec (exact O(N log N) reverse slot-0 transform) */
static int transpose_incidence_response_i128(
    const HyperplaneIncidenceSource *src,
    const mm_i128 *z_vec,
    mm_i128 *out_vec,
    uint64_t *io_ops
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t ops = 0u;

    mm_i128 *active = (mm_i128 *)calloc((size_t)(2u * q) * 5u, sizeof(mm_i128));
    uint8_t *present = (uint8_t *)calloc(2u * q, sizeof(uint8_t));
    if (!active || !present) {
        free(active); free(present);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t k = 0u; k < n; k++) {
        mm_i128 coeff = z_vec[k];
        if (!mm_i128_is_zero(coeff)) {
            uint32_t a = src->coord_p[k];
            uint32_t t = src->coord_t[k];
            uint32_t slot = (5u - t) % 5u;
            active[a * 5u + slot] = mm_i128_add(active[a * 5u + slot], coeff);
            present[a] = 1u;
            ops++;
        }
    }

    if (d == 1u) {
        mm_i128 b0 = active[0];
        if (!present[1]) {
            for (uint32_t a = 0u; a < 5u; a++) out_vec[a] = b0;
        } else {
            for (uint32_t a = 0u; a < 5u; a++) {
                out_vec[a] = mm_i128_add(b0, active[5u + ((5u - a) % 5u)]);
                ops++;
            }
        }
        free(active); free(present);
        if (io_ops) *io_ops += ops;
        return MM_OK;
    }

    mm_i128 *sub_cur = (mm_i128 *)calloc((size_t)q * 5u, sizeof(mm_i128));
    mm_i128 *sub_nxt = (mm_i128 *)calloc((size_t)q * 5u, sizeof(mm_i128));
    mm_i128 *res0    = (mm_i128 *)calloc((size_t)q * 5u, sizeof(mm_i128));
    mm_i128 *res1    = (mm_i128 *)calloc((size_t)q * 5u, sizeof(mm_i128));
    uint8_t *p_cur   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_nxt   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res0  = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res1  = (uint8_t *)calloc(q, sizeof(uint8_t));

    if (!sub_cur || !sub_nxt || !res0 || !res1 || !p_cur || !p_nxt || !p_res0 || !p_res1) {
        free(active); free(present);
        free(sub_cur); free(sub_nxt); free(res0); free(res1);
        free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t half = 0u; half < 2u; half++) {
        uint32_t base_off = half * q;
        int only_slot0 = (half == 0u) ? 1 : 0;
        memcpy(sub_cur, active + (size_t)base_off * 5u, (size_t)q * 5u * sizeof(mm_i128));
        memcpy(p_cur, present + base_off, (size_t)q * sizeof(uint8_t));

        uint32_t stride = 1u;
        for (uint32_t stg = 0u; stg < d - 1u; stg++) {
            int is_last = only_slot0 && (stg == d - 2u);
            memset(sub_nxt, 0, (size_t)q * 5u * sizeof(mm_i128));
            memset(p_nxt, 0, (size_t)q * sizeof(uint8_t));

            for (uint32_t start = 0u; start < q; start += 5u * stride) {
                for (uint32_t off = 0u; off < stride; off++) {
                    uint32_t b = start + off;
                    uint8_t any_p = 0u;
                    for (uint32_t k = 0u; k < 5u; k++) {
                        if (p_cur[b + k * stride]) { any_p = 1u; break; }
                    }
                    if (!any_p) continue;

                    for (uint32_t a = 0u; a < 5u; a++) {
                        uint32_t dst_idx = b + a * stride;
                        p_nxt[dst_idx] = 1u;
                        if (is_last) {
                            mm_i128 acc = mm_i128_zero();
                            for (uint32_t k = 0u; k < 5u; k++) {
                                uint32_t bi = b + k * stride;
                                if (p_cur[bi]) {
                                    uint32_t sl = (25u - (k * a) % 5u) % 5u;
                                    acc = mm_i128_add(acc, sub_cur[bi * 5u + sl]);
                                    ops++;
                                }
                            }
                            sub_nxt[dst_idx * 5u] = acc;
                        } else {
                            for (uint32_t t = 0u; t < 5u; t++) {
                                mm_i128 acc = mm_i128_zero();
                                for (uint32_t k = 0u; k < 5u; k++) {
                                    uint32_t bi = b + k * stride;
                                    if (p_cur[bi]) {
                                        uint32_t sl = (t + 25u - (k * a) % 5u) % 5u;
                                        acc = mm_i128_add(acc, sub_cur[bi * 5u + sl]);
                                        ops++;
                                    }
                                }
                                sub_nxt[dst_idx * 5u + t] = acc;
                            }
                        }
                    }
                }
            }
            memcpy(sub_cur, sub_nxt, (size_t)q * 5u * sizeof(mm_i128));
            memcpy(p_cur, p_nxt, (size_t)q * sizeof(uint8_t));
            stride *= 5u;
        }

        if (half == 0u) {
            memcpy(res0, sub_cur, (size_t)q * 5u * sizeof(mm_i128));
            memcpy(p_res0, p_cur, (size_t)q * sizeof(uint8_t));
        } else {
            memcpy(res1, sub_cur, (size_t)q * 5u * sizeof(mm_i128));
            memcpy(p_res1, p_cur, (size_t)q * sizeof(uint8_t));
        }
    }

    for (uint32_t off = 0u; off < q; off++) {
        for (uint32_t a = 0u; a < 5u; a++) {
            uint32_t idx = off + a * q;
            mm_i128 v0 = p_res0[off] ? res0[off * 5u] : mm_i128_zero();
            mm_i128 v1 = p_res1[off] ? res1[off * 5u + ((5u - a) % 5u)] : mm_i128_zero();
            out_vec[idx] = mm_i128_add(v0, v1);
            ops++;
        }
    }

    free(active); free(present);
    free(sub_cur); free(sub_nxt); free(res0); free(res1);
    free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
    if (io_ops) *io_ops += ops;
    return MM_OK;
}

/* Exact 128-bit safe numerator compilation D = q * A * R^{-1} for M x N matrix A */
static int compile_incidence_numerators_i128(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_mat,
    mm_i128 *d_out,
    mm_int_counters *counters
) {
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint32_t num_reps = src->num_reps;
    uint64_t max_a = mm_max_abs_i64(a_mat, (size_t)m_rows * (size_t)n);
    uint64_t safe_i64_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)n * (uint64_t)(q > 0u ? q : 1u)));

    uint64_t total_adds = 0u;
    uint64_t total_muls = 0u;

    if (max_a <= safe_i64_bound) {
        int64_t *cur_slots  = (int64_t *)malloc((size_t)n * 5u * sizeof(int64_t));
        int64_t *nxt_slots  = (int64_t *)malloc((size_t)n * 5u * sizeof(int64_t));
        int64_t *buckets    = (int64_t *)calloc((size_t)(2u * q) * 5u, sizeof(int64_t));
        uint8_t *cur_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
        uint8_t *nxt_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
        if (!cur_slots || !nxt_slots || !buckets || !cur_sparse || !nxt_sparse) {
            free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t i = 0u; i < m_rows; i++) {
            uint64_t c_adds = forward_pruned_chunk_i64(
                src, 1u, a_mat + (size_t)i * n, 1u, 1,
                cur_slots, nxt_slots, cur_sparse, nxt_sparse, buckets
            );
            total_adds += c_adds;
            int64_t row_total = buckets[0];
            int64_t sum_s0 = 0;
            for (uint32_t r = 0u; r < num_reps; r++) {
                uint32_t p = src->reps[r];
                sum_s0 += buckets[p * 5u];
            }
            if (num_reps > 1u) total_adds += (uint64_t)(num_reps - 1u);

            mm_i128 *d_row = d_out + (size_t)i * n;
            if (src->mu == 0u) {
                d_row[0] = mm_i128_from_i64((num_reps > 0u) ? sum_s0 : 0);
            } else {
                d_row[0] = mm_i128_from_i64(sum_s0 - (int64_t)src->mu * row_total);
                total_adds += 1u;
                if (src->mu > 1u) total_muls += 1u;
            }
            for (uint32_t r = 0u; r < num_reps; r++) {
                uint32_t p = src->reps[r];
                int64_t sp0 = buckets[p * 5u];
                for (uint32_t t = 1u; t <= 4u; t++) {
                    d_row[1u + 4u * r + (t - 1u)] = mm_i128_from_i64(buckets[p * 5u + t] - sp0);
                }
                total_adds += 4u;
            }
        }
        free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
    } else {
        mm_i128 *cur_slots  = (mm_i128 *)malloc((size_t)n * 5u * sizeof(mm_i128));
        mm_i128 *nxt_slots  = (mm_i128 *)malloc((size_t)n * 5u * sizeof(mm_i128));
        mm_i128 *buckets    = (mm_i128 *)calloc((size_t)(2u * q) * 5u, sizeof(mm_i128));
        uint8_t *cur_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
        uint8_t *nxt_sparse = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
        if (!cur_slots || !nxt_slots || !buckets || !cur_sparse || !nxt_sparse) {
            free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t i = 0u; i < m_rows; i++) {
            uint64_t c_adds = forward_pruned_chunk_i128(
                src, 1u, a_mat + (size_t)i * n, 1u, 1,
                cur_slots, nxt_slots, cur_sparse, nxt_sparse, buckets
            );
            total_adds += c_adds;
            mm_i128 row_total = buckets[0];
            mm_i128 sum_s0 = mm_i128_zero();
            for (uint32_t r = 0u; r < num_reps; r++) {
                uint32_t p = src->reps[r];
                sum_s0 = mm_i128_add(sum_s0, buckets[p * 5u]);
            }
            if (num_reps > 1u) total_adds += (uint64_t)(num_reps - 1u);

            mm_i128 *d_row = d_out + (size_t)i * n;
            if (src->mu == 0u) {
                d_row[0] = (num_reps > 0u) ? sum_s0 : mm_i128_zero();
            } else {
                mm_i128 mu_tot = mm_i128_mul(mm_i128_from_i64((int64_t)src->mu), row_total);
                d_row[0] = mm_i128_sub(sum_s0, mu_tot);
                total_adds += 1u;
                if (src->mu > 1u) total_muls += 1u;
            }
            for (uint32_t r = 0u; r < num_reps; r++) {
                uint32_t p = src->reps[r];
                mm_i128 sp0 = buckets[p * 5u];
                for (uint32_t t = 1u; t <= 4u; t++) {
                    d_row[1u + 4u * r + (t - 1u)] = mm_i128_sub(buckets[p * 5u + t], sp0);
                }
                total_adds += 4u;
            }
        }
        free(cur_slots); free(nxt_slots); free(buckets); free(cur_sparse); free(nxt_sparse);
    }

    if (counters) {
        counters->multiplications = total_muls;
        counters->additions = total_adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = total_muls + total_adds;
    }
    return MM_OK;
}

/* Sparse k-Tap Incidence Plan: Out = C * (R * B) / denominator */
struct IncidenceKtapPlan {
    const HyperplaneIncidenceSource *src;
    uint32_t  m_rows;
    uint32_t  nnz;
    int64_t   denominator;
    int       all_values_fit_i64;
    uint32_t  max_row_l1_bits;
    uint32_t *row_ptr;     /* [m_rows + 1] */
    uint32_t *col_idx;     /* [nnz] */
    int64_t  *values;      /* [nnz] fast lane copy when all_values_fit_i64 == 1 */
    mm_i128  *values_128;  /* [nnz] full-precision tap numerators */
};

static int incidence_ktap_plan_from_csr_i128(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const mm_i128 *values_128,
    int64_t denominator,
    IncidenceKtapPlan **out_plan
) {
    if (!src || !row_ptr || !out_plan || m_rows == 0u || denominator <= 0) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;
    uint32_t nnz = row_ptr[m_rows];
    if (nnz > 0u && (!col_idx || !values_128)) return MM_BAD_ARGUMENT;

    IncidenceKtapPlan *plan = (IncidenceKtapPlan *)calloc(1, sizeof(IncidenceKtapPlan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->src = src;
    plan->m_rows = m_rows;
    plan->nnz = nnz;
    plan->denominator = denominator;
    plan->row_ptr    = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    plan->col_idx    = (uint32_t *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(uint32_t));
    plan->values     = (int64_t *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(int64_t));
    plan->values_128 = (mm_i128 *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(mm_i128));
    if (!plan->row_ptr || !plan->col_idx || !plan->values || !plan->values_128) {
        incidence_ktap_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    memcpy(plan->row_ptr, row_ptr, (size_t)(m_rows + 1u) * sizeof(uint32_t));
    if (nnz > 0u) {
        memcpy(plan->col_idx, col_idx, (size_t)nnz * sizeof(uint32_t));
        memcpy(plan->values_128, values_128, (size_t)nnz * sizeof(mm_i128));
    }

    int64_t g = denominator;
    for (uint32_t k = 0u; k < nnz && g > 1; k++) {
        g = gcd_pos_i64_i128(g, plan->values_128[k]);
    }
    if (g > 1) {
        plan->denominator /= g;
        for (uint32_t k = 0u; k < nnz; k++) {
            mm_i128 qv = mm_i128_zero();
            mm_i128_divmod_pos_i64(plan->values_128[k], g, &qv, NULL);
            plan->values_128[k] = qv;
        }
    }

    int fits64 = 1;
    for (uint32_t k = 0u; k < nnz; k++) {
        int64_t v64 = 0;
        if (mm_i128_to_i64_checked(plan->values_128[k], &v64) == MM_OK) {
            plan->values[k] = v64;
        } else {
            plan->values[k] = 0;
            fits64 = 0;
        }
    }
    plan->all_values_fit_i64 = fits64;

    uint32_t max_l1_bits = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        uint32_t beg = plan->row_ptr[i];
        uint32_t end = plan->row_ptr[i + 1u];
        if (beg == end) continue;
        uint32_t max_tap_bits = 0u;
        for (uint32_t idx = beg; idx < end; idx++) {
            uint32_t tb = mm_i128_mag_bitlen(plan->values_128[idx]);
            if (tb > max_tap_bits) max_tap_bits = tb;
        }
        uint32_t row_bits = max_tap_bits + mm_ceil_log2_u32((end - beg) + 1u);
        if (row_bits > max_l1_bits) max_l1_bits = row_bits;
    }
    plan->max_row_l1_bits = max_l1_bits;

    *out_plan = plan;
    return MM_OK;
}

MM_API int incidence_ktap_plan_from_csr_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const int64_t *values,
    int64_t denominator,
    IncidenceKtapPlan **out_plan
) {
    if (!src || !row_ptr || !out_plan || m_rows == 0u || denominator <= 0) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t nnz = row_ptr[m_rows];
    if (nnz > 0u && (!col_idx || !values)) return MM_BAD_ARGUMENT;
    mm_i128 *v128 = (mm_i128 *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(mm_i128));
    if (!v128) return MM_ALLOCATION_FAILED;
    for (uint32_t k = 0u; k < nnz; k++) v128[k] = mm_i128_from_i64(values[k]);
    int st = incidence_ktap_plan_from_csr_i128(src, m_rows, row_ptr, col_idx, v128, denominator, out_plan);
    free(v128);
    return st;
}

MM_API int incidence_ktap_plan_compile_blind_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    IncidenceKtapPlan **out_plan,
    uint64_t *out_nnz,
    mm_int_counters *compile_counters
) {
    if (!src || !a_raw || !out_plan || m_rows == 0u) return MM_BAD_ARGUMENT;
    uint32_t n = src->n;
    mm_i128 *d_mat = (mm_i128 *)malloc((size_t)m_rows * (size_t)n * sizeof(mm_i128));
    if (!d_mat) return MM_ALLOCATION_FAILED;

    int st = compile_incidence_numerators_i128(src, m_rows, a_raw, d_mat, compile_counters);
    if (st != MM_OK) {
        free(d_mat);
        return st;
    }

    uint32_t nnz = 0u;
    for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)n; idx++) {
        if (!mm_i128_is_zero(d_mat[idx])) nnz++;
    }

    uint32_t *rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *cidx = (uint32_t *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(uint32_t));
    mm_i128  *vals = (mm_i128 *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(mm_i128));
    if (!rptr || !cidx || !vals) {
        free(d_mat); free(rptr); free(cidx); free(vals);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        rptr[i] = pos;
        const mm_i128 *d_row = d_mat + (size_t)i * n;
        for (uint32_t k = 0u; k < n; k++) {
            if (!mm_i128_is_zero(d_row[k])) {
                cidx[pos] = k;
                vals[pos] = d_row[k];
                pos++;
            }
        }
    }
    rptr[m_rows] = pos;
    free(d_mat);

    if (out_nnz) *out_nnz = nnz;
    st = incidence_ktap_plan_from_csr_i128(src, m_rows, rptr, cidx, vals, (int64_t)src->q, out_plan);
    free(rptr); free(cidx); free(vals);
    return st;
}

MM_API void incidence_ktap_plan_destroy_c11(IncidenceKtapPlan *plan) {
    if (!plan) return;
    free(plan->row_ptr);
    free(plan->col_idx);
    free(plan->values);
    free(plan->values_128);
    free(plan);
}

MM_API int matmul_incidence_ktap_c11(
    const IncidenceKtapPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    /* [DEPRECATED STATELESS Z RECOMPUTATION NOTE]: Calling matmul_incidence_ktap_c11 independently
     * across M left operator banks recomputes Z = R * B and reallocates the N x P panel M times.
     * Multi-bank callers should prepare Z once via incidence_panel_prepare_c11 and share it across
     * all banks via matmul_incidence_ktap_with_z_c11. */
    if (!plan || !b_mat || !out_mat || p_cols == 0u) return MM_BAD_ARGUMENT;
    const HyperplaneIncidenceSource *src = plan->src;
    uint32_t n = src->n;
    uint32_t m = plan->m_rows;
    int64_t denom = plan->denominator;

    uint64_t non_empty_rows = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        if (plan->row_ptr[i + 1u] > plan->row_ptr[i]) non_empty_rows++;
    }

    if (counters) {
        uint64_t P = p_cols;
        uint64_t z_adds = src->response_adds_per_vec * P;
        uint64_t muls = (uint64_t)plan->nnz * P;
        uint64_t cz_adds = ((uint64_t)plan->nnz - non_empty_rows) * P;
        uint64_t divs = (denom != 1) ? (non_empty_rows * P) : 0u;
        counters->multiplications = muls;
        counters->additions = z_adds + cz_adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + z_adds + cz_adds + divs;
    }

    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n * (size_t)p_cols);
    if (max_b == 0ULL || plan->nnz == 0u) {
        if (counters && max_b == 0ULL && plan->nnz > 0u &&
            plan->all_values_fit_i64 && src->dimension >= 3u && src->dimension <= 7u &&
            (plan->max_row_l1_bits + mm_ceil_log2_u32(n + 1u)) <= 62u) {
            uint64_t old_z_adds = src->response_adds_per_vec * (uint64_t)p_cols;
            uint64_t pfx_z_adds = mm_projective_prefix_adds_per_vec(src->dimension) * (uint64_t)p_cols;
            uint64_t saved = old_z_adds - pfx_z_adds;
            counters->additions -= saved;
            counters->total_scalar_ops -= saved;
        }
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = plan->max_row_l1_bits + mm_bitlen64(max_b) + mm_ceil_log2_u32(n + 1u);
    uint64_t fast_b_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)n));

    if (plan->all_values_fit_i64 && max_b <= fast_b_bound && req_bits <= 62u) {
        int64_t *z_mat = (int64_t *)malloc((size_t)n * (size_t)p_cols * sizeof(int64_t));
        if (!z_mat) return MM_ALLOCATION_FAILED;
        int st = MM_OK;
        if (src->dimension >= 3u && src->dimension <= 7u) {
            mm_int_counters pfx_cnt = {0u, 0u, 0u, 0u};
            int rc = radix5_projective_prefix_panel_c11(
                src, p_cols, b_mat, z_mat, counters ? &pfx_cnt : NULL
            );
            if (rc == MM_OK) {
                if (counters) {
                    uint64_t old_z_adds = src->response_adds_per_vec * (uint64_t)p_cols;
                    uint64_t saved = old_z_adds - pfx_cnt.additions;
                    counters->additions -= saved;
                    counters->total_scalar_ops -= saved;
                }
            } else {
                st = radix5_pruned_incidence_panel_c11(src, p_cols, b_mat, z_mat, NULL);
            }
        } else {
            st = radix5_pruned_incidence_panel_c11(src, p_cols, b_mat, z_mat, NULL);
        }
        if (st != MM_OK) {
            free(z_mat);
            return st;
        }
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            int64_t c0 = plan->values[beg];
            const int64_t * __restrict z0 = z_mat + (size_t)plan->col_idx[beg] * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                out_row[j] = c0 * z0[j];
            }
            for (uint32_t idx = beg + 1u; idx < end; idx++) {
                int64_t ck = plan->values[idx];
                const int64_t * __restrict zk = z_mat + (size_t)plan->col_idx[idx] * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] += ck * zk[j];
                }
            }
            if (denom != 1) {
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] /= denom;
                }
            }
        }
        free(z_mat);
        return MM_OK;
    }

    mm_i128 *z_mat_128 = (mm_i128 *)malloc((size_t)n * (size_t)p_cols * sizeof(mm_i128));
    if (!z_mat_128) return MM_ALLOCATION_FAILED;
    int st = radix5_pruned_incidence_panel_i128(src, p_cols, b_mat, z_mat_128, NULL);
    if (st != MM_OK) {
        free(z_mat_128);
        return st;
    }

    if (req_bits <= 125u) {
        mm_i128 *row_acc = (mm_i128 *)malloc((size_t)p_cols * sizeof(mm_i128));
        if (!row_acc) {
            free(z_mat_128);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            mm_i128 c0 = plan->values_128[beg];
            const mm_i128 *z0 = z_mat_128 + (size_t)plan->col_idx[beg] * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                row_acc[j] = mm_i128_mul(c0, z0[j]);
            }
            for (uint32_t idx = beg + 1u; idx < end; idx++) {
                mm_i128 ck = plan->values_128[idx];
                const mm_i128 *zk = z_mat_128 + (size_t)plan->col_idx[idx] * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_acc[j] = mm_i128_add(row_acc[j], mm_i128_mul(ck, zk[j]));
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i128 qv = row_acc[j];
                if (denom != 1) {
                    mm_i128_divmod_pos_i64(qv, denom, &qv, NULL);
                }
                if (mm_i128_to_i64_checked(qv, &out_row[j]) != MM_OK) {
                    free(row_acc);
                    free(z_mat_128);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        free(z_mat_128);
        return MM_OK;
    }

    {
        mm_i256 *row_acc = (mm_i256 *)malloc((size_t)p_cols * sizeof(mm_i256));
        if (!row_acc) {
            free(z_mat_128);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            mm_i128 c0 = plan->values_128[beg];
            const mm_i128 *z0 = z_mat_128 + (size_t)plan->col_idx[beg] * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                row_acc[j] = mm_i256_mul_i128(c0, z0[j]);
            }
            for (uint32_t idx = beg + 1u; idx < end; idx++) {
                mm_i128 ck = plan->values_128[idx];
                const mm_i128 *zk = z_mat_128 + (size_t)plan->col_idx[idx] * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(ck, zk[j]));
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i256 qv = (denom != 1) ? mm_i256_div_pos_i64(row_acc[j], denom) : row_acc[j];
                if (mm_i256_to_i64_checked(qv, &out_row[j]) != MM_OK) {
                    free(row_acc);
                    free(z_mat_128);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        free(z_mat_128);
        return MM_OK;
    }
}

/* ---------- Retained Multi-Bank Panel Z = R * B & Padded Sub-n^2.25 Products ---------- */

struct IncidencePanel {
    const HyperplaneIncidenceSource *src;
    uint32_t  n_rows;
    uint32_t  p_cols;
    uint64_t  max_b_abs;
    int       has_i64;
    int64_t  *z_i64;
    mm_i128  *z_i128;
};

MM_API int incidence_panel_prepare_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    IncidencePanel **out_panel,
    mm_int_counters *counters
) {
    if (!src || !b_mat || !out_panel || p_cols == 0u) return MM_BAD_ARGUMENT;
    *out_panel = NULL;

    uint32_t n = src->n;
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n * (size_t)p_cols);
    uint64_t fast_b_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)n));

    IncidencePanel *panel = (IncidencePanel *)calloc(1, sizeof(IncidencePanel));
    if (!panel) return MM_ALLOCATION_FAILED;
    panel->src = src;
    panel->n_rows = n;
    panel->p_cols = p_cols;
    panel->max_b_abs = max_b;

    if (max_b == 0ULL) {
        panel->has_i64 = 1;
        if (counters) {
            uint64_t per_vec = (src->dimension >= 3u && src->dimension <= 7u)
                ? mm_projective_prefix_adds_per_vec(src->dimension)
                : src->response_adds_per_vec;
            uint64_t z_adds = per_vec * (uint64_t)p_cols;
            counters->multiplications = 0u;
            counters->additions = z_adds;
            counters->divisions = 0u;
            counters->total_scalar_ops = z_adds;
        }
        *out_panel = panel;
        return MM_OK;
    }

    if (max_b <= fast_b_bound) {
        panel->z_i64 = (int64_t *)malloc((size_t)n * (size_t)p_cols * sizeof(int64_t));
        if (!panel->z_i64) {
            free(panel);
            return MM_ALLOCATION_FAILED;
        }
        int st = MM_OK;
        if (src->dimension >= 3u && src->dimension <= 7u) {
            int rc = radix5_projective_prefix_panel_c11(src, p_cols, b_mat, panel->z_i64, counters);
            if (rc != MM_OK) {
                st = radix5_pruned_incidence_panel_c11(src, p_cols, b_mat, panel->z_i64, counters);
            }
        } else {
            st = radix5_pruned_incidence_panel_c11(src, p_cols, b_mat, panel->z_i64, counters);
        }
        if (st != MM_OK) {
            free(panel->z_i64);
            free(panel);
            return st;
        }
        panel->has_i64 = 1;
    } else {
        panel->z_i128 = (mm_i128 *)malloc((size_t)n * (size_t)p_cols * sizeof(mm_i128));
        if (!panel->z_i128) {
            free(panel);
            return MM_ALLOCATION_FAILED;
        }
        int st = radix5_pruned_incidence_panel_i128(src, p_cols, b_mat, panel->z_i128, counters);
        if (st != MM_OK) {
            free(panel->z_i128);
            free(panel);
            return st;
        }
        panel->has_i64 = 0;
    }

    *out_panel = panel;
    return MM_OK;
}

MM_API void incidence_panel_destroy_c11(IncidencePanel *panel) {
    if (!panel) return;
    free(panel->z_i64);
    free(panel->z_i128);
    free(panel);
}

MM_API int matmul_incidence_ktap_with_z_c11(
    const IncidenceKtapPlan *plan,
    const IncidencePanel *panel,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!plan || !panel || !out_mat || plan->src->n != panel->n_rows || panel->p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }

    uint32_t n = panel->n_rows;
    uint32_t m = plan->m_rows;
    uint32_t p_cols = panel->p_cols;
    int64_t denom = plan->denominator;

    uint64_t non_empty_rows = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        if (plan->row_ptr[i + 1u] > plan->row_ptr[i]) non_empty_rows++;
    }

    if (counters) {
        uint64_t P = p_cols;
        uint64_t muls = (uint64_t)plan->nnz * P;
        uint64_t cz_adds = ((uint64_t)plan->nnz - non_empty_rows) * P;
        uint64_t divs = (denom != 1) ? (non_empty_rows * P) : 0u;
        counters->multiplications = muls;
        counters->additions = cz_adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + cz_adds + divs;
    }

    if (panel->max_b_abs == 0ULL || plan->nnz == 0u) {
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = plan->max_row_l1_bits + mm_bitlen64(panel->max_b_abs) + mm_ceil_log2_u32(n + 1u);

    if (panel->has_i64 && plan->all_values_fit_i64 && req_bits <= 62u) {
        const int64_t *z_mat = panel->z_i64;
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            int64_t c0 = plan->values[beg];
            const int64_t * __restrict z0 = z_mat + (size_t)plan->col_idx[beg] * p_cols;
            for (uint32_t j = 0u; j < p_cols; j++) {
                out_row[j] = c0 * z0[j];
            }
            for (uint32_t idx = beg + 1u; idx < end; idx++) {
                int64_t ck = plan->values[idx];
                const int64_t * __restrict zk = z_mat + (size_t)plan->col_idx[idx] * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] += ck * zk[j];
                }
            }
            if (denom != 1) {
                for (uint32_t j = 0u; j < p_cols; j++) {
                    out_row[j] /= denom;
                }
            }
        }
        return MM_OK;
    }

    if (req_bits <= 125u) {
        mm_i128 *row_acc = (mm_i128 *)malloc((size_t)p_cols * sizeof(mm_i128));
        if (!row_acc) return MM_ALLOCATION_FAILED;
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            mm_i128 c0 = plan->values_128[beg];
            uint32_t col0 = plan->col_idx[beg];
            if (panel->has_i64) {
                const int64_t *z0 = panel->z_i64 + (size_t)col0 * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i128_mul(c0, mm_i128_from_i64(z0[j]));
                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                    mm_i128 ck = plan->values_128[idx];
                    const int64_t *zk = panel->z_i64 + (size_t)plan->col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        row_acc[j] = mm_i128_add(row_acc[j], mm_i128_mul(ck, mm_i128_from_i64(zk[j])));
                    }
                }
            } else {
                const mm_i128 *z0 = panel->z_i128 + (size_t)col0 * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i128_mul(c0, z0[j]);
                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                    mm_i128 ck = plan->values_128[idx];
                    const mm_i128 *zk = panel->z_i128 + (size_t)plan->col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        row_acc[j] = mm_i128_add(row_acc[j], mm_i128_mul(ck, zk[j]));
                    }
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i128 qv = row_acc[j];
                if (denom != 1) mm_i128_divmod_pos_i64(qv, denom, &qv, NULL);
                if (mm_i128_to_i64_checked(qv, &out_row[j]) != MM_OK) {
                    free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        return MM_OK;
    }

    {
        mm_i256 *row_acc = (mm_i256 *)malloc((size_t)p_cols * sizeof(mm_i256));
        if (!row_acc) return MM_ALLOCATION_FAILED;
        for (uint32_t i = 0u; i < m; i++) {
            int64_t * __restrict out_row = out_mat + (size_t)i * p_cols;
            uint32_t beg = plan->row_ptr[i];
            uint32_t end = plan->row_ptr[i + 1u];
            if (beg == end) {
                memset(out_row, 0, (size_t)p_cols * sizeof(int64_t));
                continue;
            }
            mm_i128 c0 = plan->values_128[beg];
            uint32_t col0 = plan->col_idx[beg];
            if (panel->has_i64) {
                const int64_t *z0 = panel->z_i64 + (size_t)col0 * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i256_mul_i128(c0, mm_i128_from_i64(z0[j]));
                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                    mm_i128 ck = plan->values_128[idx];
                    const int64_t *zk = panel->z_i64 + (size_t)plan->col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(ck, mm_i128_from_i64(zk[j])));
                    }
                }
            } else {
                const mm_i128 *z0 = panel->z_i128 + (size_t)col0 * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) row_acc[j] = mm_i256_mul_i128(c0, z0[j]);
                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                    mm_i128 ck = plan->values_128[idx];
                    const mm_i128 *zk = panel->z_i128 + (size_t)plan->col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(ck, zk[j]));
                    }
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                mm_i256 qv = (denom != 1) ? mm_i256_div_pos_i64(row_acc[j], denom) : row_acc[j];
                if (mm_i256_to_i64_checked(qv, &out_row[j]) != MM_OK) {
                    free(row_acc);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        free(row_acc);
        return MM_OK;
    }
}

MM_API int matmul_incidence_padded_c11(
    const IncidenceKtapPlan *ambient_plan,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!ambient_plan || !b_mat || !out_mat || n_inner == 0u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t k_ambient = ambient_plan->src->n;
    if (n_inner > k_ambient) {
        return MM_BAD_ARGUMENT;
    }
    if (n_inner == k_ambient) {
        return matmul_incidence_ktap_c11(ambient_plan, p_cols, b_mat, out_mat, counters);
    }

    uint32_t m_rows = ambient_plan->m_rows;
    uint32_t tile_p = (p_cols < 256u) ? p_cols : 256u;
    int64_t *b_pad = (int64_t *)calloc((size_t)k_ambient * (size_t)tile_p, sizeof(int64_t));
    int64_t *out_tile = (tile_p == p_cols) ? NULL : (int64_t *)malloc((size_t)m_rows * (size_t)tile_p * sizeof(int64_t));
    if (!b_pad || (tile_p != p_cols && !out_tile)) {
        free(b_pad);
        free(out_tile);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t tot_muls = 0u, tot_adds = 0u, tot_divs = 0u;
    for (uint32_t c0 = 0u; c0 < p_cols; c0 += tile_p) {
        uint32_t wp = ((p_cols - c0) < tile_p) ? (p_cols - c0) : tile_p;
        for (uint32_t r = 0u; r < n_inner; r++) {
            memcpy(b_pad + (size_t)r * wp, b_mat + (size_t)r * p_cols + c0, (size_t)wp * sizeof(int64_t));
        }
        memset(b_pad + (size_t)n_inner * wp, 0, (size_t)(k_ambient - n_inner) * (size_t)wp * sizeof(int64_t));

        int64_t *dst = (tile_p == p_cols) ? out_mat : out_tile;
        mm_int_counters c_tile = {0u, 0u, 0u, 0u};
        int st = matmul_incidence_ktap_c11(ambient_plan, wp, b_pad, dst, counters ? &c_tile : NULL);
        if (st != MM_OK) {
            free(b_pad);
            free(out_tile);
            return st;
        }
        if (tile_p != p_cols) {
            for (uint32_t i = 0u; i < m_rows; i++) {
                memcpy(out_mat + (size_t)i * p_cols + c0, out_tile + (size_t)i * wp, (size_t)wp * sizeof(int64_t));
            }
        }
        tot_muls += c_tile.multiplications;
        tot_adds += c_tile.additions;
        tot_divs += c_tile.divisions;
    }

    if (counters) {
        counters->multiplications = tot_muls;
        counters->additions = tot_adds;
        counters->divisions = tot_divs;
        counters->total_scalar_ops = tot_muls + tot_adds + tot_divs;
    }

    free(b_pad);
    free(out_tile);
    return MM_OK;
}

/* ---------- Multi-Block Tiled F_5^d Padded Products Sharing Z_{t, b_j} ---------- */

struct IncidenceTiledPlan {
    HyperplaneIncidenceSource *owned_src;
    uint32_t dimension;
    uint32_t tile_k;
    uint32_t m_rows;
    uint32_t n_inner;
    uint32_t q_m;
    uint32_t q_n;
    int      all_tiles_fit_i64;
    uint32_t max_tile_l1_bits;
    uint64_t total_nnz;
    IncidenceKtapPlan **tiles; /* [q_m * q_n] owned plans in row-major (bi * q_n + t) */
};

static uint64_t mm_pruned_radix5_adds_per_vec(uint32_t d) {
    if (d <= 1u) return 4ULL;
    uint64_t n = 1ULL;
    for (uint32_t s = 0u; s < d; s++) n *= 5ULL;
    uint64_t q = n / 5ULL;
    uint64_t adds = 0ULL;
    uint64_t p5 = 5ULL;
    for (uint32_t stg = 0u; stg < d - 1u; stg++) {
        uint64_t sp_groups = n / p5;
        adds += sp_groups * 4ULL + (q - sp_groups) * 100ULL;
        p5 *= 5ULL;
    }
    adds += 4ULL + 20ULL * (q - 1ULL);
    return adds;
}

MM_API int incidence_tiled_select_dim_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    uint32_t k_tap_hint,
    uint32_t *out_dimension,
    uint32_t *out_tile_k
) {
    if (m_rows == 0u || n_inner == 0u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }
    uint64_t kt = (k_tap_hint > 0u) ? (uint64_t)k_tap_hint : 4ULL;
    uint32_t best_d = 3u;
    uint32_t best_k = 125u;
    mm_i128 best_cost = mm_i128_zero();
    int has_best = 0;

    uint32_t k_cur = 5u;
    for (uint32_t d = 2u; d <= 5u; d++) {
        k_cur *= 5u;
        uint64_t K = (uint64_t)k_cur;
        uint64_t q_m = ((uint64_t)m_rows + K - 1ULL) / K;
        uint64_t q_n = ((uint64_t)n_inner + K - 1ULL) / K;
        uint64_t q_p = ((uint64_t)p_cols + K - 1ULL) / K;
        uint64_t a_rad = mm_pruned_radix5_adds_per_vec(d);

        /* Padded total scalar operations:
         *   q_n * A_rad(d) * (q_p * K) + q_m * q_n * q_p * (2 * k_tap - 1) * K^2
         *   + (q_n - 1) * (q_m * K) * (q_p * K) */
        mm_i128 c_rad = mm_i128_mul(
            mm_i128_from_i64((int64_t)(q_n * a_rad)),
            mm_i128_from_i64((int64_t)(q_p * K))
        );
        mm_i128 c_tap = mm_i128_mul(
            mm_i128_from_i64((int64_t)(q_m * q_n * q_p)),
            mm_i128_from_i64((int64_t)((2ULL * kt - 1ULL) * K * K))
        );
        mm_i128 c_acc = (q_n > 1ULL)
            ? mm_i128_mul(
                mm_i128_from_i64((int64_t)((q_n - 1ULL) * q_m * K)),
                mm_i128_from_i64((int64_t)(q_p * K))
              )
            : mm_i128_zero();
        mm_i128 cost = mm_i128_add(mm_i128_add(c_rad, c_tap), c_acc);
        if (!has_best || mm_i128_is_neg(mm_i128_sub(cost, best_cost))) {
            best_cost = cost;
            best_d = d;
            best_k = k_cur;
            has_best = 1;
        }
    }

    if (out_dimension) *out_dimension = best_d;
    if (out_tile_k)    *out_tile_k    = best_k;
    return MM_OK;
}

static void incidence_tiled_finalize_meta(IncidenceTiledPlan *plan) {
    int all_fit64 = 1;
    uint32_t max_l1 = 0u;
    uint64_t tot_nnz = 0u;
    size_t num_tiles = (size_t)plan->q_m * (size_t)plan->q_n;
    for (size_t idx = 0u; idx < num_tiles; idx++) {
        const IncidenceKtapPlan *tp = plan->tiles[idx];
        if (!tp->all_values_fit_i64) all_fit64 = 0;
        if (tp->max_row_l1_bits > max_l1) max_l1 = tp->max_row_l1_bits;
        tot_nnz += tp->nnz;
    }
    plan->all_tiles_fit_i64 = all_fit64;
    plan->max_tile_l1_bits = max_l1;
    plan->total_nnz = tot_nnz;
}

MM_API void incidence_tiled_plan_destroy_c11(IncidenceTiledPlan *plan) {
    if (!plan) return;
    if (plan->tiles) {
        size_t num_tiles = (size_t)plan->q_m * (size_t)plan->q_n;
        for (size_t idx = 0u; idx < num_tiles; idx++) {
            incidence_ktap_plan_destroy_c11(plan->tiles[idx]);
        }
        free(plan->tiles);
    }
    hyperplane_incidence_destroy_c11(plan->owned_src);
    free(plan);
}

MM_API int incidence_tiled_plan_compile_c11(
    uint32_t dimension,
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols_hint,
    uint32_t k_tap_hint,
    const int64_t *a_mat,
    uint32_t a_row_stride,
    IncidenceTiledPlan **out_plan,
    uint64_t *out_total_nnz,
    mm_int_counters *compile_counters
) {
    if (!a_mat || !out_plan || m_rows == 0u || n_inner == 0u) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;
    uint32_t ld_a = (a_row_stride == 0u) ? n_inner : a_row_stride;
    if (ld_a < n_inner) {
        return MM_BAD_ARGUMENT;
    }

    uint32_t dim = dimension;
    uint32_t K = 1u;
    if (dim == 0u) {
        uint32_t p_eff = (p_cols_hint > 0u) ? p_cols_hint : n_inner;
        int st = incidence_tiled_select_dim_c11(m_rows, n_inner, p_eff, k_tap_hint, &dim, &K);
        if (st != MM_OK) return st;
    } else {
        if (dim < 1u || dim > 7u) return MM_BAD_ARGUMENT;
        for (uint32_t s = 0u; s < dim; s++) K *= 5u;
    }

    uint32_t q_m = (m_rows + K - 1u) / K;
    uint32_t q_n = (n_inner + K - 1u) / K;
    size_t num_tiles = (size_t)q_m * (size_t)q_n;

    IncidenceTiledPlan *plan = (IncidenceTiledPlan *)calloc(1, sizeof(IncidenceTiledPlan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->dimension = dim;
    plan->tile_k = K;
    plan->m_rows = m_rows;
    plan->n_inner = n_inner;
    plan->q_m = q_m;
    plan->q_n = q_n;

    int st = hyperplane_incidence_create_c11(dim, &plan->owned_src);
    if (st != MM_OK) {
        free(plan);
        return st;
    }
    plan->tiles = (IncidenceKtapPlan **)calloc(num_tiles, sizeof(IncidenceKtapPlan *));
    int64_t *a_tile = (int64_t *)malloc((size_t)K * (size_t)K * sizeof(int64_t));
    if (!plan->tiles || !a_tile) {
        free(a_tile);
        incidence_tiled_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t tot_cmuls = 0u, tot_cadds = 0u, tot_cdivs = 0u;
    for (uint32_t bi = 0u; bi < q_m; bi++) {
        uint32_t r0 = bi * K;
        uint32_t m_bi = ((m_rows - r0) < K) ? (m_rows - r0) : K;
        for (uint32_t t = 0u; t < q_n; t++) {
            uint32_t c0 = t * K;
            uint32_t avail_c = (c0 < ld_a) ? (ld_a - c0) : 0u;
            uint32_t copy_w = (avail_c < K) ? avail_c : K;
            for (uint32_t i = 0u; i < m_bi; i++) {
                int64_t *dst_r = a_tile + (size_t)i * K;
                if (copy_w > 0u) {
                    memcpy(dst_r, a_mat + (size_t)(r0 + i) * ld_a + c0, (size_t)copy_w * sizeof(int64_t));
                }
                if (copy_w < K) {
                    memset(dst_r + copy_w, 0, (size_t)(K - copy_w) * sizeof(int64_t));
                }
            }
            mm_int_counters cc = {0u, 0u, 0u, 0u};
            st = incidence_ktap_plan_compile_blind_c11(
                plan->owned_src,
                m_bi,
                a_tile,
                &plan->tiles[(size_t)bi * q_n + t],
                NULL,
                compile_counters ? &cc : NULL
            );
            if (st != MM_OK) {
                free(a_tile);
                incidence_tiled_plan_destroy_c11(plan);
                return st;
            }
            tot_cmuls += cc.multiplications;
            tot_cadds += cc.additions;
            tot_cdivs += cc.divisions;
        }
    }
    free(a_tile);

    incidence_tiled_finalize_meta(plan);
    if (out_total_nnz) *out_total_nnz = plan->total_nnz;
    if (compile_counters) {
        compile_counters->multiplications = tot_cmuls;
        compile_counters->additions = tot_cadds;
        compile_counters->divisions = tot_cdivs;
        compile_counters->total_scalar_ops = tot_cmuls + tot_cadds + tot_cdivs;
    }
    *out_plan = plan;
    return MM_OK;
}

MM_API int incidence_tiled_plan_from_csr_c11(
    uint32_t dimension,
    uint32_t m_rows,
    uint32_t n_inner,
    const uint32_t *const *tile_row_ptrs,
    const uint32_t *const *tile_col_idxs,
    const int64_t *const *tile_values,
    const int64_t *tile_denominators,
    IncidenceTiledPlan **out_plan
) {
    if (!tile_row_ptrs || !tile_col_idxs || !tile_values || !out_plan ||
        m_rows == 0u || n_inner == 0u || dimension < 1u || dimension > 7u) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;
    uint32_t K = 1u;
    for (uint32_t s = 0u; s < dimension; s++) K *= 5u;
    uint32_t q_m = (m_rows + K - 1u) / K;
    uint32_t q_n = (n_inner + K - 1u) / K;
    size_t num_tiles = (size_t)q_m * (size_t)q_n;

    IncidenceTiledPlan *plan = (IncidenceTiledPlan *)calloc(1, sizeof(IncidenceTiledPlan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->dimension = dimension;
    plan->tile_k = K;
    plan->m_rows = m_rows;
    plan->n_inner = n_inner;
    plan->q_m = q_m;
    plan->q_n = q_n;

    int st = hyperplane_incidence_create_c11(dimension, &plan->owned_src);
    if (st != MM_OK) {
        free(plan);
        return st;
    }
    plan->tiles = (IncidenceKtapPlan **)calloc(num_tiles, sizeof(IncidenceKtapPlan *));
    if (!plan->tiles) {
        incidence_tiled_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t bi = 0u; bi < q_m; bi++) {
        uint32_t r0 = bi * K;
        uint32_t m_bi = ((m_rows - r0) < K) ? (m_rows - r0) : K;
        for (uint32_t t = 0u; t < q_n; t++) {
            size_t tidx = (size_t)bi * q_n + t;
            int64_t den = tile_denominators ? tile_denominators[tidx] : 1;
            st = incidence_ktap_plan_from_csr_c11(
                plan->owned_src,
                m_bi,
                tile_row_ptrs[tidx],
                tile_col_idxs[tidx],
                tile_values[tidx],
                den,
                &plan->tiles[tidx]
            );
            if (st != MM_OK) {
                incidence_tiled_plan_destroy_c11(plan);
                return st;
            }
        }
    }

    incidence_tiled_finalize_meta(plan);
    *out_plan = plan;
    return MM_OK;
}

MM_API int matmul_incidence_tiled_padded_c11(
    const IncidenceTiledPlan *tiled_plan,
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    uint32_t a_row_stride,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!b_mat || !out_mat || m_rows == 0u || n_inner == 0u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }

    IncidenceTiledPlan *temp_plan = NULL;
    const IncidenceTiledPlan *plan = tiled_plan;
    if (!plan) {
        if (!a_mat) return MM_BAD_ARGUMENT;
        int st_c = incidence_tiled_plan_compile_c11(
            0u, m_rows, n_inner, p_cols, 4u, a_mat, a_row_stride, &temp_plan, NULL, NULL
        );
        if (st_c != MM_OK) return st_c;
        plan = temp_plan;
    } else if (plan->m_rows != m_rows || plan->n_inner != n_inner) {
        return MM_BAD_ARGUMENT;
    }

    const HyperplaneIncidenceSource *src = plan->owned_src;
    uint32_t K = plan->tile_k;
    uint32_t q_m = plan->q_m;
    uint32_t q_n = plan->q_n;

    if (counters) {
        uint64_t P = (uint64_t)p_cols;
        uint64_t z_adds = (uint64_t)q_n * src->response_adds_per_vec * P;
        uint64_t muls = 0u;
        uint64_t cz_adds = 0u;
        uint64_t divs = 0u;
        uint64_t inter_tile_adds = 0u;

        for (uint32_t bi = 0u; bi < q_m; bi++) {
            uint32_t r0 = bi * K;
            uint32_t m_bi = ((m_rows - r0) < K) ? (m_rows - r0) : K;
            for (uint32_t t = 0u; t < q_n; t++) {
                const IncidenceKtapPlan *tp = plan->tiles[(size_t)bi * q_n + t];
                uint64_t ne_rows = 0u;
                for (uint32_t i = 0u; i < tp->m_rows; i++) {
                    if (tp->row_ptr[i + 1u] > tp->row_ptr[i]) ne_rows++;
                }
                muls += (uint64_t)tp->nnz * P;
                cz_adds += ((uint64_t)tp->nnz - ne_rows) * P;
                if (tp->denominator != 1) divs += ne_rows * P;
            }
            for (uint32_t i = 0u; i < m_bi; i++) {
                uint64_t active_t = 0u;
                for (uint32_t t = 0u; t < q_n; t++) {
                    const IncidenceKtapPlan *tp = plan->tiles[(size_t)bi * q_n + t];
                    if (tp->row_ptr[i + 1u] > tp->row_ptr[i]) active_t++;
                }
                if (active_t > 1u) {
                    inter_tile_adds += (active_t - 1u) * P;
                }
            }
        }
        uint64_t tot_adds = z_adds + cz_adds + inter_tile_adds;
        counters->multiplications = muls;
        counters->additions = tot_adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + tot_adds + divs;
    }

    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n_inner * (size_t)p_cols);
    if (max_b == 0ULL || plan->total_nnz == 0ULL) {
        memset(out_mat, 0, (size_t)m_rows * (size_t)p_cols * sizeof(int64_t));
        incidence_tiled_plan_destroy_c11(temp_plan);
        return MM_OK;
    }

    uint32_t total_req_bits = plan->max_tile_l1_bits
                            + mm_bitlen64(max_b)
                            + mm_ceil_log2_u32(K + 1u)
                            + mm_ceil_log2_u32(q_n + 1u);
    uint64_t fast_b_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)K));
    uint32_t tile_p = (p_cols < 64u) ? p_cols : 64u;

    if (plan->all_tiles_fit_i64 && max_b <= fast_b_bound && total_req_bits <= 62u) {
        uint32_t q_slice = src->q;
        uint32_t rad_tile = (tile_p < 16u) ? tile_p : 16u;
        int64_t *b_pad      = (int64_t *)malloc((size_t)K * (size_t)tile_p * sizeof(int64_t));
        int64_t *z_panel    = (int64_t *)malloc((size_t)K * (size_t)tile_p * sizeof(int64_t));
        int64_t *cur_slots  = (int64_t *)malloc((size_t)K * 5u * (size_t)rad_tile * sizeof(int64_t));
        int64_t *nxt_slots  = (int64_t *)malloc((size_t)K * 5u * (size_t)rad_tile * sizeof(int64_t));
        int64_t *buckets    = (int64_t *)calloc((size_t)(2u * q_slice) * 5u * (size_t)rad_tile, sizeof(int64_t));
        uint8_t *cur_sparse = (uint8_t *)malloc((size_t)K * sizeof(uint8_t));
        uint8_t *nxt_sparse = (uint8_t *)malloc((size_t)K * sizeof(uint8_t));
        int64_t row_div_tmp[64];

        if (!b_pad || !z_panel || !cur_slots || !nxt_slots || !buckets || !cur_sparse || !nxt_sparse) {
            free(b_pad); free(z_panel); free(cur_slots); free(nxt_slots);
            free(buckets); free(cur_sparse); free(nxt_sparse);
            incidence_tiled_plan_destroy_c11(temp_plan);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t c0 = 0u; c0 < p_cols; c0 += tile_p) {
            uint32_t wp = ((p_cols - c0) < tile_p) ? (p_cols - c0) : tile_p;

            for (uint32_t t = 0u; t < q_n; t++) {
                uint32_t r_b0 = t * K;
                uint32_t w_t = ((n_inner - r_b0) < K) ? (n_inner - r_b0) : K;
                const int64_t *b_src_ptr;
                uint32_t b_ld;
                if (w_t == K) {
                    b_src_ptr = b_mat + (size_t)r_b0 * p_cols + c0;
                    b_ld = p_cols;
                } else {
                    for (uint32_t r = 0u; r < w_t; r++) {
                        memcpy(b_pad + (size_t)r * wp, b_mat + (size_t)(r_b0 + r) * p_cols + c0, (size_t)wp * sizeof(int64_t));
                    }
                    memset(b_pad + (size_t)w_t * wp, 0, (size_t)(K - w_t) * (size_t)wp * sizeof(int64_t));
                    b_src_ptr = b_pad;
                    b_ld = wp;
                }

                /* Prepare shared L2-resident Z_{t, b_j} = R_K * B_{t, b_j} ONCE across all q_m row-tiles */
                for (uint32_t sub_c = 0u; sub_c < wp; sub_c += rad_tile) {
                    uint32_t swp = ((wp - sub_c) < rad_tile) ? (wp - sub_c) : rad_tile;
                    (void)forward_pruned_chunk_i64(
                        src, swp, b_src_ptr + sub_c, b_ld, 0,
                        cur_slots, nxt_slots, cur_sparse, nxt_sparse, buckets
                    );
                    for (uint32_t k = 0u; k < K; k++) {
                        uint32_t ca = src->coord_p[k];
                        uint32_t ct = src->coord_t[k];
                        const int64_t *src_r = buckets + (size_t)(ca * 5u + ct) * swp;
                        memcpy(z_panel + (size_t)k * wp + sub_c, src_r, (size_t)swp * sizeof(int64_t));
                    }
                }

                for (uint32_t bi = 0u; bi < q_m; bi++) {
                    const IncidenceKtapPlan *tp = plan->tiles[(size_t)bi * q_n + t];
                    uint32_t m_bi = tp->m_rows;
                    uint32_t r_out0 = bi * K;
                    if (tp->nnz == 0u) {
                        if (t == 0u) {
                            for (uint32_t i = 0u; i < m_bi; i++) {
                                memset(out_mat + (size_t)(r_out0 + i) * p_cols + c0, 0, (size_t)wp * sizeof(int64_t));
                            }
                        }
                        continue;
                    }
                    int64_t denom = tp->denominator;

                    if (denom == 1) {
                        for (uint32_t i = 0u; i < m_bi; i++) {
                            uint32_t beg = tp->row_ptr[i];
                            uint32_t end = tp->row_ptr[i + 1u];
                            int64_t * __restrict out_row = out_mat + (size_t)(r_out0 + i) * p_cols + c0;
                            if (beg == end) {
                                if (t == 0u) memset(out_row, 0, (size_t)wp * sizeof(int64_t));
                                continue;
                            }
                            uint32_t idx = beg;
                            if (t == 0u) {
                                if ((end - idx) >= 4u) {
                                    int64_t v0 = tp->values[idx + 0u], v1 = tp->values[idx + 1u];
                                    int64_t v2 = tp->values[idx + 2u], v3 = tp->values[idx + 3u];
                                    const int64_t * __restrict z0 = z_panel + (size_t)tp->col_idx[idx + 0u] * wp;
                                    const int64_t * __restrict z1 = z_panel + (size_t)tp->col_idx[idx + 1u] * wp;
                                    const int64_t * __restrict z2 = z_panel + (size_t)tp->col_idx[idx + 2u] * wp;
                                    const int64_t * __restrict z3 = z_panel + (size_t)tp->col_idx[idx + 3u] * wp;
                                    for (uint32_t j = 0u; j < wp; j++) {
                                        out_row[j] = v0 * z0[j] + v1 * z1[j] + v2 * z2[j] + v3 * z3[j];
                                    }
                                    idx += 4u;
                                } else {
                                    int64_t v0 = tp->values[idx];
                                    const int64_t * __restrict z0 = z_panel + (size_t)tp->col_idx[idx] * wp;
                                    for (uint32_t j = 0u; j < wp; j++) {
                                        out_row[j] = v0 * z0[j];
                                    }
                                    idx += 1u;
                                }
                            }
                            while ((end - idx) >= 4u) {
                                int64_t v0 = tp->values[idx + 0u], v1 = tp->values[idx + 1u];
                                int64_t v2 = tp->values[idx + 2u], v3 = tp->values[idx + 3u];
                                const int64_t * __restrict z0 = z_panel + (size_t)tp->col_idx[idx + 0u] * wp;
                                const int64_t * __restrict z1 = z_panel + (size_t)tp->col_idx[idx + 1u] * wp;
                                const int64_t * __restrict z2 = z_panel + (size_t)tp->col_idx[idx + 2u] * wp;
                                const int64_t * __restrict z3 = z_panel + (size_t)tp->col_idx[idx + 3u] * wp;
                                for (uint32_t j = 0u; j < wp; j++) {
                                    out_row[j] += v0 * z0[j] + v1 * z1[j] + v2 * z2[j] + v3 * z3[j];
                                }
                                idx += 4u;
                            }
                            for (; idx < end; idx++) {
                                int64_t ck = tp->values[idx];
                                const int64_t * __restrict zk = z_panel + (size_t)tp->col_idx[idx] * wp;
                                for (uint32_t j = 0u; j < wp; j++) {
                                    out_row[j] += ck * zk[j];
                                }
                            }
                        }
                    } else {
                        for (uint32_t i = 0u; i < m_bi; i++) {
                            uint32_t beg = tp->row_ptr[i];
                            uint32_t end = tp->row_ptr[i + 1u];
                            int64_t * __restrict out_row = out_mat + (size_t)(r_out0 + i) * p_cols + c0;
                            if (beg == end) {
                                if (t == 0u) memset(out_row, 0, (size_t)wp * sizeof(int64_t));
                                continue;
                            }
                            int64_t c_first = tp->values[beg];
                            const int64_t * __restrict z_first = z_panel + (size_t)tp->col_idx[beg] * wp;
                            for (uint32_t j = 0u; j < wp; j++) {
                                row_div_tmp[j] = c_first * z_first[j];
                            }
                            for (uint32_t idx = beg + 1u; idx < end; idx++) {
                                int64_t ck = tp->values[idx];
                                const int64_t * __restrict zk = z_panel + (size_t)tp->col_idx[idx] * wp;
                                for (uint32_t j = 0u; j < wp; j++) {
                                    row_div_tmp[j] += ck * zk[j];
                                }
                            }
                            if (t == 0u) {
                                for (uint32_t j = 0u; j < wp; j++) out_row[j] = row_div_tmp[j] / denom;
                            } else {
                                for (uint32_t j = 0u; j < wp; j++) out_row[j] += row_div_tmp[j] / denom;
                            }
                        }
                    }
                }
            }
        }

        free(b_pad); free(z_panel); free(cur_slots); free(nxt_slots);
        free(buckets); free(cur_sparse); free(nxt_sparse);
        incidence_tiled_plan_destroy_c11(temp_plan);
        return MM_OK;
    }

    /* Full-precision 256-bit multi-tile exact accumulation (handles arbitrary 64-bit cancellations & overflow) */
    {
        int64_t *b_pad = (int64_t *)malloc((size_t)K * (size_t)tile_p * sizeof(int64_t));
        mm_i256 *acc256 = (mm_i256 *)malloc((size_t)m_rows * (size_t)tile_p * sizeof(mm_i256));
        mm_i256 *row_acc = (mm_i256 *)malloc((size_t)tile_p * sizeof(mm_i256));
        if (!b_pad || !acc256 || !row_acc) {
            free(b_pad);
            free(acc256);
            free(row_acc);
            incidence_tiled_plan_destroy_c11(temp_plan);
            return MM_ALLOCATION_FAILED;
        }

        for (uint32_t c0 = 0u; c0 < p_cols; c0 += tile_p) {
            uint32_t wp = ((p_cols - c0) < tile_p) ? (p_cols - c0) : tile_p;
            memset(acc256, 0, (size_t)m_rows * (size_t)wp * sizeof(mm_i256));

            for (uint32_t t = 0u; t < q_n; t++) {
                uint32_t r_b0 = t * K;
                uint32_t w_t = ((n_inner - r_b0) < K) ? (n_inner - r_b0) : K;
                for (uint32_t r = 0u; r < w_t; r++) {
                    memcpy(b_pad + (size_t)r * wp, b_mat + (size_t)(r_b0 + r) * p_cols + c0, (size_t)wp * sizeof(int64_t));
                }
                if (w_t < K) {
                    memset(b_pad + (size_t)w_t * wp, 0, (size_t)(K - w_t) * (size_t)wp * sizeof(int64_t));
                }

                IncidencePanel *panel = NULL;
                int st = incidence_panel_prepare_c11(src, wp, b_pad, &panel, NULL);
                if (st != MM_OK) {
                    free(b_pad);
                    free(acc256);
                    free(row_acc);
                    incidence_tiled_plan_destroy_c11(temp_plan);
                    return st;
                }

                if (panel->max_b_abs > 0ULL) {
                    for (uint32_t bi = 0u; bi < q_m; bi++) {
                        const IncidenceKtapPlan *tp = plan->tiles[(size_t)bi * q_n + t];
                        if (tp->nnz == 0u) continue;
                        uint32_t m_bi = tp->m_rows;
                        int64_t denom = tp->denominator;
                        uint32_t r_out0 = bi * K;

                        for (uint32_t i = 0u; i < m_bi; i++) {
                            uint32_t beg = tp->row_ptr[i];
                            uint32_t end = tp->row_ptr[i + 1u];
                            if (beg == end) continue;
                            mm_i128 c_first = tp->values_128[beg];
                            uint32_t col_first = tp->col_idx[beg];
                            if (panel->has_i64) {
                                const int64_t *z0 = panel->z_i64 + (size_t)col_first * wp;
                                for (uint32_t j = 0u; j < wp; j++) {
                                    row_acc[j] = mm_i256_mul_i128(c_first, mm_i128_from_i64(z0[j]));
                                }
                                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                                    mm_i128 ck = tp->values_128[idx];
                                    const int64_t *zk = panel->z_i64 + (size_t)tp->col_idx[idx] * wp;
                                    for (uint32_t j = 0u; j < wp; j++) {
                                        row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(ck, mm_i128_from_i64(zk[j])));
                                    }
                                }
                            } else {
                                const mm_i128 *z0 = panel->z_i128 + (size_t)col_first * wp;
                                for (uint32_t j = 0u; j < wp; j++) {
                                    row_acc[j] = mm_i256_mul_i128(c_first, z0[j]);
                                }
                                for (uint32_t idx = beg + 1u; idx < end; idx++) {
                                    mm_i128 ck = tp->values_128[idx];
                                    const mm_i128 *zk = panel->z_i128 + (size_t)tp->col_idx[idx] * wp;
                                    for (uint32_t j = 0u; j < wp; j++) {
                                        row_acc[j] = mm_i256_add(row_acc[j], mm_i256_mul_i128(ck, zk[j]));
                                    }
                                }
                            }
                            mm_i256 *dst_row = acc256 + (size_t)(r_out0 + i) * wp;
                            for (uint32_t j = 0u; j < wp; j++) {
                                mm_i256 qv = (denom != 1) ? mm_i256_div_pos_i64(row_acc[j], denom) : row_acc[j];
                                dst_row[j] = mm_i256_add(dst_row[j], qv);
                            }
                        }
                    }
                }
                incidence_panel_destroy_c11(panel);
            }

            for (uint32_t i = 0u; i < m_rows; i++) {
                const mm_i256 *src_row = acc256 + (size_t)i * wp;
                int64_t *out_row = out_mat + (size_t)i * p_cols + c0;
                for (uint32_t j = 0u; j < wp; j++) {
                    if (mm_i256_to_i64_checked(src_row[j], &out_row[j]) != MM_OK) {
                        free(b_pad);
                        free(acc256);
                        free(row_acc);
                        incidence_tiled_plan_destroy_c11(temp_plan);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }
        }

        free(b_pad);
        free(acc256);
        free(row_acc);
        incidence_tiled_plan_destroy_c11(temp_plan);
        return MM_OK;
    }
}

/* ---------- Exact O(N log N) Rational Linear Solver via 4x4 Projective Lines ---------- */

static mm_i256 mm_i256_from_i128(mm_i128 a) {
    uint64_t lo = 0ULL, hi = 0ULL;
    mm_i128_tc_limbs(a, &lo, &hi);
    uint64_t ext = mm_i128_is_neg(a) ? ~0ULL : 0ULL;
    mm_i256 r;
    r.w[0] = lo;
    r.w[1] = hi;
    r.w[2] = ext;
    r.w[3] = ext;
    return r;
}

/* Portable bounded multi-limb exact arithmetic (32 x 64-bit = 2048 magnitude bits + sign)
 * eliminating 256-bit cofactor/determinant wraparound at full-range int64_t taps (e.g. z = 2^62)
 * and returning MM_ERR_OVERFLOW cleanly whenever multi-line common denominators exceed capacity. */
#define MM_SOLVE_MAX_LIMBS 32u

typedef struct mm_ubig {
    uint32_t len;
    uint64_t w[MM_SOLVE_MAX_LIMBS];
} mm_ubig;

typedef struct mm_sbig {
    int32_t sign; /* -1, 0, +1 */
    mm_ubig mag;
} mm_sbig;

typedef struct mm_ratsbig {
    mm_sbig num;
    mm_ubig den; /* strictly positive, gcd(|num|, den) == 1 */
} mm_ratsbig;

static void mm_ubig_from_u64(mm_ubig *u, uint64_t v) {
    if (v == 0ULL) {
        u->len = 0u;
    } else {
        u->len = 1u;
        u->w[0] = v;
    }
}

static void mm_ubig_normalize(mm_ubig *u) {
    while (u->len > 0u && u->w[u->len - 1u] == 0ULL) {
        u->len--;
    }
}

static int mm_ubig_cmp(const mm_ubig *a, const mm_ubig *b) {
    if (a->len != b->len) return (a->len > b->len) ? 1 : -1;
    for (uint32_t i = a->len; i > 0u; i--) {
        uint64_t aw = a->w[i - 1u];
        uint64_t bw = b->w[i - 1u];
        if (aw > bw) return 1;
        if (aw < bw) return -1;
    }
    return 0;
}

static int mm_ubig_add(const mm_ubig *a, const mm_ubig *b, mm_ubig *out) {
    mm_ubig r;
    uint32_t max_l = (a->len > b->len) ? a->len : b->len;
    uint64_t carry = 0ULL;
    for (uint32_t i = 0u; i < max_l; i++) {
        uint64_t av = (i < a->len) ? a->w[i] : 0ULL;
        uint64_t bv = (i < b->len) ? b->w[i] : 0ULL;
        uint64_t s1 = av + bv;
        uint64_t c1 = (s1 < av) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        r.w[i] = s2;
        carry = c1 + c2;
    }
    if (carry != 0ULL) {
        if (max_l >= MM_SOLVE_MAX_LIMBS) return MM_ERR_OVERFLOW;
        r.w[max_l++] = carry;
    }
    r.len = max_l;
    mm_ubig_normalize(&r);
    *out = r;
    return MM_OK;
}

static void mm_ubig_sub_ge(const mm_ubig *a, const mm_ubig *b, mm_ubig *out) {
    mm_ubig r;
    uint64_t brw = 0ULL;
    for (uint32_t i = 0u; i < a->len; i++) {
        uint64_t bv = (i < b->len) ? b->w[i] : 0ULL;
        uint64_t bi = bv + brw;
        uint64_t b1 = (bi < bv) ? 1ULL : 0ULL;
        uint64_t b2 = (a->w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = a->w[i] - bi;
        brw = b1 | b2;
    }
    r.len = a->len;
    mm_ubig_normalize(&r);
    *out = r;
}

static int mm_ubig_mul(const mm_ubig *a, const mm_ubig *b, mm_ubig *out) {
    if (a->len == 0u || b->len == 0u) {
        out->len = 0u;
        return MM_OK;
    }
    if (a->len == 1u && b->len == 1u) {
        uint64_t hi = 0ULL;
        uint64_t lo = mm_u128_mul_u64(a->w[0], b->w[0], &hi);
        out->w[0] = lo;
        if (hi != 0ULL) {
            out->w[1] = hi;
            out->len = 2u;
        } else {
            out->len = (lo != 0ULL) ? 1u : 0u;
        }
        return MM_OK;
    }
    if (a->len + b->len - 1u > MM_SOLVE_MAX_LIMBS) {
        return MM_ERR_OVERFLOW;
    }
    mm_ubig r;
    memset(&r, 0, sizeof(r));
    for (uint32_t j = 0u; j < b->len; j++) {
        uint64_t bj = b->w[j];
        if (bj == 0ULL) continue;
        uint64_t carry = 0ULL;
        for (uint32_t i = 0u; i < a->len; i++) {
            if (i + j >= MM_SOLVE_MAX_LIMBS) return MM_ERR_OVERFLOW;
            uint64_t hi = 0ULL;
            uint64_t lo = mm_u128_mul_u64(a->w[i], bj, &hi);
            uint64_t s1 = r.w[i + j] + lo;
            uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            r.w[i + j] = s2;
            carry = hi + c1 + c2;
        }
        if (carry != 0ULL) {
            if (a->len + j >= MM_SOLVE_MAX_LIMBS) return MM_ERR_OVERFLOW;
            r.w[a->len + j] = carry;
        }
    }
    r.len = (a->len + b->len <= MM_SOLVE_MAX_LIMBS) ? (a->len + b->len) : MM_SOLVE_MAX_LIMBS;
    mm_ubig_normalize(&r);
    *out = r;
    return MM_OK;
}

static int mm_ubig_divmod(const mm_ubig *num, const mm_ubig *den, mm_ubig *out_q, mm_ubig *out_r) {
    if (den->len == 0u) return MM_BAD_ARGUMENT;
    if (num->len == 0u) {
        if (out_q) out_q->len = 0u;
        if (out_r) out_r->len = 0u;
        return MM_OK;
    }
    int cmp = mm_ubig_cmp(num, den);
    if (cmp < 0) {
        if (out_q) out_q->len = 0u;
        if (out_r) *out_r = *num;
        return MM_OK;
    }
    if (num->len == 1u && den->len == 1u) {
        uint64_t q0 = num->w[0] / den->w[0];
        uint64_t r0 = num->w[0] % den->w[0];
        if (out_q) mm_ubig_from_u64(out_q, q0);
        if (out_r) mm_ubig_from_u64(out_r, r0);
        return MM_OK;
    }
    if (den->len == 1u) {
        uint64_t d0 = den->w[0];
        uint64_t rem = 0ULL;
        mm_ubig q;
        q.len = num->len;
        for (uint32_t i = num->len; i > 0u; i--) {
            uint64_t qhi = 0ULL, qlo = 0ULL;
            mm_u128_divmod_u64(rem, num->w[i - 1u], d0, &qhi, &qlo, &rem);
            (void)qhi;
            q.w[i - 1u] = qlo;
        }
        mm_ubig_normalize(&q);
        if (out_q) *out_q = q;
        if (out_r) mm_ubig_from_u64(out_r, rem);
        return MM_OK;
    }

    mm_ubig q;
    mm_ubig r;
    memset(&q, 0, sizeof(q));
    memset(&r, 0, sizeof(r));
    uint64_t r_overflow_bit = 0ULL;
    int top_bit = (int)(num->len - 1u) * 64 + (int)mm_bitlen64(num->w[num->len - 1u]) - 1;
    for (int bit = top_bit; bit >= 0; bit--) {
        uint64_t in_bit = (num->w[(uint32_t)bit >> 6] >> ((uint32_t)bit & 63u)) & 1ULL;
        uint64_t carry = in_bit;
        uint32_t rlen = r.len;
        for (uint32_t i = 0u; i < rlen; i++) {
            uint64_t nxt = (r.w[i] << 1) | carry;
            carry = r.w[i] >> 63;
            r.w[i] = nxt;
        }
        if (carry != 0ULL) {
            if (rlen < MM_SOLVE_MAX_LIMBS) {
                r.w[rlen++] = carry;
                r.len = rlen;
            } else {
                r_overflow_bit = carry;
            }
        } else if (rlen == 0u && in_bit != 0ULL) {
            r.w[0] = 1ULL;
            r.len = 1u;
        }
        if (r_overflow_bit != 0ULL || mm_ubig_cmp(&r, den) >= 0) {
            /* Compute r = (r_overflow_bit * 2^(64*MAX) + r) - den, guaranteed < den */
            uint64_t brw = 0ULL;
            uint32_t lim = (r.len > den->len) ? r.len : den->len;
            for (uint32_t i = 0u; i < lim; i++) {
                uint64_t av = (i < r.len) ? r.w[i] : 0ULL;
                uint64_t bv = (i < den->len) ? den->w[i] : 0ULL;
                uint64_t bi = bv + brw;
                uint64_t b1 = (bi < bv) ? 1ULL : 0ULL;
                uint64_t b2 = (av < bi) ? 1ULL : 0ULL;
                r.w[i] = av - bi;
                brw = b1 | b2;
            }
            r_overflow_bit = 0ULL;
            r.len = lim;
            mm_ubig_normalize(&r);
            uint32_t qw = (uint32_t)bit >> 6;
            q.w[qw] |= (1ULL << ((uint32_t)bit & 63u));
            if (qw + 1u > q.len) q.len = qw + 1u;
        }
    }
    mm_ubig_normalize(&q);
    if (out_q) *out_q = q;
    if (out_r) *out_r = r;
    return MM_OK;
}

static mm_ubig mm_ubig_gcd(mm_ubig a, mm_ubig b) {
    while (b.len > 1u) {
        mm_ubig r;
        mm_ubig_divmod(&a, &b, NULL, &r);
        a = b;
        b = r;
    }
    if (b.len == 0u) return a;
    uint64_t vb = b.w[0];
    uint64_t va = 0ULL;
    if (a.len == 0u) {
        return b;
    } else if (a.len == 1u) {
        va = a.w[0];
    } else {
        mm_ubig rem;
        mm_ubig_divmod(&a, &b, NULL, &rem);
        va = (rem.len > 0u) ? rem.w[0] : 0ULL;
    }
    while (vb != 0ULL) {
        uint64_t t = va % vb;
        va = vb;
        vb = t;
    }
    mm_ubig g;
    mm_ubig_from_u64(&g, va);
    return g;
}

static int mm_ubig_lcm(const mm_ubig *a, const mm_ubig *b, mm_ubig *out_lcm) {
    if (a->len == 0u || b->len == 0u) {
        out_lcm->len = 0u;
        return MM_OK;
    }
    mm_ubig g = mm_ubig_gcd(*a, *b);
    mm_ubig qa;
    int st = mm_ubig_divmod(a, &g, &qa, NULL);
    if (st != MM_OK) return st;
    return mm_ubig_mul(&qa, b, out_lcm);
}

static void mm_sbig_zero(mm_sbig *s) {
    s->sign = 0;
    s->mag.len = 0u;
}

static mm_sbig mm_sbig_from_i64(int64_t v) {
    mm_sbig s;
    if (v == 0) {
        s.sign = 0;
        s.mag.len = 0u;
    } else {
        s.sign = (v < 0) ? -1 : 1;
        s.mag.len = 1u;
        s.mag.w[0] = mm_abs_i64(v);
    }
    return s;
}

static mm_sbig mm_sbig_from_ubig(const mm_ubig *u, int32_t sign) {
    mm_sbig s;
    if (u->len == 0u || sign == 0) {
        s.sign = 0;
        s.mag.len = 0u;
    } else {
        s.sign = (sign < 0) ? -1 : 1;
        s.mag = *u;
    }
    return s;
}

static mm_sbig mm_sbig_neg(const mm_sbig *a) {
    mm_sbig r = *a;
    r.sign = -r.sign;
    return r;
}

static int mm_sbig_add(const mm_sbig *a, const mm_sbig *b, mm_sbig *out) {
    if (a->sign == 0) { *out = *b; return MM_OK; }
    if (b->sign == 0) { *out = *a; return MM_OK; }
    if (a->sign == b->sign) {
        mm_ubig m;
        int st = mm_ubig_add(&a->mag, &b->mag, &m);
        if (st != MM_OK) return st;
        *out = mm_sbig_from_ubig(&m, a->sign);
        return MM_OK;
    }
    int cmp = mm_ubig_cmp(&a->mag, &b->mag);
    if (cmp == 0) {
        mm_sbig_zero(out);
        return MM_OK;
    } else if (cmp > 0) {
        mm_ubig m;
        mm_ubig_sub_ge(&a->mag, &b->mag, &m);
        *out = mm_sbig_from_ubig(&m, a->sign);
        return MM_OK;
    } else {
        mm_ubig m;
        mm_ubig_sub_ge(&b->mag, &a->mag, &m);
        *out = mm_sbig_from_ubig(&m, b->sign);
        return MM_OK;
    }
}

static int mm_sbig_sub(const mm_sbig *a, const mm_sbig *b, mm_sbig *out) {
    mm_sbig nb = mm_sbig_neg(b);
    return mm_sbig_add(a, &nb, out);
}

static int mm_sbig_mul(const mm_sbig *a, const mm_sbig *b, mm_sbig *out) {
    if (a->sign == 0 || b->sign == 0) {
        mm_sbig_zero(out);
        return MM_OK;
    }
    mm_ubig m;
    int st = mm_ubig_mul(&a->mag, &b->mag, &m);
    if (st != MM_OK) return st;
    *out = mm_sbig_from_ubig(&m, a->sign * b->sign);
    return MM_OK;
}

static int mm_sbig_to_i64_checked(const mm_sbig *a, int64_t *out) {
    if (a->sign == 0 || a->mag.len == 0u) {
        *out = 0;
        return MM_OK;
    }
    if (a->mag.len > 1u) return MM_ERR_OVERFLOW;
    uint64_t u = a->mag.w[0];
    if (a->sign > 0) {
        if (u > (uint64_t)INT64_MAX) return MM_ERR_OVERFLOW;
        *out = (int64_t)u;
        return MM_OK;
    } else {
        uint64_t lim = (uint64_t)INT64_MAX + 1ULL;
        if (u > lim) return MM_ERR_OVERFLOW;
        *out = (u == lim) ? INT64_MIN : -(int64_t)u;
        return MM_OK;
    }
}

static int mm_ubig_to_pos_i64_checked(const mm_ubig *u, int64_t *out) {
    if (u->len == 0u || u->len > 1u || u->w[0] > (uint64_t)INT64_MAX) {
        return MM_ERR_OVERFLOW;
    }
    *out = (int64_t)u->w[0];
    return MM_OK;
}

static int mm_ratsbig_from_sbig(const mm_sbig *num, const mm_sbig *den, mm_ratsbig *out) {
    if (den->sign == 0 || den->mag.len == 0u) return MM_BAD_ARGUMENT;
    if (num->sign == 0 || num->mag.len == 0u) {
        mm_sbig_zero(&out->num);
        mm_ubig_from_u64(&out->den, 1ULL);
        return MM_OK;
    }
    mm_ubig g = mm_ubig_gcd(num->mag, den->mag);
    mm_ubig qn, qd;
    int st = mm_ubig_divmod(&num->mag, &g, &qn, NULL);
    if (st != MM_OK) return st;
    st = mm_ubig_divmod(&den->mag, &g, &qd, NULL);
    if (st != MM_OK) return st;
    out->num = mm_sbig_from_ubig(&qn, num->sign * den->sign);
    out->den = qd;
    return MM_OK;
}

static int mm_ratsbig_add(const mm_ratsbig *a, const mm_ratsbig *b, mm_ratsbig *out) {
    mm_sbig bd = mm_sbig_from_ubig(&b->den, 1);
    mm_sbig ad = mm_sbig_from_ubig(&a->den, 1);
    mm_sbig t1, t2, n_sum, d_prod;
    int st = mm_sbig_mul(&a->num, &bd, &t1);
    if (st != MM_OK) return st;
    st = mm_sbig_mul(&b->num, &ad, &t2);
    if (st != MM_OK) return st;
    st = mm_sbig_add(&t1, &t2, &n_sum);
    if (st != MM_OK) return st;
    mm_ubig ud;
    st = mm_ubig_mul(&a->den, &b->den, &ud);
    if (st != MM_OK) return st;
    d_prod = mm_sbig_from_ubig(&ud, 1);
    return mm_ratsbig_from_sbig(&n_sum, &d_prod, out);
}

static int mm_ratsbig_sub(const mm_ratsbig *a, const mm_ratsbig *b, mm_ratsbig *out) {
    mm_ratsbig nb = *b;
    nb.num.sign = -nb.num.sign;
    return mm_ratsbig_add(a, &nb, out);
}

/* Compute exact signed 3x3 determinant in mm_sbig (strict C11: non-const 2D array parameter) */
static int det3x3_sbig(mm_sbig m[3][3], mm_sbig *out) {
    mm_sbig p0, p1, c0, c1, c2, t0, t1, t2, d01;
    int st;
    if ((st = mm_sbig_mul(&m[1][1], &m[2][2], &p0)) != MM_OK) return st;
    if ((st = mm_sbig_mul(&m[1][2], &m[2][1], &p1)) != MM_OK) return st;
    if ((st = mm_sbig_sub(&p0, &p1, &c0)) != MM_OK) return st;

    if ((st = mm_sbig_mul(&m[1][0], &m[2][2], &p0)) != MM_OK) return st;
    if ((st = mm_sbig_mul(&m[1][2], &m[2][0], &p1)) != MM_OK) return st;
    if ((st = mm_sbig_sub(&p0, &p1, &c1)) != MM_OK) return st;

    if ((st = mm_sbig_mul(&m[1][0], &m[2][1], &p0)) != MM_OK) return st;
    if ((st = mm_sbig_mul(&m[1][1], &m[2][0], &p1)) != MM_OK) return st;
    if ((st = mm_sbig_sub(&p0, &p1, &c2)) != MM_OK) return st;

    if ((st = mm_sbig_mul(&m[0][0], &c0, &t0)) != MM_OK) return st;
    if ((st = mm_sbig_mul(&m[0][1], &c1, &t1)) != MM_OK) return st;
    if ((st = mm_sbig_mul(&m[0][2], &c2, &t2)) != MM_OK) return st;

    if ((st = mm_sbig_sub(&t0, &t1, &d01)) != MM_OK) return st;
    return mm_sbig_add(&d01, &t2, out);
}

/* Pruned multi-limb transpose response R^T * z_vec (exact O(N log N) reverse slot-0 transform) */
static int transpose_incidence_response_sbig(
    const HyperplaneIncidenceSource *src,
    const mm_sbig *z_vec,
    mm_sbig *out_vec,
    uint64_t *io_ops
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t ops = 0u;
    int st = MM_OK;

    mm_sbig *active = (mm_sbig *)calloc((size_t)(2u * q) * 5u, sizeof(mm_sbig));
    uint8_t *present = (uint8_t *)calloc(2u * q, sizeof(uint8_t));
    if (!active || !present) {
        free(active); free(present);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t k = 0u; k < n; k++) {
        if (z_vec[k].sign != 0) {
            uint32_t a = src->coord_p[k];
            uint32_t t = src->coord_t[k];
            uint32_t slot = (5u - t) % 5u;
            st = mm_sbig_add(&active[a * 5u + slot], &z_vec[k], &active[a * 5u + slot]);
            if (st != MM_OK) { free(active); free(present); return st; }
            present[a] = 1u;
            ops++;
        }
    }

    if (d == 1u) {
        mm_sbig b0 = active[0];
        if (!present[1]) {
            for (uint32_t a = 0u; a < 5u; a++) out_vec[a] = b0;
        } else {
            for (uint32_t a = 0u; a < 5u; a++) {
                st = mm_sbig_add(&b0, &active[5u + ((5u - a) % 5u)], &out_vec[a]);
                if (st != MM_OK) { free(active); free(present); return st; }
                ops++;
            }
        }
        free(active); free(present);
        if (io_ops) *io_ops += ops;
        return MM_OK;
    }

    mm_sbig *sub_cur = (mm_sbig *)calloc((size_t)q * 5u, sizeof(mm_sbig));
    mm_sbig *sub_nxt = (mm_sbig *)calloc((size_t)q * 5u, sizeof(mm_sbig));
    mm_sbig *res0    = (mm_sbig *)calloc((size_t)q * 5u, sizeof(mm_sbig));
    mm_sbig *res1    = (mm_sbig *)calloc((size_t)q * 5u, sizeof(mm_sbig));
    uint8_t *p_cur   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_nxt   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res0  = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res1  = (uint8_t *)calloc(q, sizeof(uint8_t));

    if (!sub_cur || !sub_nxt || !res0 || !res1 || !p_cur || !p_nxt || !p_res0 || !p_res1) {
        free(active); free(present);
        free(sub_cur); free(sub_nxt); free(res0); free(res1);
        free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t half = 0u; half < 2u; half++) {
        uint32_t base_off = half * q;
        int only_slot0 = (half == 0u) ? 1 : 0;
        memcpy(sub_cur, active + (size_t)base_off * 5u, (size_t)q * 5u * sizeof(mm_sbig));
        memcpy(p_cur, present + base_off, (size_t)q * sizeof(uint8_t));

        uint32_t stride = 1u;
        for (uint32_t stg = 0u; stg < d - 1u; stg++) {
            int is_last = only_slot0 && (stg == d - 2u);
            memset(sub_nxt, 0, (size_t)q * 5u * sizeof(mm_sbig));
            memset(p_nxt, 0, (size_t)q * sizeof(uint8_t));

            for (uint32_t start = 0u; start < q; start += 5u * stride) {
                for (uint32_t off = 0u; off < stride; off++) {
                    uint32_t b = start + off;
                    uint8_t any_p = 0u;
                    for (uint32_t k = 0u; k < 5u; k++) {
                        if (p_cur[b + k * stride]) { any_p = 1u; break; }
                    }
                    if (!any_p) continue;

                    for (uint32_t a = 0u; a < 5u; a++) {
                        uint32_t dst_idx = b + a * stride;
                        p_nxt[dst_idx] = 1u;
                        if (is_last) {
                            mm_sbig acc;
                            mm_sbig_zero(&acc);
                            for (uint32_t k = 0u; k < 5u; k++) {
                                uint32_t bi = b + k * stride;
                                if (p_cur[bi]) {
                                    uint32_t sl = (25u - (k * a) % 5u) % 5u;
                                    st = mm_sbig_add(&acc, &sub_cur[bi * 5u + sl], &acc);
                                    if (st != MM_OK) goto cleanup_tr_sbig;
                                    ops++;
                                }
                            }
                            sub_nxt[dst_idx * 5u] = acc;
                        } else {
                            for (uint32_t t = 0u; t < 5u; t++) {
                                mm_sbig acc;
                                mm_sbig_zero(&acc);
                                for (uint32_t k = 0u; k < 5u; k++) {
                                    uint32_t bi = b + k * stride;
                                    if (p_cur[bi]) {
                                        uint32_t sl = (t + 25u - (k * a) % 5u) % 5u;
                                        st = mm_sbig_add(&acc, &sub_cur[bi * 5u + sl], &acc);
                                        if (st != MM_OK) goto cleanup_tr_sbig;
                                        ops++;
                                    }
                                }
                                sub_nxt[dst_idx * 5u + t] = acc;
                            }
                        }
                    }
                }
            }
            memcpy(sub_cur, sub_nxt, (size_t)q * 5u * sizeof(mm_sbig));
            memcpy(p_cur, p_nxt, (size_t)q * sizeof(uint8_t));
            stride *= 5u;
        }

        if (half == 0u) {
            memcpy(res0, sub_cur, (size_t)q * 5u * sizeof(mm_sbig));
            memcpy(p_res0, p_cur, (size_t)q * sizeof(uint8_t));
        } else {
            memcpy(res1, sub_cur, (size_t)q * 5u * sizeof(mm_sbig));
            memcpy(p_res1, p_cur, (size_t)q * sizeof(uint8_t));
        }
    }

    for (uint32_t off = 0u; off < q; off++) {
        for (uint32_t a = 0u; a < 5u; a++) {
            uint32_t idx = off + a * q;
            mm_sbig z0;
            mm_sbig_zero(&z0);
            const mm_sbig *v0 = p_res0[off] ? &res0[off * 5u] : &z0;
            const mm_sbig *v1 = p_res1[off] ? &res1[off * 5u + ((5u - a) % 5u)] : &z0;
            st = mm_sbig_add(v0, v1, &out_vec[idx]);
            if (st != MM_OK) goto cleanup_tr_sbig;
            ops++;
        }
    }

cleanup_tr_sbig:
    free(active); free(present);
    free(sub_cur); free(sub_nxt); free(res0); free(res1);
    free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
    if (st == MM_OK && io_ops) *io_ops += ops;
    return st;
}

MM_API int solve_incidence_4x4_lines_c11(
    const HyperplaneIncidenceSource *src,
    const uint32_t *row_labels,
    const uint32_t *col_labels,
    const int64_t *col_gains,
    const int64_t *row_taps,
    const int64_t *rhs_num,
    const int64_t *rhs_den,
    int64_t *out_x_num,
    int64_t *out_x_den,
    mm_int_counters *counters
) {
    if (!src || !row_taps || !rhs_num || !out_x_num || !out_x_den) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t n = src->n;
    uint32_t d = src->dimension;
    uint32_t q = src->q;
    uint32_t mu = src->mu;
    uint32_t num_reps = src->num_reps;

    uint32_t   *label_to_row = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint8_t    *seen_row     = (uint8_t *)calloc(n, sizeof(uint8_t));
    uint8_t    *seen_col     = (uint8_t *)calloc(n, sizeof(uint8_t));
    mm_ratsbig *w_rat        = (mm_ratsbig *)calloc(n, sizeof(mm_ratsbig));
    mm_sbig    *w_sbig       = (mm_sbig *)calloc(n, sizeof(mm_sbig));
    mm_sbig    *s_sbig       = (mm_sbig *)calloc(n, sizeof(mm_sbig));

    if (!label_to_row || !seen_row || !seen_col || !w_rat || !w_sbig || !s_sbig) {
        free(label_to_row); free(seen_row); free(seen_col);
        free(w_rat); free(w_sbig); free(s_sbig);
        return MM_ALLOCATION_FAILED;
    }

    int st = MM_OK;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t rl = row_labels ? row_labels[i] : i;
        uint32_t cl = col_labels ? col_labels[i] : i;
        int64_t  cg = col_gains  ? col_gains[i]  : 1;
        int64_t  rd = rhs_den    ? rhs_den[i]    : 1;
        if (rl >= n || cl >= n || seen_row[rl] || seen_col[cl] || cg == 0 || rd <= 0) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_solve;
        }
        seen_row[rl] = 1u;
        seen_col[cl] = 1u;
        label_to_row[rl] = i;
    }

    /* 1. Origin row determines T = sum_j v_j x_j */
    uint32_t i_origin = label_to_row[0];
    int64_t h00 = row_taps[(size_t)i_origin * 5u + 0u];
    if (h00 == 0) {
        st = MM_BAD_ARGUMENT;
        goto cleanup_solve;
    }
    mm_ratsbig total_T;
    {
        mm_sbig t_num = mm_sbig_from_i64(rhs_num[i_origin]);
        mm_sbig rd0   = mm_sbig_from_i64(rhs_den ? rhs_den[i_origin] : 1);
        mm_sbig sh00  = mm_sbig_from_i64(h00);
        mm_sbig t_den;
        st = mm_sbig_mul(&rd0, &sh00, &t_den);
        if (st != MM_OK) goto cleanup_solve;
        st = mm_ratsbig_from_sbig(&t_num, &t_den, &total_T);
        if (st != MM_OK) goto cleanup_solve;
    }

    mm_sbig_zero(&w_rat[0].num);
    mm_ubig_from_u64(&w_rat[0].den, 1ULL);

    uint64_t muls = 0u, adds = 0u, divs = 1u; /* 1 division for T = y_0 / h_{0,0} */
    uint8_t a_dig[16], ka_dig[16];

    /* 2. Decoupled 4x4 projective-line solves across all (N - 1) / 4 lines */
    for (uint32_t r = 0u; r < num_reps; r++) {
        uint32_t a_rep = src->reps[r];
        decode_base5_u32(a_rep, d, a_dig);
        uint32_t line_rows[4];
        for (uint32_t k = 1u; k <= 4u; k++) {
            for (uint32_t s = 0u; s < d; s++) {
                ka_dig[s] = (uint8_t)(((uint32_t)a_dig[s] * k) % 5u);
            }
            line_rows[k - 1u] = label_to_row[encode_base5_u32(ka_dig, d)];
        }

        mm_sbig m4[4][4];
        for (uint32_t k = 1u; k <= 4u; k++) {
            uint32_t ik = line_rows[k - 1u];
            mm_sbig h_k0 = mm_sbig_from_i64(row_taps[(size_t)ik * 5u + 0u]);
            for (uint32_t t = 1u; t <= 4u; t++) {
                uint32_t slot = (k * t) % 5u;
                mm_sbig h_kt = mm_sbig_from_i64(row_taps[(size_t)ik * 5u + slot]);
                st = mm_sbig_sub(&h_kt, &h_k0, &m4[k - 1u][t - 1u]);
                if (st != MM_OK) goto cleanup_solve;
            }
        }
        adds += 16u;

        mm_sbig cof[4][4];
        for (uint32_t rr = 0u; rr < 4u; rr++) {
            for (uint32_t cc = 0u; cc < 4u; cc++) {
                mm_sbig sub3[3][3];
                uint32_t sr = 0u;
                for (uint32_t ir = 0u; ir < 4u; ir++) {
                    if (ir == rr) continue;
                    uint32_t sc = 0u;
                    for (uint32_t ic = 0u; ic < 4u; ic++) {
                        if (ic == cc) continue;
                        sub3[sr][sc++] = m4[ir][ic];
                    }
                    sr++;
                }
                mm_sbig d3;
                st = det3x3_sbig(sub3, &d3);
                if (st != MM_OK) goto cleanup_solve;
                cof[rr][cc] = (((rr + cc) & 1u) != 0u) ? mm_sbig_neg(&d3) : d3;
            }
        }

        mm_sbig det4;
        mm_sbig_zero(&det4);
        for (uint32_t cc = 0u; cc < 4u; cc++) {
            mm_sbig term;
            st = mm_sbig_mul(&m4[0][cc], &cof[0][cc], &term);
            if (st != MM_OK) goto cleanup_solve;
            st = mm_sbig_add(&det4, &term, &det4);
            if (st != MM_OK) goto cleanup_solve;
        }
        if (det4.sign == 0) {
            st = MM_BAD_ARGUMENT; /* Singular local 4x4 line readout */
            goto cleanup_solve;
        }

        mm_ratsbig b_line[4];
        mm_ubig d_line;
        mm_ubig_from_u64(&d_line, 1ULL);
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t ik = line_rows[k];
            mm_ratsbig y_ik;
            mm_sbig yn = mm_sbig_from_i64(rhs_num[ik]);
            mm_sbig yd = mm_sbig_from_i64(rhs_den ? rhs_den[ik] : 1);
            st = mm_ratsbig_from_sbig(&yn, &yd, &y_ik);
            if (st != MM_OK) goto cleanup_solve;

            mm_ratsbig hk0_T;
            mm_sbig hk0 = mm_sbig_from_i64(row_taps[(size_t)ik * 5u + 0u]);
            mm_sbig hkn;
            st = mm_sbig_mul(&hk0, &total_T.num, &hkn);
            if (st != MM_OK) goto cleanup_solve;
            mm_sbig tden_s = mm_sbig_from_ubig(&total_T.den, 1);
            st = mm_ratsbig_from_sbig(&hkn, &tden_s, &hk0_T);
            if (st != MM_OK) goto cleanup_solve;

            st = mm_ratsbig_sub(&y_ik, &hk0_T, &b_line[k]);
            if (st != MM_OK) goto cleanup_solve;
            st = mm_ubig_lcm(&d_line, &b_line[k].den, &d_line);
            if (st != MM_OK) goto cleanup_solve;
        }
        muls += 4u;
        adds += 4u;

        mm_sbig b_scaled[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            mm_ubig mult_u;
            st = mm_ubig_divmod(&d_line, &b_line[k].den, &mult_u, NULL);
            if (st != MM_OK) goto cleanup_solve;
            mm_sbig mult_s = mm_sbig_from_ubig(&mult_u, 1);
            st = mm_sbig_mul(&b_line[k].num, &mult_s, &b_scaled[k]);
            if (st != MM_OK) goto cleanup_solve;
        }

        mm_sbig d_line_s = mm_sbig_from_ubig(&d_line, 1);
        mm_sbig det_times_d;
        st = mm_sbig_mul(&det4, &d_line_s, &det_times_d);
        if (st != MM_OK) goto cleanup_solve;

        mm_ratsbig h_nz[4];
        for (uint32_t t = 0u; t < 4u; t++) {
            mm_sbig acc_num;
            mm_sbig_zero(&acc_num);
            for (uint32_t k = 0u; k < 4u; k++) {
                mm_sbig prod;
                st = mm_sbig_mul(&cof[k][t], &b_scaled[k], &prod);
                if (st != MM_OK) goto cleanup_solve;
                st = mm_sbig_add(&acc_num, &prod, &acc_num);
                if (st != MM_OK) goto cleanup_solve;
            }
            st = mm_ratsbig_from_sbig(&acc_num, &det_times_d, &h_nz[t]);
            if (st != MM_OK) goto cleanup_solve;
        }
        mm_ratsbig sum_hnz = h_nz[0];
        for (uint32_t t = 1u; t < 4u; t++) {
            st = mm_ratsbig_add(&sum_hnz, &h_nz[t], &sum_hnz);
            if (st != MM_OK) goto cleanup_solve;
        }
        /* Charge actual executed 4x4 cofactor/adjugate operations:
         *   16 x det3x3 (144 muls, 80 adds) + det4 (4 muls, 3 adds) + adj*b (16 muls, 12 adds) + 4 divs */
        muls += 164u;
        adds += 95u;
        divs += 4u;

        mm_ratsbig h0;
        st = mm_ratsbig_sub(&total_T, &sum_hnz, &h0);
        if (st != MM_OK) goto cleanup_solve;
        adds += 4u; /* 3 adds for sum_hnz + 1 sub for total_T - sum_hnz */

        st = mm_ratsbig_add(&w_rat[0], &h0, &w_rat[0]);
        if (st != MM_OK) goto cleanup_solve;
        if (r > 0u) adds += 1u;

        for (uint32_t t = 0u; t < 4u; t++) {
            st = mm_ratsbig_sub(&h_nz[t], &h0, &w_rat[1u + 4u * r + t]);
            if (st != MM_OK) goto cleanup_solve;
        }
        adds += 4u;
    }

    /* 3. Scale W_rat and T over common denominator D_all and run ONE slot-0 backprojection */
    mm_ubig d_all = total_T.den;
    for (uint32_t k = 0u; k < n; k++) {
        st = mm_ubig_lcm(&d_all, &w_rat[k].den, &d_all);
        if (st != MM_OK) goto cleanup_solve;
    }
    for (uint32_t k = 0u; k < n; k++) {
        mm_ubig mult_u;
        st = mm_ubig_divmod(&d_all, &w_rat[k].den, &mult_u, NULL);
        if (st != MM_OK) goto cleanup_solve;
        mm_sbig mult_s = mm_sbig_from_ubig(&mult_u, 1);
        st = mm_sbig_mul(&w_rat[k].num, &mult_s, &w_sbig[k]);
        if (st != MM_OK) goto cleanup_solve;
    }

    uint64_t rev_ops = 0u;
    st = transpose_incidence_response_sbig(src, w_sbig, s_sbig, &rev_ops);
    if (st != MM_OK) goto cleanup_solve;
    adds += rev_ops;

    mm_ubig t_mult_u;
    st = mm_ubig_divmod(&d_all, &total_T.den, &t_mult_u, NULL);
    if (st != MM_OK) goto cleanup_solve;
    mm_sbig t_mult_s = mm_sbig_from_ubig(&t_mult_u, 1);
    mm_sbig t_scaled;
    st = mm_sbig_mul(&total_T.num, &t_mult_s, &t_scaled);
    if (st != MM_OK) goto cleanup_solve;
    mm_sbig mu_s = mm_sbig_from_i64((int64_t)mu);
    mm_sbig mu_t_scaled;
    st = mm_sbig_mul(&mu_s, &t_scaled, &mu_t_scaled);
    if (st != MM_OK) goto cleanup_solve;
    if (mu > 1u) muls += 1u;

    mm_sbig q_s = mm_sbig_from_i64((int64_t)q);
    mm_sbig d_all_s = mm_sbig_from_ubig(&d_all, 1);

    for (uint32_t j = 0u; j < n; j++) {
        uint32_t qj = col_labels ? col_labels[j] : j;
        int64_t  vj = col_gains  ? col_gains[j]  : 1;
        mm_sbig num_j;
        st = mm_sbig_sub(&s_sbig[qj], &mu_t_scaled, &num_j);
        if (st != MM_OK) goto cleanup_solve;
        if (mu > 0u) adds += 1u;

        mm_sbig vj_s = mm_sbig_from_i64(vj);
        mm_sbig q_vj, den_j;
        st = mm_sbig_mul(&q_s, &vj_s, &q_vj);
        if (st != MM_OK) goto cleanup_solve;
        if (vj != 1 && vj != -1 && q > 1u) muls += 1u;
        st = mm_sbig_mul(&q_vj, &d_all_s, &den_j);
        if (st != MM_OK) goto cleanup_solve;
        if (q > 1u || vj != 1) divs += 1u;

        mm_ratsbig xj;
        st = mm_ratsbig_from_sbig(&num_j, &den_j, &xj);
        if (st != MM_OK) goto cleanup_solve;
        if (mm_sbig_to_i64_checked(&xj.num, &out_x_num[j]) != MM_OK ||
            mm_ubig_to_pos_i64_checked(&xj.den, &out_x_den[j]) != MM_OK) {
            st = MM_ERR_OVERFLOW;
            goto cleanup_solve;
        }
    }

    if (counters) {
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

cleanup_solve:
    free(label_to_row);
    free(seen_row);
    free(seen_col);
    free(w_rat);
    free(w_sbig);
    free(s_sbig);
    return st;
}

/* ---------- Track 1.5: Blind 4-Term Hybrid Incidence-Additive Engine ---------- */

struct BlindHybridDecomposition {
    const HyperplaneIncidenceSource *src;
    uint32_t  m_rows;
    uint32_t  n_cols;
    int       has_u;
    int       has_v;
    int       has_incidence;
    int       all_params_fit_i64;
    uint32_t  max_row_bound_bits;
    uint32_t  u_nnz;
    uint32_t  u_unique_count;
    uint32_t *u_first_row;    /* [m_rows] first row index sharing |u_vec[i]| */
    int8_t   *u_rel_sign;     /* [m_rows] +1 if u_vec[i] == u_vec[first], -1 if negated */
    uint32_t  v_nnz;
    int64_t  *u_vec;          /* [m_rows] */
    int64_t  *v_vec;          /* [n_cols] */
    int64_t   c_denom;        /* 1 for integer C; >1 only on fractional pure-incidence plan */
    uint32_t *c_row_ptr;      /* [m_rows + 1] */
    uint32_t *c_col_idx;      /* [c_nnz] */
    int64_t  *c_values;       /* [c_nnz] */
    mm_i128  *c_values_128;   /* [c_nnz] */
    uint32_t  c_nnz;
    uint32_t *e_row_ptr;      /* [m_rows + 1] */
    uint32_t *e_col_idx;      /* [e_nnz] */
    int64_t  *e_values;       /* [e_nnz] */
    uint32_t  e_nnz;
    mm_hybrid_info info;
};

static int mode_better_i64(int64_t cand_val, uint32_t cand_cnt, int64_t best_val, uint32_t best_cnt) {
    if (cand_cnt != best_cnt) return (cand_cnt > best_cnt) ? 1 : 0;
    uint64_t ca = mm_abs_i64(cand_val);
    uint64_t ba = mm_abs_i64(best_val);
    if (ca != ba) return (ca < ba) ? 1 : 0;
    return (cand_val < best_val) ? 1 : 0;
}

/* [DEPRECATED FIXED-CAP HASH TABLE REPLACED]: Previous static 2048-slot mode_hash_table and
 * 512-slot fibre5_hash_table rejected q >= 512 / N >= 2048 with MM_BAD_ARGUMENT. Replaced with
 * single-slab dynamically sized power-of-two tables (>= 4 * max(m, n, q_d)) supporting arbitrary
 * matrix orders while freeing cleanly in a single free() call. */
static uint32_t mm_next_pow2_u32(uint32_t min_cap) {
    uint32_t cap = 64u;
    while (cap < min_cap) {
        if (cap > (1u << 30)) return (1u << 30);
        cap <<= 1;
    }
    return cap;
}

typedef struct mode_hash_table {
    uint32_t  cap;
    uint32_t  mask;
    uint32_t  cur_gen;
    uint32_t  pad_u32;
    int64_t  *keys;
    uint32_t *cnts;
    uint32_t *stmp;
} mode_hash_table;

static mode_hash_table *mode_ht_create(uint32_t min_items) {
    uint64_t req64 = (uint64_t)min_items * 4ULL;
    if (req64 < 2048ULL) req64 = 2048ULL;
    if (req64 > (1ULL << 28)) return NULL;
    uint32_t cap = mm_next_pow2_u32((uint32_t)req64);
    size_t bytes = sizeof(mode_hash_table)
                 + (size_t)cap * sizeof(int64_t)
                 + 2u * (size_t)cap * sizeof(uint32_t);
    uint8_t *raw = (uint8_t *)malloc(bytes);
    if (!raw) return NULL;
    mode_hash_table *ht = (mode_hash_table *)raw;
    ht->cap = cap;
    ht->mask = cap - 1u;
    ht->cur_gen = 0u;
    ht->pad_u32 = 0u;
    ht->keys = (int64_t *)(raw + sizeof(mode_hash_table));
    ht->cnts = (uint32_t *)(ht->keys + cap);
    ht->stmp = ht->cnts + cap;
    memset(ht->stmp, 0, (size_t)cap * sizeof(uint32_t));
    return ht;
}

static uint32_t hash_i64_raw(int64_t v) {
    uint64_t x = (uint64_t)v;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static void mode_ht_eval_array(
    mode_hash_table *ht,
    const int64_t *arr,
    uint32_t len,
    int64_t *out_val,
    uint32_t *out_cnt,
    uint64_t *io_ops
) {
    uint32_t mask = ht->mask;
    uint32_t gen = ++(ht->cur_gen);
    if (gen == 0u) {
        memset(ht->stmp, 0, (size_t)ht->cap * sizeof(uint32_t));
        gen = ++(ht->cur_gen);
    }
    int64_t best_v = arr[0];
    uint32_t best_c = 0u;
    uint64_t ops = 0u;
    for (uint32_t i = 0u; i < len; i++) {
        int64_t v = arr[i];
        uint32_t s = hash_i64_raw(v) & mask;
        ops++;
        while (ht->stmp[s] == gen && ht->keys[s] != v) {
            s = (s + 1u) & mask;
            ops++;
        }
        uint32_t c;
        if (ht->stmp[s] != gen) {
            ht->stmp[s] = gen;
            ht->keys[s] = v;
            ht->cnts[s] = 1u;
            c = 1u;
        } else {
            c = ++(ht->cnts[s]);
        }
        if (mode_better_i64(v, c, best_v, best_c)) {
            best_v = v;
            best_c = c;
        }
    }
    *out_val = best_v;
    *out_cnt = best_c;
    if (io_ops) *io_ops += ops;
}

typedef struct fibre5_hash_table {
    uint32_t  cap;
    uint32_t  mask;
    uint32_t  cur_gen;
    uint32_t  pad_u32;
    int64_t  *keys[5];
    uint32_t *cnts[5];
    uint32_t *stmp[5];
} fibre5_hash_table;

static fibre5_hash_table *fibre5_ht_create(uint32_t q_slice) {
    uint64_t req64 = (uint64_t)q_slice * 4ULL;
    if (req64 < 512ULL) req64 = 512ULL;
    if (req64 > (1ULL << 27)) return NULL;
    uint32_t cap = mm_next_pow2_u32((uint32_t)req64);
    size_t bytes = sizeof(fibre5_hash_table)
                 + 5u * (size_t)cap * sizeof(int64_t)
                 + 10u * (size_t)cap * sizeof(uint32_t);
    uint8_t *raw = (uint8_t *)malloc(bytes);
    if (!raw) return NULL;
    fibre5_hash_table *fht = (fibre5_hash_table *)raw;
    fht->cap = cap;
    fht->mask = cap - 1u;
    fht->cur_gen = 0u;
    fht->pad_u32 = 0u;
    int64_t  *k_base = (int64_t *)(raw + sizeof(fibre5_hash_table));
    uint32_t *c_base = (uint32_t *)(k_base + 5u * (size_t)cap);
    uint32_t *s_base = c_base + 5u * (size_t)cap;
    memset(s_base, 0, 5u * (size_t)cap * sizeof(uint32_t));
    for (uint32_t t = 0u; t < 5u; t++) {
        fht->keys[t] = k_base + (size_t)t * cap;
        fht->cnts[t] = c_base + (size_t)t * cap;
        fht->stmp[t] = s_base + (size_t)t * cap;
    }
    return fht;
}

static int64_t round_div_ties_to_even_i128(mm_i128 num, int64_t den) {
    if (den <= 1) {
        int64_t v = 0;
        if (mm_i128_to_i64_checked(num, &v) == MM_OK) return v;
        return 0;
    }
    int neg = mm_i128_is_neg(num);
    mm_i128 mag = neg ? mm_i128_neg(num) : num;
    mm_i128 q = mm_i128_zero();
    int64_t r = 0;
    mm_i128_divmod_pos_i64(mag, den, &q, &r);
    uint64_t twice_r = (uint64_t)r * 2ULL;
    uint64_t ud = (uint64_t)den;
    uint64_t q_lo = 0ULL, q_hi = 0ULL;
    mm_i128_tc_limbs(q, &q_lo, &q_hi);
    if (twice_r > ud || (twice_r == ud && (q_lo & 1ULL) != 0ULL)) {
        q = mm_i128_add(q, mm_i128_from_i64(1));
    }
    if (neg) q = mm_i128_neg(q);
    int64_t out = 0;
    if (mm_i128_to_i64_checked(q, &out) == MM_OK) return out;
    return 0;
}

/* Count distinct nonzero |u_i| magnitudes and populate first-row reference table */
static uint32_t build_u_dedup_table(
    const int64_t *u_vec,
    uint32_t m_rows,
    uint32_t *out_first_row,
    int8_t *out_rel_sign,
    mode_hash_table *ht,
    uint64_t *io_ops
) {
    uint32_t mask = ht->mask;
    uint32_t gen = ++(ht->cur_gen);
    if (gen == 0u) {
        memset(ht->stmp, 0, (size_t)ht->cap * sizeof(uint32_t));
        gen = ++(ht->cur_gen);
    }
    uint32_t unique_cnt = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        int64_t ui = u_vec[i];
        if (ui == 0) {
            if (out_first_row) out_first_row[i] = i;
            if (out_rel_sign) out_rel_sign[i] = 0;
            continue;
        }
        uint64_t mag = mm_abs_i64(ui);
        int64_t key = (ui == INT64_MIN) ? INT64_MIN : (int64_t)mag;
        uint32_t s = hash_i64_raw(key) & mask;
        if (io_ops) (*io_ops)++;
        while (ht->stmp[s] == gen && ht->keys[s] != key) {
            s = (s + 1u) & mask;
            if (io_ops) (*io_ops)++;
        }
        if (ht->stmp[s] != gen) {
            ht->stmp[s] = gen;
            ht->keys[s] = key;
            ht->cnts[s] = i; /* store first row index */
            unique_cnt++;
            if (out_first_row) out_first_row[i] = i;
            if (out_rel_sign) out_rel_sign[i] = 1;
        } else {
            uint32_t ref_i = ht->cnts[s];
            if (out_first_row) out_first_row[i] = ref_i;
            if (out_rel_sign) out_rel_sign[i] = (ui == u_vec[ref_i]) ? 1 : -1;
        }
    }
    return unique_cnt;
}

typedef struct hybrid_candidate {
    int       valid;
    uint32_t  kind;
    uint32_t  u_nnz;
    uint32_t  u_unique;
    uint32_t  v_nnz;
    uint32_t  c_nnz;
    uint32_t  e_nnz;
    int64_t   c_denom;
    int64_t  *u_vec;
    int64_t  *v_vec;
    uint32_t *c_rptr;
    uint32_t *c_cidx;
    mm_i128  *c_vals_128;
    uint32_t *e_rptr;
    uint32_t *e_cidx;
    int64_t  *e_vals;
    uint64_t  eval_muls;
    uint64_t  eval_total_ops;
} hybrid_candidate;

static void free_hybrid_candidate(hybrid_candidate *cand) {
    if (!cand) return;
    free(cand->u_vec);
    free(cand->v_vec);
    free(cand->c_rptr);
    free(cand->c_cidx);
    free(cand->c_vals_128);
    free(cand->e_rptr);
    free(cand->e_cidx);
    free(cand->e_vals);
    memset(cand, 0, sizeof(*cand));
}

static void score_hybrid_candidate(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    uint32_t n_cols,
    hybrid_candidate *cand,
    mode_hash_table *ht,
    uint64_t *io_ops
) {
    uint64_t P = n_cols;
    uint32_t u_nnz = 0u, v_nnz = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) if (cand->u_vec[i] != 0) u_nnz++;
    for (uint32_t j = 0u; j < n_cols; j++) if (cand->v_vec[j] != 0) v_nnz++;
    uint32_t u_uniq = build_u_dedup_table(cand->u_vec, m_rows, NULL, NULL, ht, io_ops);

    cand->u_nnz = u_nnz;
    cand->u_unique = u_uniq;
    cand->v_nnz = v_nnz;

    int has_inc = (cand->c_nnz > 0u) ? 1 : 0;
    int has_u   = (u_nnz > 0u) ? 1 : 0;
    int has_v   = (v_nnz > 0u) ? 1 : 0;

    uint64_t muls = 0u;
    uint64_t adds = 0u;
    uint64_t divs = 0u;

    if (has_inc) {
        adds += src->response_adds_per_vec * P;
    }
    if (has_u) {
        if (!has_inc) {
            adds += (uint64_t)(n_cols - 1u) * P;
        }
        muls += (uint64_t)u_uniq * P;
    }
    if (has_v) {
        muls += (uint64_t)v_nnz * P;
        if (v_nnz > 1u) adds += (uint64_t)(v_nnz - 1u) * P;
        adds += (uint64_t)u_nnz * P;
    }
    if (has_inc) {
        uint64_t active_c_rows = 0u;
        uint64_t c_row_adds = 0u;
        for (uint32_t i = 0u; i < m_rows; i++) {
            uint32_t k_i = cand->c_rptr[i + 1u] - cand->c_rptr[i];
            if (k_i == 0u) continue;
            active_c_rows++;
            int row_prior = (cand->u_vec[i] != 0) || has_v;
            c_row_adds += (uint64_t)(row_prior ? k_i : (k_i - 1u)) * P;
        }
        muls += (uint64_t)cand->c_nnz * P;
        adds += c_row_adds;
        if (cand->c_denom != 1) {
            divs += active_c_rows * P;
        }
    }
    if (cand->e_nnz > 0u) {
        uint64_t e_row_adds = 0u;
        for (uint32_t i = 0u; i < m_rows; i++) {
            uint32_t k_i = cand->e_rptr[i + 1u] - cand->e_rptr[i];
            if (k_i == 0u) continue;
            int row_prior = (cand->u_vec[i] != 0) || has_v || (cand->c_rptr[i + 1u] > cand->c_rptr[i]);
            e_row_adds += (uint64_t)(row_prior ? k_i : (k_i - 1u)) * P;
        }
        muls += (uint64_t)cand->e_nnz * P;
        adds += e_row_adds;
    }

    cand->eval_muls = muls;
    cand->eval_total_ops = muls + adds + divs;
}

static int candidate_is_better(const hybrid_candidate *a, const hybrid_candidate *b) {
    if (!a->valid) return 0;
    if (!b->valid) return 1;
    if (a->eval_muls != b->eval_muls) return (a->eval_muls < b->eval_muls) ? 1 : 0;
    if (a->eval_total_ops != b->eval_total_ops) return (a->eval_total_ops < b->eval_total_ops) ? 1 : 0;
    uint64_t pa = (uint64_t)a->u_nnz + a->v_nnz + a->c_nnz + a->e_nnz;
    uint64_t pb = (uint64_t)b->u_nnz + b->v_nnz + b->c_nnz + b->e_nnz;
    return (pa < pb) ? 1 : 0;
}

/* Build greedy slice-mode + row baseline + per-row residual incidence folded candidate
 * on residual matrix `a_minus_v` (given `v_in`), followed by spatial column-mode
 * baseline polish and selective affected-row re-peel when `v_in != NULL`.
 *
 * `peel_and_fold_single_row` returns:
 *   MM_OK (0)            on clean completion,
 *   -1                   if intermediate int64_t overflow occurs (caller abandons/skips),
 *   MM_ALLOCATION_FAILED on heap exhaustion. */
static int peel_and_fold_single_row(
    const HyperplaneIncidenceSource *src,
    uint32_t max_directions_per_row,
    mode_hash_table *mht,
    fibre5_hash_table *fht,
    int64_t *row_work,
    int64_t *taps_dense_row,
    int64_t *out_ui,
    mm_i128 *d_res_row,
    uint64_t *io_res_transform_ops,
    uint64_t *io_peel_ops
) {
    uint32_t n = src->n;
    int64_t q = (int64_t)src->q;
    uint32_t num_reps = src->num_reps;

    memset(taps_dense_row, 0, (size_t)n * sizeof(int64_t));
    *out_ui = 0;

    for (uint32_t iter = 0u; iter < max_directions_per_row; iter++) {
        int64_t base_val = 0;
        uint32_t base_cnt = 0u;
        mode_ht_eval_array(mht, row_work, n, &base_val, &base_cnt, io_peel_ops);
        if (base_cnt == n) break;

        int32_t best_rep = -1;
        int32_t best_gain = 0;
        int64_t best_taps[4] = {0, 0, 0, 0};

        for (uint32_t r = 0u; r < num_reps; r++) {
            const uint8_t * __restrict prow = src->pair_table + (size_t)r * n;
            uint32_t fmask = fht->mask;
            uint32_t gen = ++(fht->cur_gen);
            if (gen == 0u) {
                memset(fht->stmp[0], 0, 5u * (size_t)fht->cap * sizeof(uint32_t));
                gen = ++(fht->cur_gen);
            }
            int64_t f_modes[5] = {0, 0, 0, 0, 0};
            uint32_t f_cnts[5] = {0u, 0u, 0u, 0u, 0u};

            for (uint32_t j = 0u; j < n; j++) {
                uint32_t t = prow[j];
                int64_t v = row_work[j];
                uint32_t s = hash_i64_raw(v) & fmask;
                (*io_peel_ops)++;
                while (fht->stmp[t][s] == gen && fht->keys[t][s] != v) {
                    s = (s + 1u) & fmask;
                    (*io_peel_ops)++;
                }
                uint32_t c;
                if (fht->stmp[t][s] != gen) {
                    fht->stmp[t][s] = gen;
                    fht->keys[t][s] = v;
                    fht->cnts[t][s] = 1u;
                    c = 1u;
                } else {
                    c = ++(fht->cnts[t][s]);
                }
                if (mode_better_i64(v, c, f_modes[t], f_cnts[t])) {
                    f_modes[t] = v;
                    f_cnts[t] = c;
                }
            }

            int64_t m0 = f_modes[0];
            int64_t cand[4] = {0, 0, 0, 0};
            if (mm_checked_sub_i64(f_modes[1], m0, &cand[0]) != MM_OK ||
                mm_checked_sub_i64(f_modes[2], m0, &cand[1]) != MM_OK ||
                mm_checked_sub_i64(f_modes[3], m0, &cand[2]) != MM_OK ||
                mm_checked_sub_i64(f_modes[4], m0, &cand[3]) != MM_OK) {
                return -1;
            }
            *io_peel_ops += 4u;
            int32_t nz_taps = 0;
            for (uint32_t t = 0u; t < 4u; t++) {
                if (cand[t] != 0) nz_taps++;
            }
            if (nz_taps == 0) continue;

            int32_t after_matches = (int32_t)(f_cnts[0] + f_cnts[1] + f_cnts[2] + f_cnts[3] + f_cnts[4]);
            int32_t net_comp = (after_matches - (int32_t)base_cnt) - nz_taps;
            *io_peel_ops += 6u;
            if (net_comp > best_gain) {
                best_gain = net_comp;
                best_rep = (int32_t)r;
                best_taps[0] = cand[0];
                best_taps[1] = cand[1];
                best_taps[2] = cand[2];
                best_taps[3] = cand[3];
            }
        }

        if (best_rep < 0) break;

        uint32_t r_win = (uint32_t)best_rep;
        const uint8_t * __restrict prow = src->pair_table + (size_t)r_win * n;
        for (uint32_t t = 1u; t <= 4u; t++) {
            int64_t ct = best_taps[t - 1u];
            if (ct != 0) {
                uint32_t tap_idx = 1u + 4u * r_win + (t - 1u);
                if (mm_checked_add_i64(taps_dense_row[tap_idx], ct, &taps_dense_row[tap_idx]) != MM_OK) {
                    return -1;
                }
                (*io_peel_ops)++;
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t t = prow[j];
            if (t > 0u) {
                if (mm_checked_sub_i64(row_work[j], best_taps[t - 1u], &row_work[j]) != MM_OK) {
                    return -1;
                }
                (*io_peel_ops)++;
            }
        }
    }

    /* Extract row baseline u_i */
    int64_t ui = 0;
    uint32_t ui_cnt = 0u;
    mode_ht_eval_array(mht, row_work, n, &ui, &ui_cnt, io_peel_ops);
    if (ui != 0 && ui_cnt >= 2u) {
        *out_ui = ui;
        for (uint32_t j = 0u; j < n; j++) {
            if (mm_checked_sub_i64(row_work[j], ui, &row_work[j]) != MM_OK) {
                return -1;
            }
        }
        *io_peel_ops += n;
    }

    /* Per-Row Residual Incidence Check: fold congested multi-direction incidence rows */
    uint32_t rem_nnz = 0u;
    for (uint32_t j = 0u; j < n; j++) {
        if (row_work[j] != 0) rem_nnz++;
    }
    if (rem_nnz > 0u) {
        mm_int_counters r_cnt = {0u, 0u, 0u, 0u};
        int st_r = compile_incidence_numerators_i128(src, 1u, row_work, d_res_row, &r_cnt);
        if (st_r != MM_OK) {
            return st_r;
        }
        *io_res_transform_ops += r_cnt.total_scalar_ops;

        int divisible = 1;
        for (uint32_t k = 0u; k < n; k++) {
            int64_t rem_k = 0;
            mm_i128_divmod_pos_i64(d_res_row[k], q, NULL, &rem_k);
            (*io_res_transform_ops)++;
            if (rem_k != 0) {
                divisible = 0;
                break;
            }
        }

        if (divisible) {
            mm_i128 q0_128 = mm_i128_zero();
            mm_i128_divmod_pos_i64(d_res_row[0], q, &q0_128, NULL);
            int64_t c0 = 0;
            int64_t new_ui = 0;
            int fits = (mm_i128_to_i64_checked(q0_128, &c0) == MM_OK) &&
                       (mm_checked_add_i64(*out_ui, c0, &new_ui) == MM_OK);
            uint32_t old_taps_nnz = 0u;
            uint32_t new_taps_nnz = 0u;
            for (uint32_t k = 1u; k < n && fits; k++) {
                if (taps_dense_row[k] != 0) old_taps_nnz++;
                mm_i128 qk_128 = mm_i128_zero();
                mm_i128_divmod_pos_i64(d_res_row[k], q, &qk_128, NULL);
                int64_t ck = 0;
                int64_t merged_ck = 0;
                if (mm_i128_to_i64_checked(qk_128, &ck) != MM_OK ||
                    mm_checked_add_i64(taps_dense_row[k], ck, &merged_ck) != MM_OK) {
                    fits = 0;
                    break;
                }
                if (merged_ck != 0) new_taps_nnz++;
            }
            *io_res_transform_ops += n;
            if (fits) {
                uint32_t cost_before = (*out_ui != 0 ? 1u : 0u) + old_taps_nnz + rem_nnz;
                uint32_t cost_after  = (new_ui != 0 ? 1u : 0u) + new_taps_nnz;
                if (cost_after < cost_before) {
                    *out_ui = new_ui;
                    for (uint32_t k = 1u; k < n; k++) {
                        mm_i128 qk_128 = mm_i128_zero();
                        mm_i128_divmod_pos_i64(d_res_row[k], q, &qk_128, NULL);
                        int64_t ck = 0;
                        if (mm_i128_to_i64_checked(qk_128, &ck) != MM_OK ||
                            mm_checked_add_i64(taps_dense_row[k], ck, &taps_dense_row[k]) != MM_OK) {
                            return -1;
                        }
                    }
                    memset(row_work, 0, (size_t)n * sizeof(int64_t));
                    *io_peel_ops += n;
                    rem_nnz = 0u;
                }
            }
        }

        /* Outlier-tolerant 5-point F_5^d affine-line kernel denoiser for congested subspaces */
        uint32_t denoise_thresh = (src->q >= 6u) ? (src->q / 2u) : 3u;
        if (!divisible && rem_nnz >= denoise_thresh && src->line_cycles != NULL) {
            uint32_t uq = src->q;
            int32_t best_r = -1;
            uint32_t best_const = 0u;
            for (uint32_t r = 0u; r < num_reps; r++) {
                const uint32_t * __restrict lrow = src->line_cycles + (size_t)r * n;
                uint32_t c_lines = 0u;
                for (uint32_t l = 0u; l < uq; l++) {
                    const uint32_t * __restrict cyc = lrow + 5u * l;
                    int64_t v0 = row_work[cyc[0]];
                    if (row_work[cyc[1]] == v0 && row_work[cyc[2]] == v0 &&
                        row_work[cyc[3]] == v0 && row_work[cyc[4]] == v0) {
                        c_lines++;
                    }
                }
                *io_peel_ops += 4ULL * (uint64_t)uq;
                if (c_lines > best_const) {
                    best_const = c_lines;
                    best_r = (int32_t)r;
                }
            }

            if (best_r >= 0 && best_const * 2u > uq) {
                int64_t *tilde_r = (int64_t *)malloc((size_t)n * sizeof(int64_t));
                if (!tilde_r) return MM_ALLOCATION_FAILED;
                const uint32_t * __restrict lrow = src->line_cycles + (size_t)((uint32_t)best_r) * n;
                int line_ok = 1;
                for (uint32_t l = 0u; l < uq; l++) {
                    const uint32_t * __restrict cyc = lrow + 5u * l;
                    int64_t vals[5] = {
                        row_work[cyc[0]], row_work[cyc[1]], row_work[cyc[2]],
                        row_work[cyc[3]], row_work[cyc[4]]
                    };
                    int64_t mv = vals[0];
                    uint32_t mc = 1u;
                    if (vals[1] == mv && vals[2] == mv && vals[3] == mv && vals[4] == mv) {
                        mc = 5u;
                    } else {
                        mc = 0u;
                        for (uint32_t a = 0u; a < 5u; a++) {
                            uint32_t c = 0u;
                            for (uint32_t b = 0u; b < 5u; b++) {
                                if (vals[b] == vals[a]) c++;
                            }
                            if (mode_better_i64(vals[a], c, mv, mc)) {
                                mv = vals[a];
                                mc = c;
                            }
                        }
                        *io_peel_ops += 25u;
                    }
                    if (mc < 3u) {
                        line_ok = 0;
                        break;
                    }
                    for (uint32_t t = 0u; t < 5u; t++) {
                        tilde_r[cyc[t]] = mv;
                    }
                }

                if (line_ok) {
                    mm_int_counters r2_cnt = {0u, 0u, 0u, 0u};
                    int st_r2 = compile_incidence_numerators_i128(src, 1u, tilde_r, d_res_row, &r2_cnt);
                    if (st_r2 != MM_OK) {
                        free(tilde_r);
                        return st_r2;
                    }
                    *io_res_transform_ops += r2_cnt.total_scalar_ops;

                    int div2 = 1;
                    for (uint32_t k = 0u; k < n; k++) {
                        int64_t rem_k = 0;
                        mm_i128_divmod_pos_i64(d_res_row[k], q, NULL, &rem_k);
                        (*io_res_transform_ops)++;
                        if (rem_k != 0) {
                            div2 = 0;
                            break;
                        }
                    }

                    if (div2) {
                        mm_i128 q0_128 = mm_i128_zero();
                        mm_i128_divmod_pos_i64(d_res_row[0], q, &q0_128, NULL);
                        int64_t c0 = 0;
                        int64_t new_ui = 0;
                        int fits = (mm_i128_to_i64_checked(q0_128, &c0) == MM_OK) &&
                                   (mm_checked_add_i64(*out_ui, c0, &new_ui) == MM_OK);
                        uint32_t old_taps_nnz = 0u;
                        uint32_t new_taps_nnz = 0u;
                        for (uint32_t k = 1u; k < n && fits; k++) {
                            if (taps_dense_row[k] != 0) old_taps_nnz++;
                            mm_i128 qk_128 = mm_i128_zero();
                            mm_i128_divmod_pos_i64(d_res_row[k], q, &qk_128, NULL);
                            int64_t ck = 0;
                            int64_t merged_ck = 0;
                            if (mm_i128_to_i64_checked(qk_128, &ck) != MM_OK ||
                                mm_checked_add_i64(taps_dense_row[k], ck, &merged_ck) != MM_OK) {
                                fits = 0;
                                break;
                            }
                            if (merged_ck != 0) new_taps_nnz++;
                        }
                        uint32_t new_rem_nnz = 0u;
                        for (uint32_t j = 0u; j < n && fits; j++) {
                            int64_t diff_j = 0;
                            if (mm_checked_sub_i64(row_work[j], tilde_r[j], &diff_j) != MM_OK) {
                                fits = 0;
                                break;
                            }
                            if (diff_j != 0) new_rem_nnz++;
                        }
                        *io_res_transform_ops += 2ULL * (uint64_t)n;

                        if (fits) {
                            uint32_t cost_before = (*out_ui != 0 ? 1u : 0u) + old_taps_nnz + rem_nnz;
                            uint32_t cost_after  = (new_ui != 0 ? 1u : 0u) + new_taps_nnz + new_rem_nnz;
                            if (cost_after < cost_before) {
                                *out_ui = new_ui;
                                for (uint32_t k = 1u; k < n; k++) {
                                    mm_i128 qk_128 = mm_i128_zero();
                                    mm_i128_divmod_pos_i64(d_res_row[k], q, &qk_128, NULL);
                                    int64_t ck = 0;
                                    if (mm_i128_to_i64_checked(qk_128, &ck) != MM_OK ||
                                        mm_checked_add_i64(taps_dense_row[k], ck, &taps_dense_row[k]) != MM_OK) {
                                        free(tilde_r);
                                        return -1;
                                    }
                                }
                                for (uint32_t j = 0u; j < n; j++) {
                                    if (mm_checked_sub_i64(row_work[j], tilde_r[j], &row_work[j]) != MM_OK) {
                                        free(tilde_r);
                                        return -1;
                                    }
                                }
                                *io_peel_ops += n;
                            }
                        }
                    }
                }
                free(tilde_r);
            }
        }
    }
    return MM_OK;
}

static int build_peeled_and_folded_candidate(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    const int64_t *v_in,
    uint32_t max_directions_per_row,
    uint32_t kind,
    mode_hash_table *mht,
    fibre5_hash_table *fht,
    uint64_t *io_res_transform_ops,
    uint64_t *io_peel_ops,
    hybrid_candidate *out_cand
) {
    memset(out_cand, 0, sizeof(*out_cand));
    uint32_t n = src->n;

    int64_t *u_vec        = (int64_t *)calloc(m_rows, sizeof(int64_t));
    int64_t *v_vec        = (int64_t *)calloc(n, sizeof(int64_t));
    int64_t *res          = (int64_t *)malloc((size_t)m_rows * (size_t)n * sizeof(int64_t));
    int64_t *taps_mat     = (int64_t *)calloc((size_t)m_rows * (size_t)n, sizeof(int64_t));
    mm_i128 *d_res_row    = (mm_i128 *)malloc((size_t)n * sizeof(mm_i128));
    int64_t *col_work     = (int64_t *)malloc((size_t)m_rows * sizeof(int64_t));
    int64_t *row_scratch  = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int64_t *taps_scratch = (int64_t *)malloc((size_t)n * sizeof(int64_t));

    if (!u_vec || !v_vec || !res || !taps_mat || !d_res_row || !col_work || !row_scratch || !taps_scratch) {
        free(u_vec); free(v_vec); free(res); free(taps_mat); free(d_res_row);
        free(col_work); free(row_scratch); free(taps_scratch);
        return MM_ALLOCATION_FAILED;
    }

    if (v_in) {
        memcpy(v_vec, v_in, (size_t)n * sizeof(int64_t));
    }

    for (uint32_t i = 0u; i < m_rows; i++) {
        const int64_t *ar = a_raw + (size_t)i * n;
        int64_t *rr = res + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            if (mm_checked_sub_i64(ar[j], v_vec[j], &rr[j]) != MM_OK) {
                goto abandon_candidate;
            }
        }
    }
    if (v_in) *io_peel_ops += (uint64_t)m_rows * (uint64_t)n;

    for (uint32_t i = 0u; i < m_rows; i++) {
        int st_row = peel_and_fold_single_row(
            src, max_directions_per_row, mht, fht,
            res + (size_t)i * n, taps_mat + (size_t)i * n, &u_vec[i],
            d_res_row, io_res_transform_ops, io_peel_ops
        );
        if (st_row == -1) goto abandon_candidate;
        if (st_row != MM_OK) {
            free(u_vec); free(v_vec); free(res); free(taps_mat); free(d_res_row);
            free(col_work); free(row_scratch); free(taps_scratch);
            return st_row;
        }
    }

    /* Spatial column-mode v-polish + selective affected-row re-peel (when v_in != NULL) */
    if (v_in != NULL && m_rows >= 3u) {
        uint32_t repeel_thresh = (src->q >= 6u) ? (src->q / 2u) : 2u;
        for (uint32_t p_iter = 0u; p_iter < 2u; p_iter++) {
            int any_col_shift = 0;
            for (uint32_t j = 0u; j < n; j++) {
                uint32_t zero_cnt = 0u;
                for (uint32_t i = 0u; i < m_rows; i++) {
                    int64_t rv = res[(size_t)i * n + j];
                    col_work[i] = rv;
                    if (rv == 0) zero_cnt++;
                }
                *io_peel_ops += m_rows;
                if (zero_cnt == m_rows) continue;

                int64_t dv_j = 0;
                uint32_t mc = 0u;
                mode_ht_eval_array(mht, col_work, m_rows, &dv_j, &mc, io_peel_ops);
                if (dv_j == 0 || mc < 2u) continue;

                int64_t new_vj = 0;
                if (mm_checked_add_i64(v_vec[j], dv_j, &new_vj) != MM_OK) continue;

                int32_t old_v_nz = (v_vec[j] != 0) ? 1 : 0;
                int32_t new_v_nz = (new_vj != 0) ? 1 : 0;
                int32_t col_gain = ((int32_t)mc - (int32_t)zero_cnt) - (new_v_nz - old_v_nz);
                if (col_gain <= 0) continue;

                int col_ok = 1;
                for (uint32_t i = 0u; i < m_rows; i++) {
                    if (mm_checked_sub_i64(col_work[i], dv_j, &col_work[i]) != MM_OK) {
                        col_ok = 0;
                        break;
                    }
                }
                if (!col_ok) continue;

                v_vec[j] = new_vj;
                for (uint32_t i = 0u; i < m_rows; i++) {
                    res[(size_t)i * n + j] = col_work[i];
                }
                *io_peel_ops += m_rows;
                any_col_shift = 1;
            }
            if (!any_col_shift) break;

            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *cur_res_row = res + (size_t)i * n;
                uint32_t cur_e_nnz = 0u;
                for (uint32_t j = 0u; j < n; j++) {
                    if (cur_res_row[j] != 0) cur_e_nnz++;
                }
                if (cur_e_nnz < repeel_thresh) continue;

                const int64_t *ar = a_raw + (size_t)i * n;
                int row_ok = 1;
                for (uint32_t j = 0u; j < n; j++) {
                    if (mm_checked_sub_i64(ar[j], v_vec[j], &row_scratch[j]) != MM_OK) {
                        row_ok = 0;
                        break;
                    }
                }
                *io_peel_ops += n;
                if (!row_ok) continue;

                int64_t cand_ui = 0;
                int st_row = peel_and_fold_single_row(
                    src, max_directions_per_row, mht, fht,
                    row_scratch, taps_scratch, &cand_ui,
                    d_res_row, io_res_transform_ops, io_peel_ops
                );
                if (st_row == -1) continue;
                if (st_row != MM_OK) {
                    free(u_vec); free(v_vec); free(res); free(taps_mat); free(d_res_row);
                    free(col_work); free(row_scratch); free(taps_scratch);
                    return st_row;
                }

                const int64_t *old_taps_row = taps_mat + (size_t)i * n;
                uint32_t old_c_nnz = 0u, new_c_nnz = 0u, new_e_nnz = 0u;
                for (uint32_t k = 0u; k < n; k++) {
                    if (old_taps_row[k] != 0) old_c_nnz++;
                    if (taps_scratch[k] != 0) new_c_nnz++;
                    if (row_scratch[k] != 0) new_e_nnz++;
                }
                uint32_t old_cost = (u_vec[i] != 0 ? 1u : 0u) + old_c_nnz + cur_e_nnz;
                uint32_t new_cost = (cand_ui != 0 ? 1u : 0u) + new_c_nnz + new_e_nnz;
                if (new_cost < old_cost) {
                    u_vec[i] = cand_ui;
                    memcpy(taps_mat + (size_t)i * n, taps_scratch, (size_t)n * sizeof(int64_t));
                    memcpy(res + (size_t)i * n, row_scratch, (size_t)n * sizeof(int64_t));
                }
            }
        }
    }

    free(col_work);
    free(row_scratch);
    free(taps_scratch);
    free(d_res_row);

    uint32_t c_nnz = 0u;
    uint32_t e_nnz = 0u;
    for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)n; idx++) {
        if (taps_mat[idx] != 0) c_nnz++;
        if (res[idx] != 0) e_nnz++;
    }

    uint32_t *c_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *c_cidx = (uint32_t *)malloc((c_nnz > 0u ? (size_t)c_nnz : 1u) * sizeof(uint32_t));
    mm_i128  *c_vals = (mm_i128 *)malloc((c_nnz > 0u ? (size_t)c_nnz : 1u) * sizeof(mm_i128));
    uint32_t *e_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *e_cidx = (uint32_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(uint32_t));
    int64_t  *e_vals = (int64_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(int64_t));
    if (!c_rptr || !c_cidx || !c_vals || !e_rptr || !e_cidx || !e_vals) {
        free(c_rptr); free(c_cidx); free(c_vals);
        free(e_rptr); free(e_cidx); free(e_vals);
        free(u_vec); free(v_vec); free(res); free(taps_mat);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t c_pos = 0u;
    uint32_t e_pos = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        c_rptr[i] = c_pos;
        e_rptr[i] = e_pos;
        const int64_t *tr = taps_mat + (size_t)i * n;
        const int64_t *rr = res + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            if (tr[j] != 0) {
                c_cidx[c_pos] = j;
                c_vals[c_pos] = mm_i128_from_i64(tr[j]);
                c_pos++;
            }
            if (rr[j] != 0) {
                e_cidx[e_pos] = j;
                e_vals[e_pos] = rr[j];
                e_pos++;
            }
        }
    }
    c_rptr[m_rows] = c_pos;
    e_rptr[m_rows] = e_pos;

    free(res);
    free(taps_mat);

    out_cand->valid = 1;
    out_cand->kind = kind;
    out_cand->c_nnz = c_pos;
    out_cand->e_nnz = e_pos;
    out_cand->c_denom = 1;
    out_cand->u_vec = u_vec;
    out_cand->v_vec = v_vec;
    out_cand->c_rptr = c_rptr;
    out_cand->c_cidx = c_cidx;
    out_cand->c_vals_128 = c_vals;
    out_cand->e_rptr = e_rptr;
    out_cand->e_cidx = e_cidx;
    out_cand->e_vals = e_vals;
    score_hybrid_candidate(src, m_rows, n, out_cand, mht, io_peel_ops);
    return MM_OK;

abandon_candidate:
    free(u_vec);
    free(v_vec);
    free(res);
    free(taps_mat);
    free(d_res_row);
    free(col_work);
    free(row_scratch);
    free(taps_scratch);
    memset(out_cand, 0, sizeof(*out_cand));
    return MM_OK;
}

/* Fast O(M*N) row-wise exact incidence (u_i 1^T + C_i R) vs spatial row-mode candidate (v = 0) */
static int build_direct_row_incidence_candidate(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    const mm_i128 *d_mat,
    mode_hash_table *mht,
    uint64_t *io_res_ops,
    uint64_t *io_peel_ops,
    hybrid_candidate *out_cand
) {
    memset(out_cand, 0, sizeof(*out_cand));
    uint32_t n = src->n;
    int64_t q = (int64_t)src->q;

    int64_t  *u_vec  = (int64_t *)calloc(m_rows, sizeof(int64_t));
    int64_t  *v_vec  = (int64_t *)calloc(n, sizeof(int64_t));
    uint32_t *c_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *e_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    size_t max_entries = (size_t)m_rows * (size_t)n;
    uint32_t *c_cidx = (uint32_t *)malloc((max_entries > 0u ? max_entries : 1u) * sizeof(uint32_t));
    mm_i128  *c_vals = (mm_i128 *)malloc((max_entries > 0u ? max_entries : 1u) * sizeof(mm_i128));
    uint32_t *e_cidx = (uint32_t *)malloc((max_entries > 0u ? max_entries : 1u) * sizeof(uint32_t));
    int64_t  *e_vals = (int64_t *)malloc((max_entries > 0u ? max_entries : 1u) * sizeof(int64_t));

    if (!u_vec || !v_vec || !c_rptr || !e_rptr || !c_cidx || !c_vals || !e_cidx || !e_vals) {
        free(u_vec); free(v_vec); free(c_rptr); free(e_rptr);
        free(c_cidx); free(c_vals); free(e_cidx); free(e_vals);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t c_pos = 0u, e_pos = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        c_rptr[i] = c_pos;
        e_rptr[i] = e_pos;
        const int64_t *ar = a_raw + (size_t)i * n;
        const mm_i128 *dr = d_mat + (size_t)i * n;

        int64_t ui_sp = 0;
        uint32_t ui_sp_cnt = 0u;
        mode_ht_eval_array(mht, ar, n, &ui_sp, &ui_sp_cnt, io_peel_ops);
        if (ui_sp_cnt < 2u) ui_sp = 0;
        if (ui_sp != 0) {
            for (uint32_t j = 0u; j < n; j++) {
                int64_t tmp_ev = 0;
                if (mm_checked_sub_i64(ar[j], ui_sp, &tmp_ev) != MM_OK) {
                    ui_sp = 0;
                    break;
                }
            }
        }
        uint32_t sp_e_nnz = 0u;
        for (uint32_t j = 0u; j < n; j++) {
            int64_t ev = ar[j];
            if (ui_sp != 0) mm_checked_sub_i64(ar[j], ui_sp, &ev);
            if (ev != 0) sp_e_nnz++;
        }
        uint32_t sp_cost = (ui_sp != 0 ? 1u : 0u) + sp_e_nnz;

        int div_ok = 1;
        uint32_t inc_c_nnz = 0u;
        int64_t u_inc = 0;
        for (uint32_t k = 0u; k < n; k++) {
            int64_t rem = 0;
            mm_i128 qv = mm_i128_zero();
            mm_i128_divmod_pos_i64(dr[k], q, &qv, &rem);
            (*io_res_ops)++;
            if (rem != 0) { div_ok = 0; break; }
            if (k == 0u) {
                if (mm_i128_to_i64_checked(qv, &u_inc) != MM_OK) { div_ok = 0; break; }
            } else if (!mm_i128_is_zero(qv)) {
                inc_c_nnz++;
            }
        }

        uint32_t inc_cost = (u_inc != 0 ? 1u : 0u) + inc_c_nnz;
        if (div_ok && inc_cost < sp_cost) {
            u_vec[i] = u_inc;
            for (uint32_t k = 1u; k < n; k++) {
                mm_i128 qv = mm_i128_zero();
                mm_i128_divmod_pos_i64(dr[k], q, &qv, NULL);
                if (!mm_i128_is_zero(qv)) {
                    c_cidx[c_pos] = k;
                    c_vals[c_pos] = qv;
                    c_pos++;
                }
            }
        } else {
            u_vec[i] = ui_sp;
            for (uint32_t j = 0u; j < n; j++) {
                int64_t ev = ar[j];
                if (ui_sp != 0) mm_checked_sub_i64(ar[j], ui_sp, &ev);
                if (ev != 0) {
                    e_cidx[e_pos] = j;
                    e_vals[e_pos] = ev;
                    e_pos++;
                }
            }
        }
    }
    c_rptr[m_rows] = c_pos;
    e_rptr[m_rows] = e_pos;

    out_cand->valid = 1;
    out_cand->kind = MM_HYBRID_CAND_ROW_INCIDENCE;
    out_cand->c_nnz = c_pos;
    out_cand->e_nnz = e_pos;
    out_cand->c_denom = 1;
    out_cand->u_vec = u_vec;
    out_cand->v_vec = v_vec;
    out_cand->c_rptr = c_rptr;
    out_cand->c_cidx = c_cidx;
    out_cand->c_vals_128 = c_vals;
    out_cand->e_rptr = e_rptr;
    out_cand->e_cidx = e_cidx;
    out_cand->e_vals = e_vals;
    score_hybrid_candidate(src, m_rows, n, out_cand, mht, io_peel_ops);
    return MM_OK;
}

/* Pure Incidence candidate: A = C_pure * (R * B) / c_denom (u = 0, v = 0, E = 0) */
static int build_pure_incidence_candidate(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const mm_i128 *d_mat,
    mode_hash_table *mht,
    uint64_t *io_res_ops,
    uint64_t *io_peel_ops,
    hybrid_candidate *out_cand
) {
    memset(out_cand, 0, sizeof(*out_cand));
    uint32_t n = src->n;
    uint32_t nnz = 0u;
    int64_t g = (int64_t)src->q;
    for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)n; idx++) {
        if (!mm_i128_is_zero(d_mat[idx])) {
            nnz++;
            if (g > 1) g = gcd_pos_i64_i128(g, d_mat[idx]);
        }
    }
    *io_res_ops += (uint64_t)m_rows * (uint64_t)n;

    int64_t  *u_vec  = (int64_t *)calloc(m_rows, sizeof(int64_t));
    int64_t  *v_vec  = (int64_t *)calloc(n, sizeof(int64_t));
    uint32_t *c_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *c_cidx = (uint32_t *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(uint32_t));
    mm_i128  *c_vals = (mm_i128 *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(mm_i128));
    uint32_t *e_rptr = (uint32_t *)calloc(m_rows + 1u, sizeof(uint32_t));
    uint32_t *e_cidx = (uint32_t *)calloc(1u, sizeof(uint32_t));
    int64_t  *e_vals = (int64_t *)calloc(1u, sizeof(int64_t));

    if (!u_vec || !v_vec || !c_rptr || !c_cidx || !c_vals || !e_rptr || !e_cidx || !e_vals) {
        free(u_vec); free(v_vec); free(c_rptr); free(c_cidx); free(c_vals);
        free(e_rptr); free(e_cidx); free(e_vals);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        c_rptr[i] = pos;
        const mm_i128 *dr = d_mat + (size_t)i * n;
        for (uint32_t k = 0u; k < n; k++) {
            if (!mm_i128_is_zero(dr[k])) {
                mm_i128 v = dr[k];
                if (g > 1) mm_i128_divmod_pos_i64(v, g, &v, NULL);
                c_cidx[pos] = k;
                c_vals[pos] = v;
                pos++;
            }
        }
    }
    c_rptr[m_rows] = pos;

    out_cand->valid = 1;
    out_cand->kind = MM_HYBRID_CAND_PURE_INCIDENCE;
    out_cand->c_nnz = pos;
    out_cand->e_nnz = 0u;
    out_cand->c_denom = (int64_t)src->q / (g > 0 ? g : 1);
    out_cand->u_vec = u_vec;
    out_cand->v_vec = v_vec;
    out_cand->c_rptr = c_rptr;
    out_cand->c_cidx = c_cidx;
    out_cand->c_vals_128 = c_vals;
    out_cand->e_rptr = e_rptr;
    out_cand->e_cidx = e_cidx;
    out_cand->e_vals = e_vals;
    score_hybrid_candidate(src, m_rows, n, out_cand, mht, io_peel_ops);
    return MM_OK;
}

/* ---------- Reference-Row Boyer-Moore Pair-Cancellation Additive Recovery ---------- */

static int mm_i128_eq(mm_i128 a, mm_i128 b) {
#if MM_HAS_NATIVE_I128
    return (a == b) ? 1 : 0;
#else
    return (a.lo == b.lo && a.hi == b.hi) ? 1 : 0;
#endif
}

static int64_t bm_cancel_row_diff_i64(
    const int64_t *row_a,
    const int64_t *row_ref,
    uint32_t k_cols,
    uint32_t *out_votes
) {
    mm_i128 chosen = mm_i128_zero();
    uint32_t votes = 0u;
    for (uint32_t l = 0u; l < k_cols; l++) {
        mm_i128 diff = mm_i128_sub(mm_i128_from_i64(row_a[l]), mm_i128_from_i64(row_ref[l]));
        if (votes == 0u) {
            chosen = diff;
            votes = 1u;
        } else if (mm_i128_eq(diff, chosen)) {
            votes++;
        } else {
            votes--;
        }
    }
    if (out_votes) *out_votes = votes;
    int64_t out = 0;
    if (mm_i128_to_i64_checked(chosen, &out) == MM_OK) return out;
    return 0;
}

static int64_t bm_cancel_col_minus_u_i64(
    const int64_t *a_mat,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t col_l,
    const int64_t *u_vec
) {
    mm_i128 chosen = mm_i128_zero();
    uint32_t votes = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        mm_i128 diff = mm_i128_sub(
            mm_i128_from_i64(a_mat[(size_t)i * k_cols + col_l]),
            mm_i128_from_i64(u_vec[i])
        );
        if (votes == 0u) {
            chosen = diff;
            votes = 1u;
        } else if (mm_i128_eq(diff, chosen)) {
            votes++;
        } else {
            votes--;
        }
    }
    int64_t out = 0;
    if (mm_i128_to_i64_checked(chosen, &out) == MM_OK) return out;
    return 0;
}

static uint64_t bm_trial_from_reference(
    const int64_t *a_mat,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t ref_row,
    int64_t *u_out,
    int64_t *v_out,
    uint64_t *io_ops
) {
    const int64_t *r_ref = a_mat + (size_t)ref_row * k_cols;
    for (uint32_t i = 0u; i < m_rows; i++) {
        u_out[i] = (i == ref_row)
            ? 0
            : bm_cancel_row_diff_i64(a_mat + (size_t)i * k_cols, r_ref, k_cols, NULL);
    }
    for (uint32_t l = 0u; l < k_cols; l++) {
        v_out[l] = bm_cancel_col_minus_u_i64(a_mat, m_rows, k_cols, l, u_out);
    }

    /* Iteratively guard against coupled INT64_MIN/INT64_MAX boundary residuals:
     * zeroing u_out[i] can invalidate a previously checked v_out[l], and vice versa.
     * Loop until every residual A_{i,l} - u_i - v_l is certified representable in int64_t. */
    for (uint32_t guard_pass = 0u; guard_pass < 4u; guard_pass++) {
        int changed = 0;
        for (uint32_t i = 0u; i < m_rows; i++) {
            if (u_out[i] == 0) continue;
            const int64_t *ar = a_mat + (size_t)i * k_cols;
            mm_i128 ui128 = mm_i128_from_i64(u_out[i]);
            for (uint32_t l = 0u; l < k_cols; l++) {
                mm_i128 r128 = mm_i128_sub(mm_i128_sub(mm_i128_from_i64(ar[l]), ui128), mm_i128_from_i64(v_out[l]));
                int64_t dummy = 0;
                if (mm_i128_to_i64_checked(r128, &dummy) != MM_OK) {
                    u_out[i] = 0;
                    changed = 1;
                    break;
                }
            }
        }
        for (uint32_t l = 0u; l < k_cols; l++) {
            if (v_out[l] == 0) continue;
            mm_i128 vl128 = mm_i128_from_i64(v_out[l]);
            for (uint32_t i = 0u; i < m_rows; i++) {
                mm_i128 r128 = mm_i128_sub(
                    mm_i128_sub(mm_i128_from_i64(a_mat[(size_t)i * k_cols + l]), mm_i128_from_i64(u_out[i])),
                    vl128
                );
                int64_t dummy = 0;
                if (mm_i128_to_i64_checked(r128, &dummy) != MM_OK) {
                    v_out[l] = 0;
                    changed = 1;
                    break;
                }
            }
        }
        if (!changed) break;
        if (guard_pass == 3u) {
            memset(u_out, 0, (size_t)m_rows * sizeof(int64_t));
            memset(v_out, 0, (size_t)k_cols * sizeof(int64_t));
        }
    }

    uint64_t e_cnt = 0ULL;
    int any_residual_ovf = 0;
    for (uint32_t i = 0u; i < m_rows && !any_residual_ovf; i++) {
        const int64_t *ar = a_mat + (size_t)i * k_cols;
        mm_i128 ui128 = mm_i128_from_i64(u_out[i]);
        for (uint32_t l = 0u; l < k_cols; l++) {
            mm_i128 r128 = mm_i128_sub(mm_i128_sub(mm_i128_from_i64(ar[l]), ui128), mm_i128_from_i64(v_out[l]));
            int64_t r64 = 0;
            if (mm_i128_to_i64_checked(r128, &r64) != MM_OK) {
                any_residual_ovf = 1;
                break;
            }
            if (r64 != 0) e_cnt++;
        }
    }
    if (any_residual_ovf) {
        memset(u_out, 0, (size_t)m_rows * sizeof(int64_t));
        memset(v_out, 0, (size_t)k_cols * sizeof(int64_t));
        e_cnt = 0ULL;
        for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)k_cols; idx++) {
            if (a_mat[idx] != 0) e_cnt++;
        }
    }
    if (io_ops) *io_ops += 3ULL * (uint64_t)m_rows * (uint64_t)k_cols;
    return e_cnt;
}

static int recover_boyer_moore_additive_i64(
    uint32_t m_rows,
    uint32_t k_cols,
    const int64_t *a_mat,
    int64_t *u_best,
    int64_t *v_best,
    uint64_t *out_e_nnz,
    uint64_t *out_lower_bound,
    uint32_t *out_ref_selected,
    uint32_t *out_refs_tested,
    uint64_t *io_ops
) {
    uint64_t best_cnt = bm_trial_from_reference(a_mat, m_rows, k_cols, 0u, u_best, v_best, io_ops);
    uint32_t best_ref = 0u;
    uint32_t refs_tested = 1u;
    uint64_t lower = 0ULL;

    if (best_cnt > (uint64_t)k_cols && m_rows >= 2u) {
        for (uint32_t i = 1u; i < m_rows; i += 2u) {
            uint32_t rem_votes = 0u;
            (void)bm_cancel_row_diff_i64(
                a_mat + (size_t)i * k_cols,
                a_mat + (size_t)(i - 1u) * k_cols,
                k_cols,
                &rem_votes
            );
            lower += (uint64_t)((k_cols - rem_votes) / 2u);
        }
        if (io_ops) *io_ops += (uint64_t)(m_rows / 2u) * (uint64_t)k_cols;

        int64_t *u_trial = (int64_t *)malloc((size_t)m_rows * sizeof(int64_t));
        int64_t *v_trial = (int64_t *)malloc((size_t)k_cols * sizeof(int64_t));
        if (!u_trial || !v_trial) {
            free(u_trial);
            free(v_trial);
            return MM_ALLOCATION_FAILED;
        }

        uint64_t lb5 = (lower > (UINT64_MAX / 5ULL)) ? UINT64_MAX : (lower * 5ULL);
        for (uint32_t ref = 1u; ref < m_rows; ref++) {
            uint64_t rk = (uint64_t)ref * (uint64_t)k_cols;
            uint64_t thresh = (rk > lb5) ? rk : lb5;
            if (best_cnt <= thresh) break;

            uint64_t cand_cnt = bm_trial_from_reference(a_mat, m_rows, k_cols, ref, u_trial, v_trial, io_ops);
            refs_tested++;
            if (cand_cnt < best_cnt) {
                best_cnt = cand_cnt;
                best_ref = ref;
                memcpy(u_best, u_trial, (size_t)m_rows * sizeof(int64_t));
                memcpy(v_best, v_trial, (size_t)k_cols * sizeof(int64_t));
            }
        }
        free(u_trial);
        free(v_trial);
    }

    if (out_e_nnz) *out_e_nnz = best_cnt;
    if (out_lower_bound) *out_lower_bound = lower;
    if (out_ref_selected) *out_ref_selected = best_ref;
    if (out_refs_tested) *out_refs_tested = refs_tested;
    return MM_OK;
}

/* Pure Additive candidate: A = u * 1^T + 1 * v^T + E (C = 0) */
static int build_pure_additive_candidate(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    mode_hash_table *mht,
    uint64_t *io_peel_ops,
    hybrid_candidate *out_cand
) {
    /* [DEPRECATED NON-DIFFERENCED MODE REPLACED]: Taking raw column modes on A[:, j] without
     * subtracting a reference row fails whenever row offsets u_i are distinct (yielding frequency 1
     * per entry and 100% dense residual E). Replaced with O(m*n + m*e) reference-row differenced
     * Boyer-Moore pair cancellation + disjoint-row-pair 5*L certified lower-bound early stop. */
    memset(out_cand, 0, sizeof(*out_cand));
    uint32_t n = src->n;

    int64_t *u_vec = (int64_t *)calloc(m_rows, sizeof(int64_t));
    int64_t *v_vec = (int64_t *)calloc(n, sizeof(int64_t));
    if (!u_vec || !v_vec) {
        free(u_vec);
        free(v_vec);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t e_nnz64 = 0ULL;
    int st = recover_boyer_moore_additive_i64(
        m_rows, n, a_raw, u_vec, v_vec, &e_nnz64, NULL, NULL, NULL, io_peel_ops
    );
    if (st != MM_OK) {
        free(u_vec);
        free(v_vec);
        return st;
    }
    uint32_t e_nnz = (uint32_t)e_nnz64;

    uint32_t *c_rptr = (uint32_t *)calloc(m_rows + 1u, sizeof(uint32_t));
    uint32_t *c_cidx = (uint32_t *)calloc(1u, sizeof(uint32_t));
    mm_i128  *c_vals = (mm_i128 *)calloc(1u, sizeof(mm_i128));
    uint32_t *e_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *e_cidx = (uint32_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(uint32_t));
    int64_t  *e_vals = (int64_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(int64_t));

    if (!c_rptr || !c_cidx || !c_vals || !e_rptr || !e_cidx || !e_vals) {
        free(c_rptr); free(c_cidx); free(c_vals); free(e_rptr); free(e_cidx); free(e_vals);
        free(u_vec); free(v_vec);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t e_pos = 0u;
    int fallback_raw = 0;
    for (uint32_t i = 0u; i < m_rows && !fallback_raw; i++) {
        e_rptr[i] = e_pos;
        const int64_t *ar = a_raw + (size_t)i * n;
        mm_i128 ui128 = mm_i128_from_i64(u_vec[i]);
        for (uint32_t j = 0u; j < n; j++) {
            mm_i128 r128 = mm_i128_sub(mm_i128_sub(mm_i128_from_i64(ar[j]), ui128), mm_i128_from_i64(v_vec[j]));
            int64_t rv = 0;
            if (mm_i128_to_i64_checked(r128, &rv) != MM_OK) {
                fallback_raw = 1;
                break;
            }
            mm_i128 recon = mm_i128_add(mm_i128_add(ui128, mm_i128_from_i64(v_vec[j])), mm_i128_from_i64(rv));
            if (!mm_i128_eq(recon, mm_i128_from_i64(ar[j]))) {
                fallback_raw = 1;
                break;
            }
            if (rv != 0) {
                if (e_pos >= e_nnz) {
                    fallback_raw = 1;
                    break;
                }
                e_cidx[e_pos] = j;
                e_vals[e_pos] = rv;
                e_pos++;
            }
        }
    }
    if (fallback_raw) {
        uint64_t raw_nnz64 = 0ULL;
        for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)n; idx++) {
            if (a_raw[idx] != 0) raw_nnz64++;
        }
        if (raw_nnz64 > (uint64_t)UINT32_MAX) {
            free(c_rptr); free(c_cidx); free(c_vals); free(e_rptr); free(e_cidx); free(e_vals);
            free(u_vec); free(v_vec);
            return MM_ALLOCATION_FAILED;
        }
        uint32_t raw_nnz = (uint32_t)raw_nnz64;
        uint32_t *nc = (uint32_t *)realloc(e_cidx, (raw_nnz > 0u ? (size_t)raw_nnz : 1u) * sizeof(uint32_t));
        int64_t  *nv = (int64_t *)realloc(e_vals, (raw_nnz > 0u ? (size_t)raw_nnz : 1u) * sizeof(int64_t));
        if (!nc || !nv) {
            if (nc) e_cidx = nc;
            if (nv) e_vals = nv;
            free(c_rptr); free(c_cidx); free(c_vals); free(e_rptr); free(e_cidx); free(e_vals);
            free(u_vec); free(v_vec);
            return MM_ALLOCATION_FAILED;
        }
        e_cidx = nc;
        e_vals = nv;
        memset(u_vec, 0, (size_t)m_rows * sizeof(int64_t));
        memset(v_vec, 0, (size_t)n * sizeof(int64_t));
        e_pos = 0u;
        for (uint32_t i = 0u; i < m_rows; i++) {
            e_rptr[i] = e_pos;
            const int64_t *ar = a_raw + (size_t)i * n;
            for (uint32_t j = 0u; j < n; j++) {
                if (ar[j] != 0) {
                    e_cidx[e_pos] = j;
                    e_vals[e_pos] = ar[j];
                    e_pos++;
                }
            }
        }
    }
    e_rptr[m_rows] = e_pos;

    out_cand->valid = 1;
    out_cand->kind = MM_HYBRID_CAND_PURE_ADDITIVE;
    out_cand->c_nnz = 0u;
    out_cand->e_nnz = e_pos;
    out_cand->c_denom = 1;
    out_cand->u_vec = u_vec;
    out_cand->v_vec = v_vec;
    out_cand->c_rptr = c_rptr;
    out_cand->c_cidx = c_cidx;
    out_cand->c_vals_128 = c_vals;
    out_cand->e_rptr = e_rptr;
    out_cand->e_cidx = e_cidx;
    out_cand->e_vals = e_vals;
    score_hybrid_candidate(src, m_rows, n, out_cand, mht, io_peel_ops);
    return MM_OK;
}

MM_API int compile_hybrid_incidence_additive_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    uint32_t max_directions_per_row,
    BlindHybridDecomposition **out_hybrid,
    mm_hybrid_info *out_info
) {
    if (!src || !a_raw || !out_hybrid || m_rows == 0u) return MM_BAD_ARGUMENT;
    *out_hybrid = NULL;

    uint32_t n = src->n;
    uint32_t q = src->q;
    uint32_t max_mn = (m_rows > n) ? m_rows : n;

    mm_i128 *d_mat    = (mm_i128 *)malloc((size_t)m_rows * (size_t)n * sizeof(mm_i128));
    int64_t *col_buf  = (int64_t *)malloc((size_t)m_rows * sizeof(int64_t));
    mm_i128 *d_v      = (mm_i128 *)calloc(n, sizeof(mm_i128));
    mm_i128 *rt_v     = (mm_i128 *)calloc(n, sizeof(mm_i128));
    int64_t *v_cand   = (int64_t *)calloc(n, sizeof(int64_t));
    mode_hash_table *mht   = mode_ht_create(max_mn);
    fibre5_hash_table *fht = fibre5_ht_create(q);

    if (!d_mat || !col_buf || !d_v || !rt_v || !v_cand || !mht || !fht) {
        free(d_mat); free(col_buf); free(d_v); free(rt_v); free(v_cand); free(mht); free(fht);
        return MM_ALLOCATION_FAILED;
    }

    /* Step 1: Exact 128-bit safe numerators D = q * A * R^{-1} */
    mm_int_counters num_cnt = {0u, 0u, 0u, 0u};
    int st = compile_incidence_numerators_i128(src, m_rows, a_raw, d_mat, &num_cnt);
    if (st != MM_OK) {
        free(d_mat); free(col_buf); free(d_v); free(rt_v); free(v_cand); free(mht); free(fht);
        return st;
    }
    uint64_t res_transform_ops = 0u;
    uint64_t peel_ops = 0u;

    /* Recover candidate shared column incidence baseline v */
    int any_dv = 0;
    if (m_rows >= 3u) {
        for (uint32_t k = 1u; k < n; k++) {
            int col_fits = 1;
            uint32_t zero_cnt = 0u;
            for (uint32_t i = 0u; i < m_rows; i++) {
                int64_t dv_ik = 0;
                if (mm_i128_to_i64_checked(d_mat[(size_t)i * n + k], &dv_ik) != MM_OK) {
                    col_fits = 0;
                    break;
                }
                col_buf[i] = dv_ik;
                if (dv_ik == 0) zero_cnt++;
            }
            if (!col_fits) continue;
            int64_t mv = 0;
            uint32_t mc = 0u;
            mode_ht_eval_array(mht, col_buf, m_rows, &mv, &mc, &peel_ops);
            if (mv != 0 && mc >= 2u && mc > zero_cnt) {
                d_v[k] = mm_i128_from_i64(mv);
                any_dv = 1;
            }
        }
    }

    if (any_dv) {
        st = transpose_incidence_response_i128(src, d_v, rt_v, &res_transform_ops);
        if (st != MM_OK) {
            free(d_mat); free(col_buf); free(d_v); free(rt_v); free(v_cand); free(mht); free(fht);
            return st;
        }
        mm_i128 rt0 = rt_v[0];
        any_dv = 0;
        for (uint32_t j = 0u; j < n; j++) {
            mm_i128 diff = mm_i128_sub(rt_v[j], rt0);
            mm_i128 qv = mm_i128_zero();
            int64_t rem = 0;
            mm_i128_divmod_pos_i64(diff, (int64_t)q, &qv, &rem);
            res_transform_ops += 2u;
            if (rem == 0) {
                int64_t vj = 0;
                if (mm_i128_to_i64_checked(qv, &vj) == MM_OK) v_cand[j] = vj;
            } else {
                v_cand[j] = round_div_ties_to_even_i128(diff, (int64_t)q);
            }
            if (v_cand[j] != 0) any_dv = 1;
        }
    }

    /* Evaluate verified exact candidates and select minimum-multiplication (tie-break minimum total-op) plan */
    hybrid_candidate cand_full, cand_row_inc, cand_pure_inc, cand_pure_add;
    memset(&cand_full, 0, sizeof(cand_full));
    memset(&cand_row_inc, 0, sizeof(cand_row_inc));
    memset(&cand_pure_inc, 0, sizeof(cand_pure_inc));
    memset(&cand_pure_add, 0, sizeof(cand_pure_add));

    /* 1. Full 4-term hybrid (with v if any_dv, else v = 0) + per-row residual incidence fold */
    st = build_peeled_and_folded_candidate(
        src, m_rows, a_raw, any_dv ? v_cand : NULL, max_directions_per_row,
        any_dv ? MM_HYBRID_CAND_4TERM_FULL : MM_HYBRID_CAND_ROW_INCIDENCE,
        mht, fht, &res_transform_ops, &peel_ops, &cand_full
    );
    if (st != MM_OK) goto fail_cands;

    /* 2. Row-baseline + incidence without v (fast O(M*N) on large N when any_dv, full peel at N<=125) */
    if (any_dv && n <= 125u) {
        st = build_peeled_and_folded_candidate(
            src, m_rows, a_raw, NULL, max_directions_per_row,
            MM_HYBRID_CAND_ROW_INCIDENCE, mht, fht, &res_transform_ops, &peel_ops, &cand_row_inc
        );
        if (st != MM_OK) goto fail_cands;
    }
    if (!cand_row_inc.valid) {
        st = build_direct_row_incidence_candidate(
            src, m_rows, a_raw, d_mat, mht, &res_transform_ops, &peel_ops, &cand_row_inc
        );
        if (st != MM_OK) goto fail_cands;
    }

    /* 3. Pure Incidence C_pure * (R * B) / c_denom */
    st = build_pure_incidence_candidate(
        src, m_rows, d_mat, mht, &res_transform_ops, &peel_ops, &cand_pure_inc
    );
    if (st != MM_OK) goto fail_cands;

    /* 4. Pure Additive u * 1^T + 1 * v^T + E */
    st = build_pure_additive_candidate(
        src, m_rows, a_raw, mht, &peel_ops, &cand_pure_add
    );
    if (st != MM_OK) goto fail_cands;

    /* Certify exact 128-bit entrywise identity u_i + v_j + (C*R)_{i,j}/c_denom + E_{i,j} == A_{i,j}
     * on non-pure-incidence candidates before cost selection; abandon any candidate that fails. */
    {
        mm_i128 *c_dense = (mm_i128 *)malloc((size_t)n * sizeof(mm_i128));
        mm_i128 *cr_row  = (mm_i128 *)malloc((size_t)n * sizeof(mm_i128));
        if (!c_dense || !cr_row) {
            free(c_dense);
            free(cr_row);
            st = MM_ALLOCATION_FAILED;
            goto fail_cands;
        }
        hybrid_candidate *chk_list[3] = { &cand_full, &cand_row_inc, &cand_pure_add };
        for (int ci = 0; ci < 3; ci++) {
            hybrid_candidate *cd = chk_list[ci];
            if (!cd->valid) continue;
            int ok = 1;
            int64_t den = (cd->c_denom > 0) ? cd->c_denom : 1;
            for (uint32_t i = 0u; i < m_rows && ok; i++) {
                uint32_t cbeg = cd->c_rptr[i];
                uint32_t cend = cd->c_rptr[i + 1u];
                uint32_t ck_cnt = cend - cbeg;
                if (ck_cnt == 0u) {
                    memset(cr_row, 0, (size_t)n * sizeof(mm_i128));
                } else if (ck_cnt <= 16u && src->pair_table != NULL) {
                    memset(cr_row, 0, (size_t)n * sizeof(mm_i128));
                    for (uint32_t idx = cbeg; idx < cend; idx++) {
                        uint32_t col_k = cd->c_cidx[idx];
                        mm_i128 val_k = cd->c_vals_128[idx];
                        if (col_k == 0u) {
                            for (uint32_t j = 0u; j < n; j++) cr_row[j] = mm_i128_add(cr_row[j], val_k);
                        } else {
                            uint32_t rep_idx = (col_k - 1u) >> 2;
                            uint8_t t_want = (uint8_t)(1u + ((col_k - 1u) & 3u));
                            const uint8_t *prow = src->pair_table + (size_t)rep_idx * n;
                            for (uint32_t j = 0u; j < n; j++) {
                                if (prow[j] == t_want) cr_row[j] = mm_i128_add(cr_row[j], val_k);
                            }
                        }
                    }
                } else {
                    memset(c_dense, 0, (size_t)n * sizeof(mm_i128));
                    for (uint32_t idx = cbeg; idx < cend; idx++) {
                        c_dense[cd->c_cidx[idx]] = cd->c_vals_128[idx];
                    }
                    if (transpose_incidence_response_i128(src, c_dense, cr_row, NULL) != MM_OK) {
                        ok = 0;
                        break;
                    }
                }
                const int64_t *ar = a_raw + (size_t)i * n;
                mm_i128 ui128 = mm_i128_from_i64(cd->u_vec[i]);
                uint32_t ep = cd->e_rptr[i];
                uint32_t eend = cd->e_rptr[i + 1u];
                for (uint32_t j = 0u; j < n; j++) {
                    int64_t eij = 0;
                    if (ep < eend && cd->e_cidx[ep] == j) {
                        eij = cd->e_vals[ep++];
                    }
                    mm_i128 inc_j = cr_row[j];
                    if (den != 1) {
                        int64_t rem = 0;
                        mm_i128_divmod_pos_i64(inc_j, den, &inc_j, &rem);
                        if (rem != 0) { ok = 0; break; }
                    }
                    mm_i128 recon = mm_i128_add(
                        mm_i128_add(ui128, mm_i128_from_i64(cd->v_vec[j])),
                        mm_i128_add(inc_j, mm_i128_from_i64(eij))
                    );
                    if (!mm_i128_eq(recon, mm_i128_from_i64(ar[j]))) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (!ok) {
                free_hybrid_candidate(cd);
            }
        }
        free(c_dense);
        free(cr_row);
    }

    hybrid_candidate *cands[4] = { &cand_full, &cand_row_inc, &cand_pure_inc, &cand_pure_add };
    hybrid_candidate *best = NULL;
    for (int ci = 0; ci < 4; ci++) {
        if (cands[ci]->valid && (!best || candidate_is_better(cands[ci], best))) {
            best = cands[ci];
        }
    }
    if (!best) {
        st = MM_ALLOCATION_FAILED;
        goto fail_cands;
    }

    BlindHybridDecomposition *hyb = (BlindHybridDecomposition *)calloc(1, sizeof(BlindHybridDecomposition));
    uint32_t *u_first = (uint32_t *)malloc((size_t)m_rows * sizeof(uint32_t));
    int8_t   *u_rsgn  = (int8_t *)malloc((size_t)m_rows * sizeof(int8_t));
    int64_t  *c_vals_i64 = (int64_t *)malloc((best->c_nnz > 0u ? (size_t)best->c_nnz : 1u) * sizeof(int64_t));
    if (!hyb || !u_first || !u_rsgn || !c_vals_i64) {
        free(hyb); free(u_first); free(u_rsgn); free(c_vals_i64);
        st = MM_ALLOCATION_FAILED;
        goto fail_cands;
    }

    uint32_t u_uniq = build_u_dedup_table(best->u_vec, m_rows, u_first, u_rsgn, mht, &peel_ops);

    int fits64 = 1;
    for (uint32_t k = 0u; k < best->c_nnz; k++) {
        int64_t cv = 0;
        if (mm_i128_to_i64_checked(best->c_vals_128[k], &cv) == MM_OK) {
            c_vals_i64[k] = cv;
        } else {
            c_vals_i64[k] = 0;
            fits64 = 0;
        }
    }

    /* Compute tight worst-case row bit-length bound for execution lane dispatch */
    uint64_t max_v_abs = mm_max_abs_i64(best->v_vec, n);
    uint32_t v_term_bits = (best->v_nnz > 0u) ? (mm_bitlen64(max_v_abs) + mm_ceil_log2_u32(best->v_nnz + 1u)) : 0u;
    uint32_t n_log2 = mm_ceil_log2_u32(n + 1u);
    uint32_t max_row_bits = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        uint32_t u_bits = (best->u_vec[i] != 0) ? (mm_bitlen64(mm_abs_i64(best->u_vec[i])) + n_log2) : 0u;
        uint32_t cbeg = best->c_rptr[i], cend = best->c_rptr[i + 1u];
        uint32_t c_bits = 0u;
        if (cend > cbeg) {
            uint32_t max_ck = 0u;
            for (uint32_t idx = cbeg; idx < cend; idx++) {
                uint32_t b = mm_i128_mag_bitlen(best->c_vals_128[idx]);
                if (b > max_ck) max_ck = b;
            }
            c_bits = max_ck + mm_ceil_log2_u32((cend - cbeg) + 1u) + n_log2;
        }
        uint32_t ebeg = best->e_rptr[i], eend = best->e_rptr[i + 1u];
        uint32_t e_bits = 0u;
        if (eend > ebeg) {
            uint32_t max_ek = 0u;
            for (uint32_t idx = ebeg; idx < eend; idx++) {
                uint32_t b = mm_bitlen64(mm_abs_i64(best->e_vals[idx]));
                if (b > max_ek) max_ek = b;
            }
            e_bits = max_ek + mm_ceil_log2_u32((eend - ebeg) + 1u);
        }
        uint32_t rmax = u_bits;
        if (v_term_bits > rmax) rmax = v_term_bits;
        if (c_bits > rmax) rmax = c_bits;
        if (e_bits > rmax) rmax = e_bits;
        if (rmax + 3u > max_row_bits) max_row_bits = rmax + 3u;
    }

    hyb->src = src;
    hyb->m_rows = m_rows;
    hyb->n_cols = n;
    hyb->has_u = (best->u_nnz > 0u) ? 1 : 0;
    hyb->has_v = (best->v_nnz > 0u) ? 1 : 0;
    hyb->has_incidence = (best->c_nnz > 0u) ? 1 : 0;
    hyb->all_params_fit_i64 = fits64;
    hyb->max_row_bound_bits = max_row_bits;
    hyb->u_nnz = best->u_nnz;
    hyb->u_unique_count = u_uniq;
    hyb->u_first_row = u_first;
    hyb->u_rel_sign = u_rsgn;
    hyb->v_nnz = best->v_nnz;
    hyb->u_vec = best->u_vec;             best->u_vec = NULL;
    hyb->v_vec = best->v_vec;             best->v_vec = NULL;
    hyb->c_denom = best->c_denom;
    hyb->c_row_ptr = best->c_rptr;        best->c_rptr = NULL;
    hyb->c_col_idx = best->c_cidx;        best->c_cidx = NULL;
    hyb->c_values = c_vals_i64;
    hyb->c_values_128 = best->c_vals_128; best->c_vals_128 = NULL;
    hyb->c_nnz = best->c_nnz;
    hyb->e_row_ptr = best->e_rptr;        best->e_rptr = NULL;
    hyb->e_col_idx = best->e_cidx;        best->e_cidx = NULL;
    hyb->e_values = best->e_vals;         best->e_vals = NULL;
    hyb->e_nnz = best->e_nnz;

    hyb->info.m_rows = m_rows;
    hyb->info.n_cols = n;
    hyb->info.retained_u_nnz = hyb->u_nnz;
    hyb->info.unique_u_magnitudes = hyb->u_unique_count;
    hyb->info.retained_v_nnz = hyb->v_nnz;
    hyb->info.retained_incidence_taps = hyb->c_nnz;
    hyb->info.retained_exceptions = hyb->e_nnz;
    hyb->info.total_retained_parameters = (uint64_t)hyb->u_nnz + hyb->v_nnz + hyb->c_nnz + hyb->e_nnz;
    hyb->info.selected_candidate = best->kind;
    hyb->info.compile_multiplications = num_cnt.multiplications;
    hyb->info.compile_additions = num_cnt.additions;
    hyb->info.compile_numerator_transform_ops = num_cnt.total_scalar_ops;
    hyb->info.compile_residual_transform_ops = res_transform_ops;
    hyb->info.compile_mode_and_peel_ops = peel_ops;
    hyb->info.compile_full_discovery_ops = num_cnt.total_scalar_ops + res_transform_ops + peel_ops;

    for (int ci = 0; ci < 4; ci++) free_hybrid_candidate(cands[ci]);
    free(d_mat); free(col_buf); free(d_v); free(rt_v); free(v_cand); free(mht); free(fht);

    if (out_info) *out_info = hyb->info;
    *out_hybrid = hyb;
    return MM_OK;

fail_cands:
    free_hybrid_candidate(&cand_full);
    free_hybrid_candidate(&cand_row_inc);
    free_hybrid_candidate(&cand_pure_inc);
    free_hybrid_candidate(&cand_pure_add);
    free(d_mat); free(col_buf); free(d_v); free(rt_v); free(v_cand); free(mht); free(fht);
    return st;
}

MM_API void hybrid_incidence_additive_destroy_c11(BlindHybridDecomposition *hybrid) {
    if (!hybrid) return;
    free(hybrid->u_first_row);
    free(hybrid->u_rel_sign);
    free(hybrid->u_vec);
    free(hybrid->v_vec);
    free(hybrid->c_row_ptr);
    free(hybrid->c_col_idx);
    free(hybrid->c_values);
    free(hybrid->c_values_128);
    free(hybrid->e_row_ptr);
    free(hybrid->e_col_idx);
    free(hybrid->e_values);
    free(hybrid);
}

MM_API int32_t recovery_compile_v1(
    const void *rust_src,
    uint32_t d,
    uint32_t rows,
    uint32_t cols,
    const int64_t *a_mat,
    uint32_t directions,
    mm_rust_hybrid_builder_fn build_fn,
    void **out_rust_plan
) {
    HyperplaneIncidenceSource *cs = NULL;
    BlindHybridDecomposition *p = NULL;
    uint32_t n = 1u;
    if (!out_rust_plan) return -1;
    *out_rust_plan = NULL;
    if (!rust_src || !a_mat || rows == 0u || !build_fn || d < 1u || d > 7u) return -1;
    for (uint32_t i = 0u; i < d; ++i) n *= 5u;
    if (n != cols || rows > (UINT32_MAX / n)) return -1;
    int32_t rc = (int32_t)hyperplane_incidence_create_c11(d, &cs);
    if (rc != MM_OK) return -100 - rc;
    rc = (int32_t)compile_hybrid_incidence_additive_c11(cs, rows, a_mat, directions, &p, NULL);
    if (rc != MM_OK) {
        rc = -200 - rc;
    } else if (!p->all_params_fit_i64) {
        rc = -300;
    } else {
        rc = build_fn(
            rust_src,
            rows,
            p->u_vec,
            p->v_vec,
            p->c_row_ptr,
            p->c_col_idx,
            p->c_values,
            p->c_denom,
            p->e_row_ptr,
            p->e_col_idx,
            p->e_values,
            out_rust_plan
        );
    }
    if (p) hybrid_incidence_additive_destroy_c11(p);
    hyperplane_incidence_destroy_c11(cs);
    return rc;
}

MM_API int matmul_hybrid_incidence_additive_c11(
    const BlindHybridDecomposition *hybrid,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!hybrid || !b_mat || !out_mat || p_cols == 0u) return MM_BAD_ARGUMENT;

    uint32_t m = hybrid->m_rows;
    uint32_t n = hybrid->n_cols;
    uint64_t P = p_cols;

    if (counters) {
        uint64_t muls = 0u, adds = 0u, divs = 0u;
        if (hybrid->has_incidence) {
            adds += hybrid->src->response_adds_per_vec * P;
        }
        if (hybrid->has_u) {
            if (!hybrid->has_incidence) adds += (uint64_t)(n - 1u) * P;
            muls += (uint64_t)hybrid->u_unique_count * P;
        }
        if (hybrid->has_v) {
            muls += (uint64_t)hybrid->v_nnz * P;
            if (hybrid->v_nnz > 1u) adds += (uint64_t)(hybrid->v_nnz - 1u) * P;
            adds += (uint64_t)hybrid->u_nnz * P;
        }
        if (hybrid->has_incidence) {
            uint64_t active_c = 0u, c_adds = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t k_i = hybrid->c_row_ptr[i + 1u] - hybrid->c_row_ptr[i];
                if (k_i == 0u) continue;
                active_c++;
                int prior = (hybrid->u_vec[i] != 0) || hybrid->has_v;
                c_adds += (uint64_t)(prior ? k_i : (k_i - 1u)) * P;
            }
            muls += (uint64_t)hybrid->c_nnz * P;
            adds += c_adds;
            if (hybrid->c_denom != 1) divs += active_c * P;
        }
        if (hybrid->e_nnz > 0u) {
            uint64_t e_adds = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t k_i = hybrid->e_row_ptr[i + 1u] - hybrid->e_row_ptr[i];
                if (k_i == 0u) continue;
                int prior = (hybrid->u_vec[i] != 0) || hybrid->has_v || (hybrid->c_row_ptr[i + 1u] > hybrid->c_row_ptr[i]);
                e_adds += (uint64_t)(prior ? k_i : (k_i - 1u)) * P;
            }
            muls += (uint64_t)hybrid->e_nnz * P;
            adds += e_adds;
        }
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)n * (size_t)p_cols);
    if (max_b == 0ULL || (!hybrid->has_u && !hybrid->has_v && !hybrid->has_incidence && hybrid->e_nnz == 0u)) {
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = hybrid->max_row_bound_bits + mm_bitlen64(max_b);
    uint64_t fast_b_bound = (uint64_t)(INT64_MAX / (4ULL * (uint64_t)n));

    /* Fast certified int64_t execution lane */
    if (hybrid->all_params_fit_i64 && max_b <= fast_b_bound && req_bits <= 62u) {
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));

        int64_t *z_mat = NULL;
        if (hybrid->has_incidence) {
            z_mat = (int64_t *)malloc((size_t)n * (size_t)p_cols * sizeof(int64_t));
            if (!z_mat) return MM_ALLOCATION_FAILED;
            int st = radix5_pruned_incidence_panel_c11(hybrid->src, p_cols, b_mat, z_mat, NULL);
            if (st != MM_OK) {
                free(z_mat);
                return st;
            }
        }

        if (hybrid->has_u) {
            int64_t *sum_b_alloc = NULL;
            const int64_t *sum_b = NULL;
            if (hybrid->has_incidence) {
                sum_b = z_mat; /* Row 0 of Z = R*B is already 1^T B */
            } else {
                sum_b_alloc = (int64_t *)malloc((size_t)p_cols * sizeof(int64_t));
                if (!sum_b_alloc) { free(z_mat); return MM_ALLOCATION_FAILED; }
                memcpy(sum_b_alloc, b_mat, (size_t)p_cols * sizeof(int64_t));
                for (uint32_t k = 1u; k < n; k++) {
                    const int64_t * __restrict br = b_mat + (size_t)k * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) sum_b_alloc[j] += br[j];
                }
                sum_b = sum_b_alloc;
            }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t ui = hybrid->u_vec[i];
                if (ui == 0) continue;
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                uint32_t ref_i = hybrid->u_first_row[i];
                if (ref_i == i) {
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = ui * sum_b[j];
                } else {
                    const int64_t * __restrict ref_r = out_mat + (size_t)ref_i * p_cols;
                    if (hybrid->u_rel_sign[i] > 0) {
                        memcpy(out_r, ref_r, (size_t)p_cols * sizeof(int64_t));
                    } else {
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = -ref_r[j];
                    }
                }
            }
            free(sum_b_alloc);
        }

        if (hybrid->has_v) {
            int64_t *vb = (int64_t *)calloc(p_cols, sizeof(int64_t));
            if (!vb) { free(z_mat); return MM_ALLOCATION_FAILED; }
            for (uint32_t k = 0u; k < n; k++) {
                int64_t vk = hybrid->v_vec[k];
                if (vk != 0) {
                    const int64_t * __restrict br = b_mat + (size_t)k * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) vb[j] += vk * br[j];
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                if (hybrid->u_vec[i] != 0) {
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += vb[j];
                } else {
                    memcpy(out_r, vb, (size_t)p_cols * sizeof(int64_t));
                }
            }
            free(vb);
        }

        if (hybrid->has_incidence) {
            int64_t denom = hybrid->c_denom;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t beg = hybrid->c_row_ptr[i];
                uint32_t end = hybrid->c_row_ptr[i + 1u];
                if (beg == end) continue;
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                if ((hybrid->u_vec[i] != 0) || hybrid->has_v) {
                    for (uint32_t idx = beg; idx < end; idx++) {
                        int64_t ck = hybrid->c_values[idx];
                        const int64_t * __restrict zk = z_mat + (size_t)hybrid->c_col_idx[idx] * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += ck * zk[j];
                    }
                } else {
                    int64_t c0 = hybrid->c_values[beg];
                    const int64_t * __restrict z0 = z_mat + (size_t)hybrid->c_col_idx[beg] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = c0 * z0[j];
                    for (uint32_t idx = beg + 1u; idx < end; idx++) {
                        int64_t ck = hybrid->c_values[idx];
                        const int64_t * __restrict zk = z_mat + (size_t)hybrid->c_col_idx[idx] * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += ck * zk[j];
                    }
                    if (denom != 1) {
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] /= denom;
                    }
                }
            }
            free(z_mat);
        }

        if (hybrid->e_nnz > 0u) {
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t beg = hybrid->e_row_ptr[i];
                uint32_t end = hybrid->e_row_ptr[i + 1u];
                if (beg == end) continue;
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                int prior = (hybrid->u_vec[i] != 0) || hybrid->has_v || (hybrid->c_row_ptr[i + 1u] > hybrid->c_row_ptr[i]);
                uint32_t start_idx = beg;
                if (!prior) {
                    int64_t w0 = hybrid->e_values[beg];
                    const int64_t * __restrict br0 = b_mat + (size_t)hybrid->e_col_idx[beg] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = w0 * br0[j];
                    start_idx = beg + 1u;
                }
                for (uint32_t idx = start_idx; idx < end; idx++) {
                    int64_t w = hybrid->e_values[idx];
                    const int64_t * __restrict br = b_mat + (size_t)hybrid->e_col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += w * br[j];
                }
            }
        }
        return MM_OK;
    }

    /* Exact 128-bit / 256-bit execution lane for full-range 64-bit operands */
    {
        mm_i128 *z_mat_128 = NULL;
        if (hybrid->has_incidence) {
            z_mat_128 = (mm_i128 *)malloc((size_t)n * (size_t)p_cols * sizeof(mm_i128));
            if (!z_mat_128) return MM_ALLOCATION_FAILED;
            int st = radix5_pruned_incidence_panel_i128(hybrid->src, p_cols, b_mat, z_mat_128, NULL);
            if (st != MM_OK) { free(z_mat_128); return st; }
        }

        if (req_bits <= 125u) {
            mm_i128 *acc_mat = (mm_i128 *)calloc((size_t)m * (size_t)p_cols, sizeof(mm_i128));
            if (!acc_mat) { free(z_mat_128); return MM_ALLOCATION_FAILED; }

            if (hybrid->has_u) {
                mm_i128 *sum_b_alloc = NULL;
                const mm_i128 *sum_b = NULL;
                if (hybrid->has_incidence) {
                    sum_b = z_mat_128;
                } else {
                    sum_b_alloc = (mm_i128 *)calloc(p_cols, sizeof(mm_i128));
                    if (!sum_b_alloc) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                    for (uint32_t k = 0u; k < n; k++) {
                        const int64_t *br = b_mat + (size_t)k * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            sum_b_alloc[j] = mm_i128_add(sum_b_alloc[j], mm_i128_from_i64(br[j]));
                        }
                    }
                    sum_b = sum_b_alloc;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    int64_t ui = hybrid->u_vec[i];
                    if (ui == 0) continue;
                    mm_i128 *out_r = acc_mat + (size_t)i * p_cols;
                    uint32_t ref_i = hybrid->u_first_row[i];
                    if (ref_i == i) {
                        mm_i128 ui128 = mm_i128_from_i64(ui);
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i128_mul(ui128, sum_b[j]);
                    } else {
                        const mm_i128 *ref_r = acc_mat + (size_t)ref_i * p_cols;
                        if (hybrid->u_rel_sign[i] > 0) {
                            memcpy(out_r, ref_r, (size_t)p_cols * sizeof(mm_i128));
                        } else {
                            for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i128_neg(ref_r[j]);
                        }
                    }
                }
                free(sum_b_alloc);
            }

            if (hybrid->has_v) {
                mm_i128 *vb = (mm_i128 *)calloc(p_cols, sizeof(mm_i128));
                if (!vb) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                for (uint32_t k = 0u; k < n; k++) {
                    int64_t vk = hybrid->v_vec[k];
                    if (vk != 0) {
                        const int64_t *br = b_mat + (size_t)k * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            vb[j] = mm_i128_add(vb[j], mm_i128_mul_i64(vk, br[j]));
                        }
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    mm_i128 *out_r = acc_mat + (size_t)i * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i128_add(out_r[j], vb[j]);
                }
                free(vb);
            }

            if (hybrid->has_incidence) {
                int64_t denom = hybrid->c_denom;
                mm_i128 *inc_row = (denom != 1) ? (mm_i128 *)malloc((size_t)p_cols * sizeof(mm_i128)) : NULL;
                if (denom != 1 && !inc_row) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->c_row_ptr[i];
                    uint32_t end = hybrid->c_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i128 *out_r = acc_mat + (size_t)i * p_cols;
                    if (denom == 1) {
                        for (uint32_t idx = beg; idx < end; idx++) {
                            mm_i128 ck = hybrid->c_values_128[idx];
                            const mm_i128 *zk = z_mat_128 + (size_t)hybrid->c_col_idx[idx] * p_cols;
                            for (uint32_t j = 0u; j < p_cols; j++) {
                                out_r[j] = mm_i128_add(out_r[j], mm_i128_mul(ck, zk[j]));
                            }
                        }
                    } else {
                        memset(inc_row, 0, (size_t)p_cols * sizeof(mm_i128));
                        for (uint32_t idx = beg; idx < end; idx++) {
                            mm_i128 ck = hybrid->c_values_128[idx];
                            const mm_i128 *zk = z_mat_128 + (size_t)hybrid->c_col_idx[idx] * p_cols;
                            for (uint32_t j = 0u; j < p_cols; j++) {
                                inc_row[j] = mm_i128_add(inc_row[j], mm_i128_mul(ck, zk[j]));
                            }
                        }
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            mm_i128 qv = mm_i128_zero();
                            mm_i128_divmod_pos_i64(inc_row[j], denom, &qv, NULL);
                            out_r[j] = mm_i128_add(out_r[j], qv);
                        }
                    }
                }
                free(inc_row);
            }

            if (hybrid->e_nnz > 0u) {
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->e_row_ptr[i];
                    uint32_t end = hybrid->e_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i128 *out_r = acc_mat + (size_t)i * p_cols;
                    for (uint32_t idx = beg; idx < end; idx++) {
                        int64_t w = hybrid->e_values[idx];
                        const int64_t *br = b_mat + (size_t)hybrid->e_col_idx[idx] * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            out_r[j] = mm_i128_add(out_r[j], mm_i128_mul_i64(w, br[j]));
                        }
                    }
                }
            }

            int st_conv = MM_OK;
            for (size_t idx = 0u; idx < (size_t)m * (size_t)p_cols; idx++) {
                if (mm_i128_to_i64_checked(acc_mat[idx], &out_mat[idx]) != MM_OK) {
                    st_conv = MM_ERR_OVERFLOW;
                    break;
                }
            }
            free(acc_mat);
            free(z_mat_128);
            return st_conv;
        }

        /* 256-bit fallback when both A and B sit near 2^62 simultaneously */
        {
            mm_i256 *acc_mat = (mm_i256 *)calloc((size_t)m * (size_t)p_cols, sizeof(mm_i256));
            if (!acc_mat) { free(z_mat_128); return MM_ALLOCATION_FAILED; }

            if (hybrid->has_u) {
                mm_i128 *sum_b_alloc = NULL;
                const mm_i128 *sum_b = NULL;
                if (hybrid->has_incidence) {
                    sum_b = z_mat_128;
                } else {
                    sum_b_alloc = (mm_i128 *)calloc(p_cols, sizeof(mm_i128));
                    if (!sum_b_alloc) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                    for (uint32_t k = 0u; k < n; k++) {
                        const int64_t *br = b_mat + (size_t)k * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            sum_b_alloc[j] = mm_i128_add(sum_b_alloc[j], mm_i128_from_i64(br[j]));
                        }
                    }
                    sum_b = sum_b_alloc;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    int64_t ui = hybrid->u_vec[i];
                    if (ui == 0) continue;
                    mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                    uint32_t ref_i = hybrid->u_first_row[i];
                    if (ref_i == i) {
                        mm_i128 ui128 = mm_i128_from_i64(ui);
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            out_r[j] = mm_i256_mul_i128(ui128, sum_b[j]);
                        }
                    } else {
                        const mm_i256 *ref_r = acc_mat + (size_t)ref_i * p_cols;
                        if (hybrid->u_rel_sign[i] > 0) {
                            memcpy(out_r, ref_r, (size_t)p_cols * sizeof(mm_i256));
                        } else {
                            for (uint32_t j = 0u; j < p_cols; j++) {
                                out_r[j] = mm_i256_neg(ref_r[j]);
                            }
                        }
                    }
                }
                free(sum_b_alloc);
            }

            if (hybrid->has_v) {
                mm_i256 *vb = (mm_i256 *)calloc(p_cols, sizeof(mm_i256));
                if (!vb) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                for (uint32_t k = 0u; k < n; k++) {
                    int64_t vk = hybrid->v_vec[k];
                    if (vk != 0) {
                        mm_i128 vk128 = mm_i128_from_i64(vk);
                        const int64_t *br = b_mat + (size_t)k * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            vb[j] = mm_i256_add(vb[j], mm_i256_mul_i128(vk128, mm_i128_from_i64(br[j])));
                        }
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i256_add(out_r[j], vb[j]);
                }
                free(vb);
            }

            if (hybrid->has_incidence) {
                int64_t denom = hybrid->c_denom;
                mm_i256 *inc_row = (denom != 1) ? (mm_i256 *)malloc((size_t)p_cols * sizeof(mm_i256)) : NULL;
                if (denom != 1 && !inc_row) { free(acc_mat); free(z_mat_128); return MM_ALLOCATION_FAILED; }
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->c_row_ptr[i];
                    uint32_t end = hybrid->c_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                    if (denom == 1) {
                        for (uint32_t idx = beg; idx < end; idx++) {
                            mm_i128 ck = hybrid->c_values_128[idx];
                            const mm_i128 *zk = z_mat_128 + (size_t)hybrid->c_col_idx[idx] * p_cols;
                            for (uint32_t j = 0u; j < p_cols; j++) {
                                out_r[j] = mm_i256_add(out_r[j], mm_i256_mul_i128(ck, zk[j]));
                            }
                        }
                    } else {
                        memset(inc_row, 0, (size_t)p_cols * sizeof(mm_i256));
                        for (uint32_t idx = beg; idx < end; idx++) {
                            mm_i128 ck = hybrid->c_values_128[idx];
                            const mm_i128 *zk = z_mat_128 + (size_t)hybrid->c_col_idx[idx] * p_cols;
                            for (uint32_t j = 0u; j < p_cols; j++) {
                                inc_row[j] = mm_i256_add(inc_row[j], mm_i256_mul_i128(ck, zk[j]));
                            }
                        }
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            out_r[j] = mm_i256_add(out_r[j], mm_i256_div_pos_i64(inc_row[j], denom));
                        }
                    }
                }
                free(inc_row);
            }

            if (hybrid->e_nnz > 0u) {
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->e_row_ptr[i];
                    uint32_t end = hybrid->e_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                    for (uint32_t idx = beg; idx < end; idx++) {
                        mm_i128 w128 = mm_i128_from_i64(hybrid->e_values[idx]);
                        const int64_t *br = b_mat + (size_t)hybrid->e_col_idx[idx] * p_cols;
                        for (uint32_t j = 0u; j < p_cols; j++) {
                            out_r[j] = mm_i256_add(out_r[j], mm_i256_mul_i128(w128, mm_i128_from_i64(br[j])));
                        }
                    }
                }
            }

            int st_conv = MM_OK;
            for (size_t idx = 0u; idx < (size_t)m * (size_t)p_cols; idx++) {
                if (mm_i256_to_i64_checked(acc_mat[idx], &out_mat[idx]) != MM_OK) {
                    st_conv = MM_ERR_OVERFLOW;
                    break;
                }
            }
            free(acc_mat);
            free(z_mat_128);
            return st_conv;
        }
    }
}

/* ---------- Exact O(N^2 log N) Adjoint / Transpose Product: Out[N x P] = A^T * G[M x P] ---------- */

static int transpose_incidence_response_i256(
    const HyperplaneIncidenceSource *src,
    const mm_i256 *z_vec,
    mm_i256 *out_vec
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;

    mm_i256 *active = (mm_i256 *)calloc((size_t)(2u * q) * 5u, sizeof(mm_i256));
    uint8_t *present = (uint8_t *)calloc(2u * q, sizeof(uint8_t));
    if (!active || !present) {
        free(active); free(present);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t k = 0u; k < n; k++) {
        mm_i256 coeff = z_vec[k];
        if ((coeff.w[0] | coeff.w[1] | coeff.w[2] | coeff.w[3]) != 0ULL) {
            uint32_t a = src->coord_p[k];
            uint32_t t = src->coord_t[k];
            uint32_t slot = (5u - t) % 5u;
            active[a * 5u + slot] = mm_i256_add(active[a * 5u + slot], coeff);
            present[a] = 1u;
        }
    }

    if (d == 1u) {
        mm_i256 b0 = active[0];
        if (!present[1]) {
            for (uint32_t a = 0u; a < 5u; a++) out_vec[a] = b0;
        } else {
            for (uint32_t a = 0u; a < 5u; a++) {
                out_vec[a] = mm_i256_add(b0, active[5u + ((5u - a) % 5u)]);
            }
        }
        free(active); free(present);
        return MM_OK;
    }

    mm_i256 *sub_cur = (mm_i256 *)calloc((size_t)q * 5u, sizeof(mm_i256));
    mm_i256 *sub_nxt = (mm_i256 *)calloc((size_t)q * 5u, sizeof(mm_i256));
    mm_i256 *res0    = (mm_i256 *)calloc((size_t)q * 5u, sizeof(mm_i256));
    mm_i256 *res1    = (mm_i256 *)calloc((size_t)q * 5u, sizeof(mm_i256));
    uint8_t *p_cur   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_nxt   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res0  = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res1  = (uint8_t *)calloc(q, sizeof(uint8_t));

    if (!sub_cur || !sub_nxt || !res0 || !res1 || !p_cur || !p_nxt || !p_res0 || !p_res1) {
        free(active); free(present);
        free(sub_cur); free(sub_nxt); free(res0); free(res1);
        free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t half = 0u; half < 2u; half++) {
        uint32_t base_off = half * q;
        int only_slot0 = (half == 0u) ? 1 : 0;
        memcpy(sub_cur, active + (size_t)base_off * 5u, (size_t)q * 5u * sizeof(mm_i256));
        memcpy(p_cur, present + base_off, (size_t)q * sizeof(uint8_t));

        uint32_t stride = 1u;
        for (uint32_t stg = 0u; stg < d - 1u; stg++) {
            int is_last = only_slot0 && (stg == d - 2u);
            memset(sub_nxt, 0, (size_t)q * 5u * sizeof(mm_i256));
            memset(p_nxt, 0, (size_t)q * sizeof(uint8_t));

            for (uint32_t start = 0u; start < q; start += 5u * stride) {
                for (uint32_t off = 0u; off < stride; off++) {
                    uint32_t b = start + off;
                    uint8_t any_p = 0u;
                    for (uint32_t k = 0u; k < 5u; k++) {
                        if (p_cur[b + k * stride]) { any_p = 1u; break; }
                    }
                    if (!any_p) continue;

                    for (uint32_t a = 0u; a < 5u; a++) {
                        uint32_t dst_idx = b + a * stride;
                        p_nxt[dst_idx] = 1u;
                        if (is_last) {
                            mm_i256 acc = mm_i256_zero();
                            for (uint32_t k = 0u; k < 5u; k++) {
                                uint32_t bi = b + k * stride;
                                if (p_cur[bi]) {
                                    uint32_t sl = (25u - (k * a) % 5u) % 5u;
                                    acc = mm_i256_add(acc, sub_cur[bi * 5u + sl]);
                                }
                            }
                            sub_nxt[dst_idx * 5u] = acc;
                        } else {
                            for (uint32_t t = 0u; t < 5u; t++) {
                                mm_i256 acc = mm_i256_zero();
                                for (uint32_t k = 0u; k < 5u; k++) {
                                    uint32_t bi = b + k * stride;
                                    if (p_cur[bi]) {
                                        uint32_t sl = (t + 25u - (k * a) % 5u) % 5u;
                                        acc = mm_i256_add(acc, sub_cur[bi * 5u + sl]);
                                    }
                                }
                                sub_nxt[dst_idx * 5u + t] = acc;
                            }
                        }
                    }
                }
            }
            memcpy(sub_cur, sub_nxt, (size_t)q * 5u * sizeof(mm_i256));
            memcpy(p_cur, p_nxt, (size_t)q * sizeof(uint8_t));
            stride *= 5u;
        }

        if (half == 0u) {
            memcpy(res0, sub_cur, (size_t)q * 5u * sizeof(mm_i256));
            memcpy(p_res0, p_cur, (size_t)q * sizeof(uint8_t));
        } else {
            memcpy(res1, sub_cur, (size_t)q * 5u * sizeof(mm_i256));
            memcpy(p_res1, p_cur, (size_t)q * sizeof(uint8_t));
        }
    }

    for (uint32_t off = 0u; off < q; off++) {
        for (uint32_t a = 0u; a < 5u; a++) {
            uint32_t idx = off + a * q;
            mm_i256 v0 = p_res0[off] ? res0[off * 5u] : mm_i256_zero();
            mm_i256 v1 = p_res1[off] ? res1[off * 5u + ((5u - a) % 5u)] : mm_i256_zero();
            out_vec[idx] = mm_i256_add(v0, v1);
        }
    }

    free(active); free(present);
    free(sub_cur); free(sub_nxt); free(res0); free(res1);
    free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
    return MM_OK;
}

static int transpose_incidence_panel_i64(
    const HyperplaneIncidenceSource *src,
    uint32_t wp,
    const int64_t *w_panel,
    uint32_t ld_w,
    const uint8_t *coord_active,
    int64_t *out_panel,
    uint32_t ld_out,
    uint64_t *out_adds_per_col
) {
    uint32_t d = src->dimension;
    uint32_t n = src->n;
    uint32_t q = src->q;
    uint64_t ops = 0u;

    int64_t *active  = (int64_t *)calloc((size_t)(2u * q) * 5u * wp, sizeof(int64_t));
    uint8_t *present = (uint8_t *)calloc(2u * q, sizeof(uint8_t));
    uint8_t *slot_nz = (uint8_t *)calloc((size_t)(2u * q) * 5u, sizeof(uint8_t));
    if (!active || !present || !slot_nz) {
        free(active); free(present); free(slot_nz);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t k = 0u; k < n; k++) {
        if (!coord_active[k]) continue;
        uint32_t a = src->coord_p[k];
        uint32_t t = src->coord_t[k];
        uint32_t slot = (5u - t) % 5u;
        size_t s_idx = (size_t)a * 5u + slot;
        int64_t *dst = active + s_idx * wp;
        const int64_t *src_r = w_panel + (size_t)k * ld_w;
        if (!slot_nz[s_idx]) {
            memcpy(dst, src_r, (size_t)wp * sizeof(int64_t));
            slot_nz[s_idx] = 1u;
        } else {
            for (uint32_t j = 0u; j < wp; j++) dst[j] += src_r[j];
            ops++;
        }
        present[a] = 1u;
    }
    free(slot_nz);

    if (d == 1u) {
        const int64_t *b0 = active;
        if (!present[1]) {
            for (uint32_t a = 0u; a < 5u; a++) {
                memcpy(out_panel + (size_t)a * ld_out, b0, (size_t)wp * sizeof(int64_t));
            }
        } else {
            for (uint32_t a = 0u; a < 5u; a++) {
                const int64_t *b1 = active + (size_t)(5u + ((5u - a) % 5u)) * wp;
                int64_t *dst = out_panel + (size_t)a * ld_out;
                if (!present[0]) {
                    memcpy(dst, b1, (size_t)wp * sizeof(int64_t));
                } else {
                    for (uint32_t j = 0u; j < wp; j++) dst[j] = b0[j] + b1[j];
                    ops++;
                }
            }
        }
        free(active); free(present);
        if (out_adds_per_col) *out_adds_per_col = ops;
        return MM_OK;
    }

    int64_t *sub_cur = (int64_t *)calloc((size_t)q * 5u * wp, sizeof(int64_t));
    int64_t *sub_nxt = (int64_t *)calloc((size_t)q * 5u * wp, sizeof(int64_t));
    int64_t *res0    = (int64_t *)calloc((size_t)q * 5u * wp, sizeof(int64_t));
    int64_t *res1    = (int64_t *)calloc((size_t)q * 5u * wp, sizeof(int64_t));
    uint8_t *p_cur   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_nxt   = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res0  = (uint8_t *)calloc(q, sizeof(uint8_t));
    uint8_t *p_res1  = (uint8_t *)calloc(q, sizeof(uint8_t));

    if (!sub_cur || !sub_nxt || !res0 || !res1 || !p_cur || !p_nxt || !p_res0 || !p_res1) {
        free(active); free(present);
        free(sub_cur); free(sub_nxt); free(res0); free(res1);
        free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t half = 0u; half < 2u; half++) {
        uint32_t base_off = half * q;
        int only_slot0 = (half == 0u) ? 1 : 0;
        memcpy(sub_cur, active + (size_t)base_off * 5u * wp, (size_t)q * 5u * wp * sizeof(int64_t));
        memcpy(p_cur, present + base_off, (size_t)q * sizeof(uint8_t));

        uint32_t stride = 1u;
        for (uint32_t stg = 0u; stg < d - 1u; stg++) {
            int is_last = only_slot0 && (stg == d - 2u);
            memset(sub_nxt, 0, (size_t)q * 5u * wp * sizeof(int64_t));
            memset(p_nxt, 0, (size_t)q * sizeof(uint8_t));

            for (uint32_t start = 0u; start < q; start += 5u * stride) {
                for (uint32_t off = 0u; off < stride; off++) {
                    uint32_t b = start + off;
                    uint8_t any_p = 0u;
                    for (uint32_t k = 0u; k < 5u; k++) {
                        if (p_cur[b + k * stride]) { any_p = 1u; break; }
                    }
                    if (!any_p) continue;

                    for (uint32_t a = 0u; a < 5u; a++) {
                        uint32_t dst_idx = b + a * stride;
                        p_nxt[dst_idx] = 1u;
                        if (is_last) {
                            int64_t *dst = sub_nxt + (size_t)(dst_idx * 5u) * wp;
                            int first = 1;
                            for (uint32_t k = 0u; k < 5u; k++) {
                                uint32_t bi = b + k * stride;
                                if (p_cur[bi]) {
                                    uint32_t sl = (25u - (k * a) % 5u) % 5u;
                                    const int64_t *sr = sub_cur + (size_t)(bi * 5u + sl) * wp;
                                    if (first) {
                                        memcpy(dst, sr, (size_t)wp * sizeof(int64_t));
                                        first = 0;
                                    } else {
                                        for (uint32_t j = 0u; j < wp; j++) dst[j] += sr[j];
                                        ops++;
                                    }
                                }
                            }
                        } else {
                            for (uint32_t t = 0u; t < 5u; t++) {
                                int64_t *dst = sub_nxt + (size_t)(dst_idx * 5u + t) * wp;
                                int first = 1;
                                for (uint32_t k = 0u; k < 5u; k++) {
                                    uint32_t bi = b + k * stride;
                                    if (p_cur[bi]) {
                                        uint32_t sl = (t + 25u - (k * a) % 5u) % 5u;
                                        const int64_t *sr = sub_cur + (size_t)(bi * 5u + sl) * wp;
                                        if (first) {
                                            memcpy(dst, sr, (size_t)wp * sizeof(int64_t));
                                            first = 0;
                                        } else {
                                            for (uint32_t j = 0u; j < wp; j++) dst[j] += sr[j];
                                            ops++;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            memcpy(sub_cur, sub_nxt, (size_t)q * 5u * wp * sizeof(int64_t));
            memcpy(p_cur, p_nxt, (size_t)q * sizeof(uint8_t));
            stride *= 5u;
        }

        if (half == 0u) {
            memcpy(res0, sub_cur, (size_t)q * 5u * wp * sizeof(int64_t));
            memcpy(p_res0, p_cur, (size_t)q * sizeof(uint8_t));
        } else {
            memcpy(res1, sub_cur, (size_t)q * 5u * wp * sizeof(int64_t));
            memcpy(p_res1, p_cur, (size_t)q * sizeof(uint8_t));
        }
    }

    for (uint32_t off = 0u; off < q; off++) {
        for (uint32_t a = 0u; a < 5u; a++) {
            uint32_t idx = off + a * q;
            int64_t *dst = out_panel + (size_t)idx * ld_out;
            if (!p_res0[off] && !p_res1[off]) {
                memset(dst, 0, (size_t)wp * sizeof(int64_t));
            } else if (!p_res1[off]) {
                memcpy(dst, res0 + (size_t)(off * 5u) * wp, (size_t)wp * sizeof(int64_t));
            } else if (!p_res0[off]) {
                memcpy(dst, res1 + (size_t)(off * 5u + ((5u - a) % 5u)) * wp, (size_t)wp * sizeof(int64_t));
            } else {
                const int64_t *r0 = res0 + (size_t)(off * 5u) * wp;
                const int64_t *r1 = res1 + (size_t)(off * 5u + ((5u - a) % 5u)) * wp;
                for (uint32_t j = 0u; j < wp; j++) dst[j] = r0[j] + r1[j];
                ops++;
            }
        }
    }

    free(active); free(present);
    free(sub_cur); free(sub_nxt); free(res0); free(res1);
    free(p_cur); free(p_nxt); free(p_res0); free(p_res1);
    if (out_adds_per_col) *out_adds_per_col = ops;
    return MM_OK;
}

MM_API int matmul_hybrid_transpose_c11(
    const BlindHybridDecomposition *hybrid,
    uint32_t p_cols,
    const int64_t *g_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!hybrid || !g_mat || !out_mat || p_cols == 0u) return MM_BAD_ARGUMENT;

    uint32_t m = hybrid->m_rows;
    uint32_t n = hybrid->n_cols;
    uint64_t P = p_cols;
    uint64_t max_g = mm_max_abs_i64(g_mat, (size_t)m * (size_t)p_cols);

    uint8_t *coord_active = NULL;
    uint64_t active_c_cols = 0u;
    if (hybrid->has_incidence) {
        coord_active = (uint8_t *)calloc(n, sizeof(uint8_t));
        if (!coord_active) return MM_ALLOCATION_FAILED;
        for (uint32_t idx = 0u; idx < hybrid->c_nnz; idx++) {
            uint32_t k = hybrid->c_col_idx[idx];
            if (!coord_active[k]) {
                coord_active[k] = 1u;
                active_c_cols++;
            }
        }
    }

    uint64_t rt_adds_per_col = 0u;
    if (hybrid->has_incidence && counters) {
        int64_t *dummy_w = (int64_t *)calloc(n, sizeof(int64_t));
        int64_t *dummy_o = (int64_t *)calloc(n, sizeof(int64_t));
        if (!dummy_w || !dummy_o) {
            free(dummy_w); free(dummy_o); free(coord_active);
            return MM_ALLOCATION_FAILED;
        }
        int st_d = transpose_incidence_panel_i64(hybrid->src, 1u, dummy_w, 1u, coord_active, dummy_o, 1u, &rt_adds_per_col);
        free(dummy_w);
        free(dummy_o);
        if (st_d != MM_OK) {
            free(coord_active);
            return st_d;
        }
    }

    if (counters) {
        uint64_t muls = 0u, adds = 0u, divs = 0u;
        if (hybrid->has_u) {
            muls += (uint64_t)hybrid->u_nnz * P;
            if (hybrid->u_nnz > 1u) adds += (uint64_t)(hybrid->u_nnz - 1u) * P;
        }
        if (hybrid->has_v) {
            if (m > 1u) adds += (uint64_t)(m - 1u) * P;
            muls += (uint64_t)hybrid->v_nnz * P;
            if (hybrid->has_u) adds += (uint64_t)hybrid->v_nnz * P;
        }
        if (hybrid->has_incidence) {
            muls += (uint64_t)hybrid->c_nnz * P;
            if (hybrid->c_nnz > active_c_cols) adds += ((uint64_t)hybrid->c_nnz - active_c_cols) * P;
            adds += rt_adds_per_col * P;
            if (hybrid->c_denom != 1) divs += (uint64_t)n * P;
            if (hybrid->has_u || hybrid->has_v) adds += (uint64_t)n * P;
        }
        if (hybrid->e_nnz > 0u) {
            muls += (uint64_t)hybrid->e_nnz * P;
            adds += (uint64_t)hybrid->e_nnz * P;
        }
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

    if (max_g == 0ULL || (!hybrid->has_u && !hybrid->has_v && !hybrid->has_incidence && hybrid->e_nnz == 0u)) {
        free(coord_active);
        memset(out_mat, 0, (size_t)n * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t m_log2 = mm_ceil_log2_u32(m + 1u);
    uint32_t req_bits = hybrid->max_row_bound_bits + mm_bitlen64(max_g) + m_log2;

    if (hybrid->all_params_fit_i64 && req_bits <= 61u) {
        memset(out_mat, 0, (size_t)n * (size_t)p_cols * sizeof(int64_t));

        if (hybrid->has_u) {
            int64_t *ug = (int64_t *)calloc(p_cols, sizeof(int64_t));
            if (!ug) { free(coord_active); return MM_ALLOCATION_FAILED; }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t ui = hybrid->u_vec[i];
                if (ui != 0) {
                    const int64_t *gr = g_mat + (size_t)i * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) ug[j] += ui * gr[j];
                }
            }
            for (uint32_t k = 0u; k < n; k++) {
                memcpy(out_mat + (size_t)k * p_cols, ug, (size_t)p_cols * sizeof(int64_t));
            }
            free(ug);
        }

        if (hybrid->has_v) {
            int64_t *sum_g = (int64_t *)calloc(p_cols, sizeof(int64_t));
            if (!sum_g) { free(coord_active); return MM_ALLOCATION_FAILED; }
            for (uint32_t i = 0u; i < m; i++) {
                const int64_t *gr = g_mat + (size_t)i * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) sum_g[j] += gr[j];
            }
            for (uint32_t k = 0u; k < n; k++) {
                int64_t vk = hybrid->v_vec[k];
                if (vk != 0) {
                    int64_t *out_r = out_mat + (size_t)k * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += vk * sum_g[j];
                }
            }
            free(sum_g);
        }

        if (hybrid->has_incidence) {
            uint32_t tile = (p_cols < 64u) ? p_cols : 64u;
            int64_t *w_panel  = (int64_t *)malloc((size_t)n * tile * sizeof(int64_t));
            int64_t *rt_panel = (int64_t *)malloc((size_t)n * tile * sizeof(int64_t));
            if (!w_panel || !rt_panel) {
                free(w_panel); free(rt_panel); free(coord_active);
                return MM_ALLOCATION_FAILED;
            }
            int64_t denom = hybrid->c_denom;
            for (uint32_t col0 = 0u; col0 < p_cols; col0 += tile) {
                uint32_t wp = ((p_cols - col0) < tile) ? (p_cols - col0) : tile;
                memset(w_panel, 0, (size_t)n * wp * sizeof(int64_t));
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->c_row_ptr[i];
                    uint32_t end = hybrid->c_row_ptr[i + 1u];
                    if (beg == end) continue;
                    const int64_t *gr = g_mat + (size_t)i * p_cols + col0;
                    for (uint32_t idx = beg; idx < end; idx++) {
                        int64_t ck = hybrid->c_values[idx];
                        int64_t *wr = w_panel + (size_t)hybrid->c_col_idx[idx] * wp;
                        for (uint32_t j = 0u; j < wp; j++) wr[j] += ck * gr[j];
                    }
                }
                int st_rt = transpose_incidence_panel_i64(
                    hybrid->src, wp, w_panel, wp, coord_active, rt_panel, wp, NULL
                );
                if (st_rt != MM_OK) {
                    free(w_panel); free(rt_panel); free(coord_active);
                    return st_rt;
                }
                for (uint32_t k = 0u; k < n; k++) {
                    int64_t *out_r = out_mat + (size_t)k * p_cols + col0;
                    const int64_t *rtr = rt_panel + (size_t)k * wp;
                    if (denom == 1) {
                        for (uint32_t j = 0u; j < wp; j++) out_r[j] += rtr[j];
                    } else {
                        for (uint32_t j = 0u; j < wp; j++) out_r[j] += (rtr[j] / denom);
                    }
                }
            }
            free(w_panel);
            free(rt_panel);
        }

        if (hybrid->e_nnz > 0u) {
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t beg = hybrid->e_row_ptr[i];
                uint32_t end = hybrid->e_row_ptr[i + 1u];
                if (beg == end) continue;
                const int64_t *gr = g_mat + (size_t)i * p_cols;
                for (uint32_t idx = beg; idx < end; idx++) {
                    int64_t w = hybrid->e_values[idx];
                    int64_t *out_r = out_mat + (size_t)hybrid->e_col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += w * gr[j];
                }
            }
        }

        free(coord_active);
        return MM_OK;
    }

    free(coord_active);

    /* Exact 256-bit wide fallback column-by-column (safe even when both A and G sit near 2^62) */
    {
        (void)mm_i256_from_i128;
        mm_i256 *acc_col = (mm_i256 *)malloc((size_t)n * sizeof(mm_i256));
        mm_i256 *w_col   = hybrid->has_incidence ? (mm_i256 *)malloc((size_t)n * sizeof(mm_i256)) : NULL;
        mm_i256 *rt_col  = hybrid->has_incidence ? (mm_i256 *)malloc((size_t)n * sizeof(mm_i256)) : NULL;
        if (!acc_col || (hybrid->has_incidence && (!w_col || !rt_col))) {
            free(acc_col); free(w_col); free(rt_col);
            return MM_ALLOCATION_FAILED;
        }

        int st_all = MM_OK;
        for (uint32_t j = 0u; j < p_cols; j++) {
            mm_i256 ug = mm_i256_zero();
            if (hybrid->has_u) {
                for (uint32_t i = 0u; i < m; i++) {
                    if (hybrid->u_vec[i] != 0) {
                        ug = mm_i256_add(ug, mm_i256_mul_i128(
                            mm_i128_from_i64(hybrid->u_vec[i]),
                            mm_i128_from_i64(g_mat[(size_t)i * p_cols + j])
                        ));
                    }
                }
            }
            for (uint32_t k = 0u; k < n; k++) acc_col[k] = ug;

            if (hybrid->has_v) {
                mm_i128 sum_g = mm_i128_zero();
                for (uint32_t i = 0u; i < m; i++) {
                    sum_g = mm_i128_add(sum_g, mm_i128_from_i64(g_mat[(size_t)i * p_cols + j]));
                }
                for (uint32_t k = 0u; k < n; k++) {
                    if (hybrid->v_vec[k] != 0) {
                        acc_col[k] = mm_i256_add(acc_col[k], mm_i256_mul_i128(
                            mm_i128_from_i64(hybrid->v_vec[k]), sum_g
                        ));
                    }
                }
            }

            if (hybrid->has_incidence) {
                for (uint32_t k = 0u; k < n; k++) w_col[k] = mm_i256_zero();
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->c_row_ptr[i];
                    uint32_t end = hybrid->c_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i128 gij = mm_i128_from_i64(g_mat[(size_t)i * p_cols + j]);
                    for (uint32_t idx = beg; idx < end; idx++) {
                        uint32_t ck_idx = hybrid->c_col_idx[idx];
                        w_col[ck_idx] = mm_i256_add(w_col[ck_idx], mm_i256_mul_i128(hybrid->c_values_128[idx], gij));
                    }
                }
                int st_rt = transpose_incidence_response_i256(hybrid->src, w_col, rt_col);
                if (st_rt != MM_OK) {
                    st_all = st_rt;
                    break;
                }
                int64_t denom = hybrid->c_denom;
                for (uint32_t k = 0u; k < n; k++) {
                    mm_i256 qv = (denom != 1) ? mm_i256_div_pos_i64(rt_col[k], denom) : rt_col[k];
                    acc_col[k] = mm_i256_add(acc_col[k], qv);
                }
            }

            if (hybrid->e_nnz > 0u) {
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t beg = hybrid->e_row_ptr[i];
                    uint32_t end = hybrid->e_row_ptr[i + 1u];
                    if (beg == end) continue;
                    mm_i128 gij = mm_i128_from_i64(g_mat[(size_t)i * p_cols + j]);
                    for (uint32_t idx = beg; idx < end; idx++) {
                        uint32_t ek_idx = hybrid->e_col_idx[idx];
                        acc_col[ek_idx] = mm_i256_add(acc_col[ek_idx], mm_i256_mul_i128(
                            mm_i128_from_i64(hybrid->e_values[idx]), gij
                        ));
                    }
                }
            }

            for (uint32_t k = 0u; k < n; k++) {
                if (mm_i256_to_i64_checked(acc_col[k], &out_mat[(size_t)k * p_cols + j]) != MM_OK) {
                    st_all = MM_ERR_OVERFLOW;
                    break;
                }
            }
            if (st_all != MM_OK) break;
        }

        free(acc_col);
        free(w_col);
        free(rt_col);
        return st_all;
    }
}

/* =========================================================================
 * Track 1.6: Universal Arbitrary-Dimension Boyer-Moore AdditivePlan Engine
 * ========================================================================= */

struct AdditivePlan {
    uint32_t  m_rows;
    uint32_t  k_cols;
    int       has_u;
    int       has_v;
    uint32_t  max_row_bound_bits;
    uint32_t  u_nnz;
    uint32_t  u_unique_count;
    uint32_t *u_first_row;
    int8_t   *u_rel_sign;
    uint32_t  v_nnz;
    int64_t  *u_vec;
    int64_t  *v_vec;
    uint32_t *e_row_ptr;
    uint32_t *e_col_idx;
    int64_t  *e_values;
    uint32_t  e_nnz;
    mm_additive_plan_info info;
};

MM_API int additive_plan_recover_c11(
    uint32_t m_rows,
    uint32_t k_cols,
    const int64_t *a_mat,
    AdditivePlan **out_plan,
    mm_additive_plan_info *out_info
) {
    if (!a_mat || !out_plan || m_rows == 0u || k_cols == 0u) return MM_BAD_ARGUMENT;
    *out_plan = NULL;

    int64_t  *u_vec = (int64_t *)calloc(m_rows, sizeof(int64_t));
    int64_t  *v_vec = (int64_t *)calloc(k_cols, sizeof(int64_t));
    uint32_t *u_first = (uint32_t *)malloc((size_t)m_rows * sizeof(uint32_t));
    int8_t   *u_rsgn  = (int8_t *)malloc((size_t)m_rows * sizeof(int8_t));
    mode_hash_table *mht = mode_ht_create(m_rows);

    if (!u_vec || !v_vec || !u_first || !u_rsgn || !mht) {
        free(u_vec); free(v_vec); free(u_first); free(u_rsgn); free(mht);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t e_nnz64 = 0ULL;
    uint64_t lower_bound = 0ULL;
    uint32_t ref_sel = 0u;
    uint32_t refs_tested = 0u;
    int st = recover_boyer_moore_additive_i64(
        m_rows, k_cols, a_mat, u_vec, v_vec,
        &e_nnz64, &lower_bound, &ref_sel, &refs_tested, NULL
    );
    if (st != MM_OK || e_nnz64 > (uint64_t)UINT32_MAX) {
        free(u_vec); free(v_vec); free(u_first); free(u_rsgn); free(mht);
        return (st != MM_OK) ? st : MM_ALLOCATION_FAILED;
    }

    uint32_t e_nnz = (uint32_t)e_nnz64;
    uint32_t *e_rptr = (uint32_t *)malloc((size_t)(m_rows + 1u) * sizeof(uint32_t));
    uint32_t *e_cidx = (uint32_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(uint32_t));
    int64_t  *e_vals = (int64_t *)malloc((e_nnz > 0u ? (size_t)e_nnz : 1u) * sizeof(int64_t));
    AdditivePlan *plan = (AdditivePlan *)calloc(1, sizeof(AdditivePlan));
    if (!e_rptr || !e_cidx || !e_vals || !plan) {
        free(e_rptr); free(e_cidx); free(e_vals); free(plan);
        free(u_vec); free(v_vec); free(u_first); free(u_rsgn); free(mht);
        return MM_ALLOCATION_FAILED;
    }

    uint32_t e_pos = 0u;
    int fallback_raw = 0;
    for (uint32_t i = 0u; i < m_rows && !fallback_raw; i++) {
        e_rptr[i] = e_pos;
        const int64_t *ar = a_mat + (size_t)i * k_cols;
        mm_i128 ui128 = mm_i128_from_i64(u_vec[i]);
        for (uint32_t l = 0u; l < k_cols; l++) {
            mm_i128 r128 = mm_i128_sub(mm_i128_sub(mm_i128_from_i64(ar[l]), ui128), mm_i128_from_i64(v_vec[l]));
            int64_t rv = 0;
            if (mm_i128_to_i64_checked(r128, &rv) != MM_OK) {
                fallback_raw = 1;
                break;
            }
            mm_i128 recon = mm_i128_add(mm_i128_add(ui128, mm_i128_from_i64(v_vec[l])), mm_i128_from_i64(rv));
            if (!mm_i128_eq(recon, mm_i128_from_i64(ar[l]))) {
                fallback_raw = 1;
                break;
            }
            if (rv != 0) {
                if (e_pos >= e_nnz) {
                    fallback_raw = 1;
                    break;
                }
                e_cidx[e_pos] = l;
                e_vals[e_pos] = rv;
                e_pos++;
            }
        }
    }
    if (fallback_raw) {
        uint64_t raw_nnz64 = 0ULL;
        for (size_t idx = 0u; idx < (size_t)m_rows * (size_t)k_cols; idx++) {
            if (a_mat[idx] != 0) raw_nnz64++;
        }
        if (raw_nnz64 > (uint64_t)UINT32_MAX) {
            free(e_rptr); free(e_cidx); free(e_vals); free(plan);
            free(u_vec); free(v_vec); free(u_first); free(u_rsgn); free(mht);
            return MM_ALLOCATION_FAILED;
        }
        uint32_t raw_nnz = (uint32_t)raw_nnz64;
        uint32_t *nc = (uint32_t *)realloc(e_cidx, (raw_nnz > 0u ? (size_t)raw_nnz : 1u) * sizeof(uint32_t));
        int64_t  *nv = (int64_t *)realloc(e_vals, (raw_nnz > 0u ? (size_t)raw_nnz : 1u) * sizeof(int64_t));
        if (!nc || !nv) {
            if (nc) e_cidx = nc;
            if (nv) e_vals = nv;
            free(e_rptr); free(e_cidx); free(e_vals); free(plan);
            free(u_vec); free(v_vec); free(u_first); free(u_rsgn); free(mht);
            return MM_ALLOCATION_FAILED;
        }
        e_cidx = nc;
        e_vals = nv;
        memset(u_vec, 0, (size_t)m_rows * sizeof(int64_t));
        memset(v_vec, 0, (size_t)k_cols * sizeof(int64_t));
        e_pos = 0u;
        for (uint32_t i = 0u; i < m_rows; i++) {
            e_rptr[i] = e_pos;
            const int64_t *ar = a_mat + (size_t)i * k_cols;
            for (uint32_t l = 0u; l < k_cols; l++) {
                if (ar[l] != 0) {
                    e_cidx[e_pos] = l;
                    e_vals[e_pos] = ar[l];
                    e_pos++;
                }
            }
        }
    }
    e_rptr[m_rows] = e_pos;

    uint32_t u_nnz = 0u, v_nnz = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) if (u_vec[i] != 0) u_nnz++;
    for (uint32_t l = 0u; l < k_cols; l++) if (v_vec[l] != 0) v_nnz++;
    uint32_t u_uniq = build_u_dedup_table(u_vec, m_rows, u_first, u_rsgn, mht, NULL);
    free(mht);

    uint64_t max_v_abs = mm_max_abs_i64(v_vec, k_cols);
    uint32_t v_term_bits = (v_nnz > 0u) ? (mm_bitlen64(max_v_abs) + mm_ceil_log2_u32(v_nnz + 1u)) : 0u;
    uint32_t k_log2 = mm_ceil_log2_u32(k_cols + 1u);
    uint32_t max_row_bits = 0u;
    for (uint32_t i = 0u; i < m_rows; i++) {
        uint32_t u_bits = (u_vec[i] != 0) ? (mm_bitlen64(mm_abs_i64(u_vec[i])) + k_log2) : 0u;
        uint32_t ebeg = e_rptr[i], eend = e_rptr[i + 1u];
        uint32_t e_bits = 0u;
        if (eend > ebeg) {
            uint32_t max_ek = 0u;
            for (uint32_t idx = ebeg; idx < eend; idx++) {
                uint32_t b = mm_bitlen64(mm_abs_i64(e_vals[idx]));
                if (b > max_ek) max_ek = b;
            }
            e_bits = max_ek + mm_ceil_log2_u32((eend - ebeg) + 1u);
        }
        uint32_t rmax = u_bits;
        if (v_term_bits > rmax) rmax = v_term_bits;
        if (e_bits > rmax) rmax = e_bits;
        if (rmax + 3u > max_row_bits) max_row_bits = rmax + 3u;
    }

    plan->m_rows = m_rows;
    plan->k_cols = k_cols;
    plan->has_u = (u_nnz > 0u) ? 1 : 0;
    plan->has_v = (v_nnz > 0u) ? 1 : 0;
    plan->max_row_bound_bits = max_row_bits;
    plan->u_nnz = u_nnz;
    plan->u_unique_count = u_uniq;
    plan->u_first_row = u_first;
    plan->u_rel_sign = u_rsgn;
    plan->v_nnz = v_nnz;
    plan->u_vec = u_vec;
    plan->v_vec = v_vec;
    plan->e_row_ptr = e_rptr;
    plan->e_col_idx = e_cidx;
    plan->e_values = e_vals;
    plan->e_nnz = e_pos;

    plan->info.m_rows = m_rows;
    plan->info.k_cols = k_cols;
    plan->info.retained_u_nnz = u_nnz;
    plan->info.unique_u_magnitudes = u_uniq;
    plan->info.retained_v_nnz = v_nnz;
    plan->info.retained_exceptions = e_pos;
    plan->info.total_retained_parameters = (uint64_t)u_nnz + v_nnz + e_pos;
    plan->info.certified_lower_bound = lower_bound;
    plan->info.reference_row_selected = ref_sel;
    plan->info.reference_rows_tested = refs_tested;

    if (out_info) *out_info = plan->info;
    *out_plan = plan;
    return MM_OK;
}

MM_API void additive_plan_destroy_c11(AdditivePlan *plan) {
    if (!plan) return;
    free(plan->u_first_row);
    free(plan->u_rel_sign);
    free(plan->u_vec);
    free(plan->v_vec);
    free(plan->e_row_ptr);
    free(plan->e_col_idx);
    free(plan->e_values);
    free(plan);
}

MM_API int matmul_additive_plan_c11(
    const AdditivePlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
) {
    if (!plan || !b_mat || !out_mat || p_cols == 0u) return MM_BAD_ARGUMENT;

    uint32_t m = plan->m_rows;
    uint32_t k_cols = plan->k_cols;
    uint64_t P = p_cols;

    if (counters) {
        uint64_t muls = 0u, adds = 0u;
        if (plan->has_u) {
            if (k_cols > 1u) adds += (uint64_t)(k_cols - 1u) * P;
            muls += (uint64_t)plan->u_unique_count * P;
        }
        if (plan->has_v) {
            muls += (uint64_t)plan->v_nnz * P;
            if (plan->v_nnz > 1u) adds += (uint64_t)(plan->v_nnz - 1u) * P;
            adds += (uint64_t)plan->u_nnz * P;
        }
        if (plan->e_nnz > 0u) {
            uint64_t e_adds = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t k_i = plan->e_row_ptr[i + 1u] - plan->e_row_ptr[i];
                if (k_i == 0u) continue;
                int prior = (plan->u_vec[i] != 0) || plan->has_v;
                e_adds += (uint64_t)(prior ? k_i : (k_i - 1u)) * P;
            }
            muls += (uint64_t)plan->e_nnz * P;
            adds += e_adds;
        }
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = muls + adds;
    }

    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)k_cols * (size_t)p_cols);
    if (max_b == 0ULL || (!plan->has_u && !plan->has_v && plan->e_nnz == 0u)) {
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));
        return MM_OK;
    }

    uint32_t req_bits = plan->max_row_bound_bits + mm_bitlen64(max_b);

    if (req_bits <= 62u) {
        memset(out_mat, 0, (size_t)m * (size_t)p_cols * sizeof(int64_t));
        if (plan->has_u) {
            int64_t *sum_b = (int64_t *)calloc(p_cols, sizeof(int64_t));
            if (!sum_b) return MM_ALLOCATION_FAILED;
            for (uint32_t l = 0u; l < k_cols; l++) {
                const int64_t * __restrict br = b_mat + (size_t)l * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) sum_b[j] += br[j];
            }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t ui = plan->u_vec[i];
                if (ui == 0) continue;
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                uint32_t ref_i = plan->u_first_row[i];
                if (ref_i == i) {
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = ui * sum_b[j];
                } else {
                    const int64_t * __restrict ref_r = out_mat + (size_t)ref_i * p_cols;
                    if (plan->u_rel_sign[i] > 0) {
                        memcpy(out_r, ref_r, (size_t)p_cols * sizeof(int64_t));
                    } else {
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = -ref_r[j];
                    }
                }
            }
            free(sum_b);
        }

        if (plan->has_v) {
            int64_t *vb = (int64_t *)calloc(p_cols, sizeof(int64_t));
            if (!vb) return MM_ALLOCATION_FAILED;
            for (uint32_t l = 0u; l < k_cols; l++) {
                int64_t vl = plan->v_vec[l];
                if (vl != 0) {
                    const int64_t * __restrict br = b_mat + (size_t)l * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) vb[j] += vl * br[j];
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                if (plan->u_vec[i] != 0) {
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += vb[j];
                } else {
                    memcpy(out_r, vb, (size_t)p_cols * sizeof(int64_t));
                }
            }
            free(vb);
        }

        if (plan->e_nnz > 0u) {
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t beg = plan->e_row_ptr[i];
                uint32_t end = plan->e_row_ptr[i + 1u];
                if (beg == end) continue;
                int64_t * __restrict out_r = out_mat + (size_t)i * p_cols;
                int prior = (plan->u_vec[i] != 0) || plan->has_v;
                uint32_t start_idx = beg;
                if (!prior) {
                    int64_t w0 = plan->e_values[beg];
                    const int64_t * __restrict br0 = b_mat + (size_t)plan->e_col_idx[beg] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = w0 * br0[j];
                    start_idx = beg + 1u;
                }
                for (uint32_t idx = start_idx; idx < end; idx++) {
                    int64_t w = plan->e_values[idx];
                    const int64_t * __restrict br = b_mat + (size_t)plan->e_col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] += w * br[j];
                }
            }
        }
        return MM_OK;
    }

    /* Wide 256-bit exact fallback */
    {
        mm_i256 *acc_mat = (mm_i256 *)calloc((size_t)m * (size_t)p_cols, sizeof(mm_i256));
        if (!acc_mat) return MM_ALLOCATION_FAILED;

        if (plan->has_u) {
            mm_i128 *sum_b = (mm_i128 *)calloc(p_cols, sizeof(mm_i128));
            if (!sum_b) { free(acc_mat); return MM_ALLOCATION_FAILED; }
            for (uint32_t l = 0u; l < k_cols; l++) {
                const int64_t *br = b_mat + (size_t)l * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    sum_b[j] = mm_i128_add(sum_b[j], mm_i128_from_i64(br[j]));
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                int64_t ui = plan->u_vec[i];
                if (ui == 0) continue;
                mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                uint32_t ref_i = plan->u_first_row[i];
                if (ref_i == i) {
                    mm_i128 ui128 = mm_i128_from_i64(ui);
                    for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i256_mul_i128(ui128, sum_b[j]);
                } else {
                    const mm_i256 *ref_r = acc_mat + (size_t)ref_i * p_cols;
                    if (plan->u_rel_sign[i] > 0) {
                        memcpy(out_r, ref_r, (size_t)p_cols * sizeof(mm_i256));
                    } else {
                        for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i256_neg(ref_r[j]);
                    }
                }
            }
            free(sum_b);
        }

        if (plan->has_v) {
            mm_i256 *vb = (mm_i256 *)calloc(p_cols, sizeof(mm_i256));
            if (!vb) { free(acc_mat); return MM_ALLOCATION_FAILED; }
            for (uint32_t l = 0u; l < k_cols; l++) {
                int64_t vl = plan->v_vec[l];
                if (vl != 0) {
                    mm_i128 vl128 = mm_i128_from_i64(vl);
                    const int64_t *br = b_mat + (size_t)l * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        vb[j] = mm_i256_add(vb[j], mm_i256_mul_i128(vl128, mm_i128_from_i64(br[j])));
                    }
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) out_r[j] = mm_i256_add(out_r[j], vb[j]);
            }
            free(vb);
        }

        if (plan->e_nnz > 0u) {
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t beg = plan->e_row_ptr[i];
                uint32_t end = plan->e_row_ptr[i + 1u];
                if (beg == end) continue;
                mm_i256 *out_r = acc_mat + (size_t)i * p_cols;
                for (uint32_t idx = beg; idx < end; idx++) {
                    mm_i128 w128 = mm_i128_from_i64(plan->e_values[idx]);
                    const int64_t *br = b_mat + (size_t)plan->e_col_idx[idx] * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        out_r[j] = mm_i256_add(out_r[j], mm_i256_mul_i128(w128, mm_i128_from_i64(br[j])));
                    }
                }
            }
        }

        int st_conv = MM_OK;
        for (size_t idx = 0u; idx < (size_t)m * (size_t)p_cols; idx++) {
            if (mm_i256_to_i64_checked(acc_mat[idx], &out_mat[idx]) != MM_OK) {
                st_conv = MM_ERR_OVERFLOW;
                break;
            }
        }
        free(acc_mat);
        return st_conv;
    }
}

/* =========================================================================
 * Track 1.7: Paired Inner-Frame Shears & Two-Sided Continued Matrix Updates
 * ========================================================================= */

static void mm_unwind_committed_shears_i64(
    uint32_t m_rows,
    uint32_t k_inner,
    uint32_t p_cols,
    int64_t *a_mat,
    int64_t *b_mat,
    uint32_t committed_count,
    const uint32_t *shear_i,
    const uint32_t *shear_j,
    const int64_t *shear_t
) {
    /* Every committed step q in [0, committed_count) mapped valid int64 states
     * (A^(q), B^(q)) -> (A^(q+1), B^(q+1)) via exact unimodular shear E_{i,j}(t),
     * leaving column i of A and row j of B unchanged. Applying E_{i,j}(-t) in
     * reverse order in 128-bit arithmetic restores (A^(0), B^(0)) bit-for-bit. */
    for (uint32_t rev = committed_count; rev > 0u; rev--) {
        uint32_t q = rev - 1u;
        uint32_t i = shear_i[q];
        uint32_t j = shear_j[q];
        int64_t  t = shear_t[q];
        if (t == 0) continue;
        for (uint32_t r = 0u; r < m_rows; r++) {
            mm_i128 orig_aj = mm_i128_add(
                mm_i128_from_i64(a_mat[(size_t)r * k_inner + j]),
                mm_i128_mul_i64(a_mat[(size_t)r * k_inner + i], t)
            );
            (void)mm_i128_to_i64_checked(orig_aj, &a_mat[(size_t)r * k_inner + j]);
        }
        int64_t *dst_b = b_mat + (size_t)i * p_cols;
        const int64_t *src_b = b_mat + (size_t)j * p_cols;
        for (uint32_t s = 0u; s < p_cols; s++) {
            mm_i128 orig_bi = mm_i128_sub(
                mm_i128_from_i64(dst_b[s]),
                mm_i128_mul_i64(t, src_b[s])
            );
            (void)mm_i128_to_i64_checked(orig_bi, &dst_b[s]);
        }
    }
}

MM_API int apply_inner_frame_shears_c11(
    uint32_t m_rows,
    uint32_t k_inner,
    uint32_t p_cols,
    int64_t *a_mat,
    int64_t *b_mat,
    uint32_t num_shears,
    const uint32_t *shear_i,
    const uint32_t *shear_j,
    const int64_t *shear_t,
    mm_int_counters *counters
) {
    if (!a_mat || !b_mat || m_rows == 0u || k_inner < 2u || p_cols == 0u) {
        return MM_BAD_ARGUMENT;
    }
    if (num_shears > 0u && (!shear_i || !shear_j || !shear_t)) {
        return MM_BAD_ARGUMENT;
    }
    for (uint32_t q = 0u; q < num_shears; q++) {
        if (shear_i[q] >= k_inner || shear_j[q] >= k_inner || shear_i[q] == shear_j[q]) {
            return MM_BAD_ARGUMENT;
        }
    }

    uint64_t muls = 0u, adds = 0u;
    for (uint32_t q = 0u; q < num_shears; q++) {
        uint32_t i = shear_i[q];
        uint32_t j = shear_j[q];
        int64_t  t = shear_t[q];
        if (t == 0) continue;

        uint64_t max_a_col = 0ULL;
        for (uint32_t r = 0u; r < m_rows; r++) {
            uint64_t ai = mm_abs_i64(a_mat[(size_t)r * k_inner + i]);
            uint64_t aj = mm_abs_i64(a_mat[(size_t)r * k_inner + j]);
            if (ai > max_a_col) max_a_col = ai;
            if (aj > max_a_col) max_a_col = aj;
        }
        uint64_t max_b_row = 0ULL;
        const int64_t *bi_r = b_mat + (size_t)i * p_cols;
        const int64_t *bj_r = b_mat + (size_t)j * p_cols;
        for (uint32_t s = 0u; s < p_cols; s++) {
            uint64_t bi_v = mm_abs_i64(bi_r[s]);
            uint64_t bj_v = mm_abs_i64(bj_r[s]);
            if (bi_v > max_b_row) max_b_row = bi_v;
            if (bj_v > max_b_row) max_b_row = bj_v;
        }
        uint32_t t_bits = mm_bitlen64(mm_abs_i64(t));
        int fast_a = ((mm_bitlen64(max_a_col) + t_bits + 2u) <= 62u) ? 1 : 0;
        int fast_b = ((mm_bitlen64(max_b_row) + t_bits + 2u) <= 62u) ? 1 : 0;

        /* Pre-validate both paired A and B updates before mutating either array on step q;
         * if either overflows int64_t, unwind steps 0..q-1 so (a_mat, b_mat) stay untouched. */
        if (!fast_a) {
            for (uint32_t r = 0u; r < m_rows; r++) {
                int64_t tmp_a = 0;
                mm_i128 v128 = mm_i128_sub(
                    mm_i128_from_i64(a_mat[(size_t)r * k_inner + j]),
                    mm_i128_mul_i64(a_mat[(size_t)r * k_inner + i], t)
                );
                if (mm_i128_to_i64_checked(v128, &tmp_a) != MM_OK) {
                    mm_unwind_committed_shears_i64(m_rows, k_inner, p_cols, a_mat, b_mat, q, shear_i, shear_j, shear_t);
                    return MM_ERR_OVERFLOW;
                }
            }
        }
        if (!fast_b) {
            for (uint32_t s = 0u; s < p_cols; s++) {
                int64_t tmp_b = 0;
                mm_i128 v128 = mm_i128_add(
                    mm_i128_from_i64(bi_r[s]),
                    mm_i128_mul_i64(t, bj_r[s])
                );
                if (mm_i128_to_i64_checked(v128, &tmp_b) != MM_OK) {
                    mm_unwind_committed_shears_i64(m_rows, k_inner, p_cols, a_mat, b_mat, q, shear_i, shear_j, shear_t);
                    return MM_ERR_OVERFLOW;
                }
            }
        }

        if (t == 1) {
            if (fast_a) {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    a_mat[(size_t)r * k_inner + j] -= a_mat[(size_t)r * k_inner + i];
                }
            } else {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    (void)mm_checked_sub_i64(
                        a_mat[(size_t)r * k_inner + j],
                        a_mat[(size_t)r * k_inner + i],
                        &a_mat[(size_t)r * k_inner + j]
                    );
                }
            }
            if (fast_b) {
                int64_t * __restrict dst_b = b_mat + (size_t)i * p_cols;
                const int64_t * __restrict src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) dst_b[s] += src_b[s];
            } else {
                int64_t *dst_b = b_mat + (size_t)i * p_cols;
                const int64_t *src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) {
                    (void)mm_checked_add_i64(dst_b[s], src_b[s], &dst_b[s]);
                }
            }
            adds += (uint64_t)m_rows + (uint64_t)p_cols;
        } else if (t == -1) {
            if (fast_a) {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    a_mat[(size_t)r * k_inner + j] += a_mat[(size_t)r * k_inner + i];
                }
            } else {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    (void)mm_checked_add_i64(
                        a_mat[(size_t)r * k_inner + j],
                        a_mat[(size_t)r * k_inner + i],
                        &a_mat[(size_t)r * k_inner + j]
                    );
                }
            }
            if (fast_b) {
                int64_t * __restrict dst_b = b_mat + (size_t)i * p_cols;
                const int64_t * __restrict src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) dst_b[s] -= src_b[s];
            } else {
                int64_t *dst_b = b_mat + (size_t)i * p_cols;
                const int64_t *src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) {
                    (void)mm_checked_sub_i64(dst_b[s], src_b[s], &dst_b[s]);
                }
            }
            adds += (uint64_t)m_rows + (uint64_t)p_cols;
        } else {
            if (fast_a) {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    a_mat[(size_t)r * k_inner + j] -= a_mat[(size_t)r * k_inner + i] * t;
                }
            } else {
                for (uint32_t r = 0u; r < m_rows; r++) {
                    mm_i128 v128 = mm_i128_sub(
                        mm_i128_from_i64(a_mat[(size_t)r * k_inner + j]),
                        mm_i128_mul_i64(a_mat[(size_t)r * k_inner + i], t)
                    );
                    (void)mm_i128_to_i64_checked(v128, &a_mat[(size_t)r * k_inner + j]);
                }
            }
            if (fast_b) {
                int64_t * __restrict dst_b = b_mat + (size_t)i * p_cols;
                const int64_t * __restrict src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) dst_b[s] += t * src_b[s];
            } else {
                int64_t *dst_b = b_mat + (size_t)i * p_cols;
                const int64_t *src_b = b_mat + (size_t)j * p_cols;
                for (uint32_t s = 0u; s < p_cols; s++) {
                    mm_i128 v128 = mm_i128_add(mm_i128_from_i64(dst_b[s]), mm_i128_mul_i64(t, src_b[s]));
                    (void)mm_i128_to_i64_checked(v128, &dst_b[s]);
                }
            }
            muls += (uint64_t)m_rows + (uint64_t)p_cols;
            adds += (uint64_t)m_rows + (uint64_t)p_cols;
        }
    }

    if (counters) {
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = muls + adds;
    }
    return MM_OK;
}

/* The final sum for a continued update has up to K*R*S degree-four terms.
 * With uint32 dimensions and int64 inputs its magnitude is < 2^349.
 * The earlier R_panel and W_cross have magnitude < 2^158, and Q_row
 * has magnitude < 2^254, so those remain signed 256-bit quantities.
 * A 384-bit accumulator preserves exact cancellation until the output check.
 */
typedef struct mm_continued_acc384 {
    uint64_t w[6];
} mm_continued_acc384;

static void mm_continued_accumulate(mm_continued_acc384 *acc, mm_i256 x, int64_t y) {
    if (y == 0) return;
    if (y < 0) x = mm_i256_neg(x);
    uint64_t factor = mm_abs_i64(y);
    uint64_t ext = (x.w[3] >> 63) ? ~0ULL : 0ULL;
    uint64_t carry = 0ULL;
    for (int i = 0; i < 6; i++) {
        uint64_t hi = 0ULL;
        uint64_t lo = mm_u128_mul_u64((i < 4) ? x.w[i] : ext, factor, &hi);
        uint64_t sum = lo + carry;
        uint64_t value = sum + acc->w[i];
        carry = hi + (uint64_t)(sum < lo) + (uint64_t)(value < sum);
        acc->w[i] = value;
    }
}

static int mm_continued_narrow(mm_continued_acc384 acc, int64_t *out) {
    uint64_t ext = (acc.w[0] >> 63) ? ~0ULL : 0ULL;
    if (acc.w[4] != ext || acc.w[5] != ext) return MM_ERR_OVERFLOW;
    mm_i256 lower = {{acc.w[0], acc.w[1], acc.w[2], acc.w[3]}};
    return mm_i256_to_i64_checked(lower, out);
}

/* Branchless contiguous exact IEEE-754 binary64 helpers (certified when every intermediate
 * product and triangle-inequality sum has integer magnitude <= 2^52 < 2^53). */
static void mm_axpy_modes_i64coeff_f64(
    double * __restrict dst,
    const int64_t *coeffs,
    const double * __restrict panel,
    uint32_t num_modes,
    uint32_t len
) {
    uint32_t m = 0u;
    for (; m + 4u <= num_modes; m += 4u) {
        const double c0 = (double)coeffs[m + 0u];
        const double c1 = (double)coeffs[m + 1u];
        const double c2 = (double)coeffs[m + 2u];
        const double c3 = (double)coeffs[m + 3u];
        const double * __restrict p0 = panel + (size_t)(m + 0u) * len;
        const double * __restrict p1 = panel + (size_t)(m + 1u) * len;
        const double * __restrict p2 = panel + (size_t)(m + 2u) * len;
        const double * __restrict p3 = panel + (size_t)(m + 3u) * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j] + c1 * p1[j] + c2 * p2[j] + c3 * p3[j];
        }
    }
    for (; m + 2u <= num_modes; m += 2u) {
        const double c0 = (double)coeffs[m + 0u];
        const double c1 = (double)coeffs[m + 1u];
        const double * __restrict p0 = panel + (size_t)(m + 0u) * len;
        const double * __restrict p1 = panel + (size_t)(m + 1u) * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j] + c1 * p1[j];
        }
    }
    for (; m < num_modes; m++) {
        const double c0 = (double)coeffs[m];
        const double * __restrict p0 = panel + (size_t)m * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j];
        }
    }
}

static void mm_axpy_modes_f64(
    double * __restrict dst,
    const double *coeffs,
    const double * __restrict panel,
    uint32_t num_modes,
    uint32_t len
) {
    uint32_t m = 0u;
    for (; m + 4u <= num_modes; m += 4u) {
        const double c0 = coeffs[m + 0u];
        const double c1 = coeffs[m + 1u];
        const double c2 = coeffs[m + 2u];
        const double c3 = coeffs[m + 3u];
        const double * __restrict p0 = panel + (size_t)(m + 0u) * len;
        const double * __restrict p1 = panel + (size_t)(m + 1u) * len;
        const double * __restrict p2 = panel + (size_t)(m + 2u) * len;
        const double * __restrict p3 = panel + (size_t)(m + 3u) * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j] + c1 * p1[j] + c2 * p2[j] + c3 * p3[j];
        }
    }
    for (; m + 2u <= num_modes; m += 2u) {
        const double c0 = coeffs[m + 0u];
        const double c1 = coeffs[m + 1u];
        const double * __restrict p0 = panel + (size_t)(m + 0u) * len;
        const double * __restrict p1 = panel + (size_t)(m + 1u) * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j] + c1 * p1[j];
        }
    }
    for (; m < num_modes; m++) {
        const double c0 = coeffs[m];
        const double * __restrict p0 = panel + (size_t)m * len;
        for (uint32_t j = 0u; j < len; j++) {
            dst[j] += c0 * p0[j];
        }
    }
}

static void mm_dot_modes_add_f64(
    const double * __restrict x,
    const double * __restrict panel,
    uint32_t num_modes,
    uint32_t len,
    double * __restrict out_dots
) {
    uint32_t m = 0u;
    for (; m + 2u <= num_modes; m += 2u) {
        const double * __restrict p0 = panel + (size_t)(m + 0u) * len;
        const double * __restrict p1 = panel + (size_t)(m + 1u) * len;
        double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
        double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        uint32_t l = 0u;
        for (; l + 4u <= len; l += 4u) {
            const double x0 = x[l + 0u], x1 = x[l + 1u], x2 = x[l + 2u], x3 = x[l + 3u];
            a00 += x0 * p0[l + 0u];
            a01 += x1 * p0[l + 1u];
            a02 += x2 * p0[l + 2u];
            a03 += x3 * p0[l + 3u];
            a10 += x0 * p1[l + 0u];
            a11 += x1 * p1[l + 1u];
            a12 += x2 * p1[l + 2u];
            a13 += x3 * p1[l + 3u];
        }
        double s0 = (a00 + a01) + (a02 + a03);
        double s1 = (a10 + a11) + (a12 + a13);
        for (; l < len; l++) {
            const double xl = x[l];
            s0 += xl * p0[l];
            s1 += xl * p1[l];
        }
        out_dots[m + 0u] += s0;
        out_dots[m + 1u] += s1;
    }
    for (; m < num_modes; m++) {
        const double * __restrict p0 = panel + (size_t)m * len;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        uint32_t l = 0u;
        for (; l + 4u <= len; l += 4u) {
            a0 += x[l + 0u] * p0[l + 0u];
            a1 += x[l + 1u] * p0[l + 1u];
            a2 += x[l + 2u] * p0[l + 2u];
            a3 += x[l + 3u] * p0[l + 3u];
        }
        double s0 = (a0 + a1) + (a2 + a3);
        for (; l < len; l++) {
            s0 += x[l] * p0[l];
        }
        out_dots[m] += s0;
    }
}

MM_API int matmul_continued_update_c11(
    uint32_t m_rows,
    uint32_t k_inner,
    uint32_t p_cols,
    uint32_t r_left_modes,
    uint32_t s_right_modes,
    int64_t *a_mat,
    int64_t *b_mat,
    int64_t *c_mat,
    const int64_t *u_mat,
    const int64_t *v_mat,
    const int64_t *s_mat,
    const int64_t *t_mat,
    int update_ab_in_place,
    mm_int_counters *counters
) {
    if (!a_mat || !b_mat || !c_mat || !u_mat || !v_mat || !s_mat || !t_mat ||
        m_rows == 0u || k_inner == 0u || p_cols == 0u ||
        r_left_modes == 0u || s_right_modes == 0u) {
        return MM_BAD_ARGUMENT;
    }

    uint64_t M = m_rows, K = k_inner, P = p_cols;
    uint64_t R = r_left_modes, S = s_right_modes;

    if (counters) {
        uint64_t muls, adds;
        if (update_ab_in_place) {
            /* Staged refresh=1 identity:
             *   Z  = V^T * B0               : R * K * P muls
             *   A' = A0 + U * V^T           : M * R * K muls
             *   Y  = A' * S                 : M * K * S muls
             *   C' = C + U * Z + Y * T^T    : M * (R + S) * P muls
             *   B' = B0 + S * T^T           : K * S * P muls
             * Total = 3*(r + s)*N^2 multiplications for M = K = P = N. */
            muls = (R * K * P)
                 + (M * R * K)
                 + (M * K * S)
                 + (M * (R + S) * P)
                 + (K * S * P);
            adds = (R * (K - 1ULL) * P)
                 + (M * R * K)
                 + (M * (K - 1ULL) * S)
                 + (M * (R + S) * P)
                 + (K * S * P);
        } else {
            muls = (R * K * P)               /* V^T * B */
                 + (R * K * S)               /* V^T * S */
                 + (M * K * S + M * R * S)   /* A * S + U * (V^T * S) */
                 + (M * (R + S) * P);        /* U * R_panel + Q_panel * T^T */
            adds = (R * (K - 1ULL) * P)
                 + (R * (K - 1ULL) * S)
                 + (M * (K - 1ULL) * S + M * R * S)
                 + (M * (R + S) * P);
        }
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0u;
        counters->total_scalar_ops = muls + adds;
    }

    uint64_t max_a = mm_max_abs_i64(a_mat, (size_t)M * (size_t)K);
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)K * (size_t)P);
    uint64_t max_c = mm_max_abs_i64(c_mat, (size_t)M * (size_t)P);
    uint64_t max_u = mm_max_abs_i64(u_mat, (size_t)M * (size_t)R);
    uint64_t max_v = mm_max_abs_i64(v_mat, (size_t)K * (size_t)R);
    uint64_t max_s = mm_max_abs_i64(s_mat, (size_t)K * (size_t)S);
    uint64_t max_t = mm_max_abs_i64(t_mat, (size_t)P * (size_t)S);

    uint32_t k_bits = mm_ceil_log2_u32(k_inner + 1u);
    uint32_t r_bits = mm_ceil_log2_u32(r_left_modes + 1u);
    uint32_t s_bits = mm_ceil_log2_u32(s_right_modes + 1u);

    uint32_t a_bits = mm_bitlen64(max_a);
    uint32_t b_bits = mm_bitlen64(max_b);
    uint32_t c_bits = mm_bitlen64(max_c);
    uint32_t u_bits = mm_bitlen64(max_u);
    uint32_t v_bits = mm_bitlen64(max_v);
    uint32_t sm_bits = mm_bitlen64(max_s);
    uint32_t tm_bits = mm_bitlen64(max_t);

    if (update_ab_in_place) {
        uint32_t uv_bits = u_bits + v_bits + r_bits;
        uint32_t st_bits = sm_bits + tm_bits + s_bits;
        uint32_t a_prime_bits = ((a_bits > uv_bits) ? a_bits : uv_bits) + 1u;
        uint32_t b_prime_bits = ((b_bits > st_bits) ? b_bits : st_bits) + 1u;
        uint32_t ur_bits = u_bits + v_bits + b_bits + k_bits + r_bits;
        uint32_t ap_st_bits = a_prime_bits + sm_bits + tm_bits + k_bits + s_bits;
        uint32_t peak_staged = c_bits;
        if (ur_bits > peak_staged) peak_staged = ur_bits;
        if (ap_st_bits > peak_staged) peak_staged = ap_st_bits;
        peak_staged += 2u;

        uint32_t z_bits = v_bits + b_bits + k_bits;
        uint32_t y_bits = a_prime_bits + sm_bits + k_bits;
        int can_exact_f64 = (
            a_bits <= 52u && b_bits <= 52u && c_bits <= 52u &&
            u_bits <= 52u && v_bits <= 52u && sm_bits <= 52u && tm_bits <= 52u &&
            z_bits <= 52u && y_bits <= 52u &&
            a_prime_bits <= 52u && b_prime_bits <= 52u && peak_staged <= 52u
        );

        /* Certified exact < 2^53 IEEE-754 binary64 SIMD fast sub-lane (0 rounding error) */
        if (can_exact_f64) {
            size_t row_cap = (K > P) ? (size_t)K : (size_t)P;
            double *v_trans_d = (double *)malloc((size_t)R * (size_t)K * sizeof(double));
            double *s_trans_d = (double *)malloc((size_t)S * (size_t)K * sizeof(double));
            double *t_trans_d = (double *)malloc((size_t)S * (size_t)P * sizeof(double));
            double *z_panel_d = (double *)calloc((size_t)R * (size_t)P, sizeof(double));
            double *y_row_d   = (double *)malloc((size_t)S * sizeof(double));
            double *row_d     = (double *)malloc(row_cap * sizeof(double));
            if (!v_trans_d || !s_trans_d || !t_trans_d || !z_panel_d || !y_row_d || !row_d) {
                free(v_trans_d); free(s_trans_d); free(t_trans_d);
                free(z_panel_d); free(y_row_d); free(row_d);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    v_trans_d[(size_t)mr * k_inner + l] = (double)vl[mr];
                }
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    s_trans_d[(size_t)ms * k_inner + l] = (double)sl[ms];
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    t_trans_d[(size_t)ms * p_cols + j] = (double)tj[ms];
                }
            }

            /* Fused pass over B: Z[r x P] = V^T * B0 and B' = B0 + S * T^T in one DRAM stream */
            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                int64_t * __restrict bl = b_mat + (size_t)l * p_cols;

                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_d[j] = (double)bl[j];
                }

                uint32_t mr = 0u;
                for (; mr + 2u <= r_left_modes; mr += 2u) {
                    const double v0 = (double)vl[mr + 0u];
                    const double v1 = (double)vl[mr + 1u];
                    double * __restrict z0 = z_panel_d + (size_t)(mr + 0u) * p_cols;
                    double * __restrict z1 = z_panel_d + (size_t)(mr + 1u) * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        const double bj = row_d[j];
                        z0[j] += v0 * bj;
                        z1[j] += v1 * bj;
                    }
                }
                for (; mr < r_left_modes; mr++) {
                    const double v0 = (double)vl[mr];
                    double * __restrict z0 = z_panel_d + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        z0[j] += v0 * row_d[j];
                    }
                }

                mm_axpy_modes_i64coeff_f64(row_d, sl, t_trans_d, s_right_modes, p_cols);
                for (uint32_t j = 0u; j < p_cols; j++) {
                    bl[j] = (int64_t)row_d[j];
                }
            }

            /* Row-by-row staged update: A'_i = A_i + U_i * V^T, Y_i = A'_i * S, C'_i = C_i + U_i * Z + Y_i * T^T */
            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                int64_t * __restrict ai = a_mat + (size_t)i * k_inner;
                int64_t * __restrict ci = c_mat + (size_t)i * p_cols;

                for (uint32_t l = 0u; l < k_inner; l++) {
                    row_d[l] = (double)ai[l];
                }
                mm_axpy_modes_i64coeff_f64(row_d, ui, v_trans_d, r_left_modes, k_inner);
                for (uint32_t l = 0u; l < k_inner; l++) {
                    ai[l] = (int64_t)row_d[l];
                }

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    y_row_d[ms] = 0.0;
                }
                mm_dot_modes_add_f64(row_d, s_trans_d, s_right_modes, k_inner, y_row_d);

                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_d[j] = (double)ci[j];
                }
                mm_axpy_modes_i64coeff_f64(row_d, ui, z_panel_d, r_left_modes, p_cols);
                mm_axpy_modes_f64(row_d, y_row_d, t_trans_d, s_right_modes, p_cols);
                for (uint32_t j = 0u; j < p_cols; j++) {
                    ci[j] = (int64_t)row_d[j];
                }
            }

            free(v_trans_d); free(s_trans_d); free(t_trans_d);
            free(z_panel_d); free(y_row_d); free(row_d);
            return MM_OK;
        }

        if (a_prime_bits <= 62u && b_prime_bits <= 62u && peak_staged <= 62u) {
            int64_t *v_trans = (int64_t *)malloc((size_t)R * (size_t)K * sizeof(int64_t));
            int64_t *s_trans = (int64_t *)malloc((size_t)S * (size_t)K * sizeof(int64_t));
            int64_t *t_trans = (int64_t *)malloc((size_t)S * (size_t)P * sizeof(int64_t));
            int64_t *z_panel = (int64_t *)calloc((size_t)R * (size_t)P, sizeof(int64_t));
            int64_t *y_row   = (int64_t *)malloc((size_t)S * sizeof(int64_t));
            if (!v_trans || !s_trans || !t_trans || !z_panel || !y_row) {
                free(v_trans); free(s_trans); free(t_trans);
                free(z_panel); free(y_row);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    v_trans[(size_t)mr * k_inner + l] = vl[mr];
                }
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    s_trans[(size_t)ms * k_inner + l] = sl[ms];
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    t_trans[(size_t)ms * p_cols + j] = tj[ms];
                }
            }

            /* 1. Fused pass over B: Z[r x P] = V^T * B0 and B' = B0 + S * T^T */
            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                int64_t * __restrict bl = b_mat + (size_t)l * p_cols;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    int64_t v_lmr = vl[mr];
                    int64_t * __restrict z_mr = z_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        z_mr[j] += v_lmr * bl[j];
                    }
                }
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    int64_t s_lms = sl[ms];
                    const int64_t * __restrict tt_ms = t_trans + (size_t)ms * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        bl[j] += s_lms * tt_ms[j];
                    }
                }
            }

            /* 2. Branchless transposed row-by-row staged update */
            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                int64_t * __restrict ai = a_mat + (size_t)i * k_inner;
                int64_t * __restrict ci = c_mat + (size_t)i * p_cols;

                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    int64_t u_imr = ui[mr];
                    const int64_t * __restrict vt_mr = v_trans + (size_t)mr * k_inner;
                    for (uint32_t l = 0u; l < k_inner; l++) {
                        ai[l] += u_imr * vt_mr[l];
                    }
                }

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    const int64_t * __restrict st_ms = s_trans + (size_t)ms * k_inner;
                    int64_t acc = 0;
                    for (uint32_t l = 0u; l < k_inner; l++) {
                        acc += ai[l] * st_ms[l];
                    }
                    y_row[ms] = acc;
                }

                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    int64_t u_imr = ui[mr];
                    const int64_t * __restrict z_mr = z_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        ci[j] += u_imr * z_mr[j];
                    }
                }
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    int64_t y_ims = y_row[ms];
                    const int64_t * __restrict tt_ms = t_trans + (size_t)ms * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        ci[j] += y_ims * tt_ms[j];
                    }
                }
            }

            free(v_trans); free(s_trans); free(t_trans);
            free(z_panel); free(y_row);
            return MM_OK;
        }

        /* Wide 256/384-bit staged refresh=1 fallback with atomic rollback on overflow */
        {
            int64_t *a_new   = (int64_t *)malloc((size_t)M * (size_t)K * sizeof(int64_t));
            int64_t *b_new   = (int64_t *)malloc((size_t)K * (size_t)P * sizeof(int64_t));
            int64_t *c_new   = (int64_t *)malloc((size_t)M * (size_t)P * sizeof(int64_t));
            mm_i256 *z_panel = (mm_i256 *)calloc((size_t)R * (size_t)P, sizeof(mm_i256));
            mm_i256 *y_row   = (mm_i256 *)malloc((size_t)S * sizeof(mm_i256));
            if (!a_new || !b_new || !c_new || !z_panel || !y_row) {
                free(a_new); free(b_new); free(c_new); free(z_panel); free(y_row);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                for (uint32_t l = 0u; l < k_inner; l++) {
                    const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                    mm_i256 acc = mm_i256_from_i64(a_mat[(size_t)i * k_inner + l]);
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        acc = mm_i256_add(acc, mm_i256_mul_i128(mm_i128_from_i64(ui[mr]), mm_i128_from_i64(vl[mr])));
                    }
                    if (mm_i256_to_i64_checked(acc, &a_new[(size_t)i * k_inner + l]) != MM_OK) {
                        free(a_new); free(b_new); free(c_new); free(z_panel); free(y_row);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                    mm_i256 acc = mm_i256_from_i64(b_mat[(size_t)l * p_cols + j]);
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        acc = mm_i256_add(acc, mm_i256_mul_i128(mm_i128_from_i64(sl[ms]), mm_i128_from_i64(tj[ms])));
                    }
                    if (mm_i256_to_i64_checked(acc, &b_new[(size_t)l * p_cols + j]) != MM_OK) {
                        free(a_new); free(b_new); free(c_new); free(z_panel); free(y_row);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t *bl = b_mat + (size_t)l * p_cols;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    mm_i128 v_lmr = mm_i128_from_i64(vl[mr]);
                    if (mm_i128_is_zero(v_lmr)) continue;
                    mm_i256 *z_mr = z_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        z_mr[j] = mm_i256_add(z_mr[j], mm_i256_mul_i128(v_lmr, mm_i128_from_i64(bl[j])));
                    }
                }
            }

            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                const int64_t *ai_new = a_new + (size_t)i * k_inner;
                const int64_t *ci = c_mat + (size_t)i * p_cols;

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    y_row[ms] = mm_i256_zero();
                }
                for (uint32_t l = 0u; l < k_inner; l++) {
                    if (ai_new[l] == 0) continue;
                    mm_i128 ail = mm_i128_from_i64(ai_new[l]);
                    const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        y_row[ms] = mm_i256_add(y_row[ms], mm_i256_mul_i128(ail, mm_i128_from_i64(sl[ms])));
                    }
                }

                for (uint32_t j = 0u; j < p_cols; j++) {
                    uint64_t ext = (ci[j] < 0) ? ~0ULL : 0ULL;
                    mm_continued_acc384 acc = {{(uint64_t)ci[j], ext, ext, ext, ext, ext}};
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        mm_continued_accumulate(&acc, z_panel[(size_t)mr * p_cols + j], ui[mr]);
                    }
                    const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        mm_continued_accumulate(&acc, y_row[ms], tj[ms]);
                    }
                    if (mm_continued_narrow(acc, &c_new[(size_t)i * p_cols + j]) != MM_OK) {
                        free(a_new); free(b_new); free(c_new); free(z_panel); free(y_row);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }

            memcpy(a_mat, a_new, (size_t)M * (size_t)K * sizeof(int64_t));
            memcpy(b_mat, b_new, (size_t)K * (size_t)P * sizeof(int64_t));
            memcpy(c_mat, c_new, (size_t)M * (size_t)P * sizeof(int64_t));
            free(a_new); free(b_new); free(c_new); free(z_panel); free(y_row);
            return MM_OK;
        }
    }

    /* refresh=0 (update_ab_in_place == 0): leaves A and B untouched */
    {
        uint32_t ur_bits = u_bits + v_bits + b_bits + k_bits + r_bits;
        uint32_t ast_bits = a_bits + sm_bits + tm_bits + k_bits + s_bits;
        uint32_t uvst_bits = u_bits + v_bits + sm_bits + tm_bits + k_bits + r_bits + s_bits;
        uint32_t peak_bits = c_bits;
        if (ur_bits > peak_bits) peak_bits = ur_bits;
        if (ast_bits > peak_bits) peak_bits = ast_bits;
        if (uvst_bits > peak_bits) peak_bits = uvst_bits;
        peak_bits += 3u;

        uint32_t r_panel_bits = v_bits + b_bits + k_bits;
        uint32_t w_cross_bits = v_bits + sm_bits + k_bits;
        uint32_t uws_bits = u_bits + v_bits + sm_bits + k_bits + r_bits;
        uint32_t as_bits = a_bits + sm_bits + k_bits;
        uint32_t q_bits = ((uws_bits > as_bits) ? uws_bits : as_bits) + 1u;
        int can_exact_f64 = (
            a_bits <= 52u && b_bits <= 52u && c_bits <= 52u &&
            u_bits <= 52u && v_bits <= 52u && sm_bits <= 52u && tm_bits <= 52u &&
            r_panel_bits <= 52u && w_cross_bits <= 52u && q_bits <= 52u &&
            peak_bits <= 52u
        );

        /* Certified exact < 2^53 IEEE-754 binary64 SIMD fast sub-lane for refresh=0 */
        if (can_exact_f64) {
            size_t row_cap = (K > P) ? (size_t)K : (size_t)P;
            double *v_trans_d = (double *)malloc((size_t)R * (size_t)K * sizeof(double));
            double *s_trans_d = (double *)malloc((size_t)S * (size_t)K * sizeof(double));
            double *t_trans_d = (double *)malloc((size_t)S * (size_t)P * sizeof(double));
            double *r_panel_d = (double *)calloc((size_t)R * (size_t)P, sizeof(double));
            double *w_cross_d = (double *)calloc((size_t)R * (size_t)S, sizeof(double));
            double *q_row_d   = (double *)malloc((size_t)S * sizeof(double));
            double *row_d     = (double *)malloc(row_cap * sizeof(double));
            if (!v_trans_d || !s_trans_d || !t_trans_d || !r_panel_d || !w_cross_d || !q_row_d || !row_d) {
                free(v_trans_d); free(s_trans_d); free(t_trans_d);
                free(r_panel_d); free(w_cross_d); free(q_row_d); free(row_d);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    v_trans_d[(size_t)mr * k_inner + l] = (double)vl[mr];
                }
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    s_trans_d[(size_t)ms * k_inner + l] = (double)sl[ms];
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    t_trans_d[(size_t)ms * p_cols + j] = (double)tj[ms];
                }
            }

            /* W_cross[R x S] = V^T * S over contiguous transposed panels */
            for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                mm_dot_modes_add_f64(
                    v_trans_d + (size_t)mr * k_inner,
                    s_trans_d,
                    s_right_modes,
                    k_inner,
                    w_cross_d + (size_t)mr * s_right_modes
                );
            }

            /* R_panel[R x P] = V^T * B in one DRAM pass over B */
            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t * __restrict bl = b_mat + (size_t)l * p_cols;
                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_d[j] = (double)bl[j];
                }
                uint32_t mr = 0u;
                for (; mr + 2u <= r_left_modes; mr += 2u) {
                    const double v0 = (double)vl[mr + 0u];
                    const double v1 = (double)vl[mr + 1u];
                    double * __restrict r0 = r_panel_d + (size_t)(mr + 0u) * p_cols;
                    double * __restrict r1 = r_panel_d + (size_t)(mr + 1u) * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        const double bj = row_d[j];
                        r0[j] += v0 * bj;
                        r1[j] += v1 * bj;
                    }
                }
                for (; mr < r_left_modes; mr++) {
                    const double v0 = (double)vl[mr];
                    double * __restrict r0 = r_panel_d + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        r0[j] += v0 * row_d[j];
                    }
                }
            }

            /* Row-by-row contraction: Q_i = U_i * W_cross + A_i * S, C'_i = C_i + U_i * R_panel + Q_i * T^T */
            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                const int64_t * __restrict ai = a_mat + (size_t)i * k_inner;
                int64_t * __restrict ci = c_mat + (size_t)i * p_cols;

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    double acc = 0.0;
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        acc += (double)ui[mr] * w_cross_d[(size_t)mr * s_right_modes + ms];
                    }
                    q_row_d[ms] = acc;
                }

                for (uint32_t l = 0u; l < k_inner; l++) {
                    row_d[l] = (double)ai[l];
                }
                mm_dot_modes_add_f64(row_d, s_trans_d, s_right_modes, k_inner, q_row_d);

                for (uint32_t j = 0u; j < p_cols; j++) {
                    row_d[j] = (double)ci[j];
                }
                mm_axpy_modes_i64coeff_f64(row_d, ui, r_panel_d, r_left_modes, p_cols);
                mm_axpy_modes_f64(row_d, q_row_d, t_trans_d, s_right_modes, p_cols);
                for (uint32_t j = 0u; j < p_cols; j++) {
                    ci[j] = (int64_t)row_d[j];
                }
            }

            free(v_trans_d); free(s_trans_d); free(t_trans_d);
            free(r_panel_d); free(w_cross_d); free(q_row_d); free(row_d);
            return MM_OK;
        }

        if (peak_bits <= 62u) {
            int64_t *v_trans = (int64_t *)malloc((size_t)R * (size_t)K * sizeof(int64_t));
            int64_t *s_trans = (int64_t *)malloc((size_t)S * (size_t)K * sizeof(int64_t));
            int64_t *t_trans = (int64_t *)malloc((size_t)S * (size_t)P * sizeof(int64_t));
            int64_t *r_panel = (int64_t *)calloc((size_t)R * (size_t)P, sizeof(int64_t));
            int64_t *w_cross = (int64_t *)calloc((size_t)R * (size_t)S, sizeof(int64_t));
            int64_t *q_row   = (int64_t *)malloc((size_t)S * sizeof(int64_t));
            if (!v_trans || !s_trans || !t_trans || !r_panel || !w_cross || !q_row) {
                free(v_trans); free(s_trans); free(t_trans);
                free(r_panel); free(w_cross); free(q_row);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    v_trans[(size_t)mr * k_inner + l] = vl[mr];
                }
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    s_trans[(size_t)ms * k_inner + l] = sl[ms];
                }
            }
            for (uint32_t j = 0u; j < p_cols; j++) {
                const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    t_trans[(size_t)ms * p_cols + j] = tj[ms];
                }
            }

            for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                const int64_t * __restrict vt_mr = v_trans + (size_t)mr * k_inner;
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    const int64_t * __restrict st_ms = s_trans + (size_t)ms * k_inner;
                    int64_t acc = 0;
                    for (uint32_t l = 0u; l < k_inner; l++) {
                        acc += vt_mr[l] * st_ms[l];
                    }
                    w_cross[(size_t)mr * s_right_modes + ms] = acc;
                }
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t * __restrict bl = b_mat + (size_t)l * p_cols;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    int64_t v_lmr = vl[mr];
                    int64_t * __restrict r_mr = r_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        r_mr[j] += v_lmr * bl[j];
                    }
                }
            }

            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                const int64_t * __restrict ai = a_mat + (size_t)i * k_inner;
                int64_t * __restrict ci = c_mat + (size_t)i * p_cols;

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    int64_t acc = 0;
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        acc += ui[mr] * w_cross[(size_t)mr * s_right_modes + ms];
                    }
                    const int64_t * __restrict st_ms = s_trans + (size_t)ms * k_inner;
                    for (uint32_t l = 0u; l < k_inner; l++) {
                        acc += ai[l] * st_ms[l];
                    }
                    q_row[ms] = acc;
                }

                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    int64_t u_imr = ui[mr];
                    const int64_t * __restrict r_mr = r_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        ci[j] += u_imr * r_mr[j];
                    }
                }
                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    int64_t q_ims = q_row[ms];
                    const int64_t * __restrict tt_ms = t_trans + (size_t)ms * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        ci[j] += q_ims * tt_ms[j];
                    }
                }
            }

            free(v_trans); free(s_trans); free(t_trans);
            free(r_panel); free(w_cross); free(q_row);
            return MM_OK;
        }

        /* Exact wide refresh=0 fallback with a 384-bit final accumulator. */
        {
            mm_i256 *r_panel = (mm_i256 *)calloc((size_t)R * (size_t)P, sizeof(mm_i256));
            mm_i256 *w_cross = (mm_i256 *)calloc((size_t)R * (size_t)S, sizeof(mm_i256));
            mm_i256 *q_row   = (mm_i256 *)malloc((size_t)S * sizeof(mm_i256));
            int64_t *c_new   = (int64_t *)malloc((size_t)M * (size_t)P * sizeof(int64_t));
            if (!r_panel || !w_cross || !q_row || !c_new) {
                free(r_panel); free(w_cross); free(q_row); free(c_new);
                return MM_ALLOCATION_FAILED;
            }

            for (uint32_t l = 0u; l < k_inner; l++) {
                const int64_t *vl = v_mat + (size_t)l * r_left_modes;
                const int64_t *bl = b_mat + (size_t)l * p_cols;
                const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                    mm_i128 v_lmr = mm_i128_from_i64(vl[mr]);
                    if (mm_i128_is_zero(v_lmr)) continue;
                    mm_i256 *r_mr = r_panel + (size_t)mr * p_cols;
                    for (uint32_t j = 0u; j < p_cols; j++) {
                        r_mr[j] = mm_i256_add(r_mr[j], mm_i256_mul_i128(v_lmr, mm_i128_from_i64(bl[j])));
                    }
                    mm_i256 *w_mr = w_cross + (size_t)mr * s_right_modes;
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        w_mr[ms] = mm_i256_add(w_mr[ms], mm_i256_mul_i128(v_lmr, mm_i128_from_i64(sl[ms])));
                    }
                }
            }

            for (uint32_t i = 0u; i < m_rows; i++) {
                const int64_t *ui = u_mat + (size_t)i * r_left_modes;
                const int64_t *ai = a_mat + (size_t)i * k_inner;
                const int64_t *ci = c_mat + (size_t)i * p_cols;

                for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                    mm_i256 acc = mm_i256_zero();
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        acc = mm_i256_add(acc, mm_i256_mul_low(
                            mm_i256_from_i64(ui[mr]),
                            w_cross[(size_t)mr * s_right_modes + ms]
                        ));
                    }
                    q_row[ms] = acc;
                }
                for (uint32_t l = 0u; l < k_inner; l++) {
                    mm_i128 ail = mm_i128_from_i64(ai[l]);
                    if (mm_i128_is_zero(ail)) continue;
                    const int64_t *sl = s_mat + (size_t)l * s_right_modes;
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        q_row[ms] = mm_i256_add(q_row[ms], mm_i256_mul_i128(ail, mm_i128_from_i64(sl[ms])));
                    }
                }

                for (uint32_t j = 0u; j < p_cols; j++) {
                    uint64_t ext = (ci[j] < 0) ? ~0ULL : 0ULL;
                    mm_continued_acc384 acc = {{(uint64_t)ci[j], ext, ext, ext, ext, ext}};
                    for (uint32_t mr = 0u; mr < r_left_modes; mr++) {
                        mm_continued_accumulate(&acc, r_panel[(size_t)mr * p_cols + j], ui[mr]);
                    }
                    const int64_t *tj = t_mat + (size_t)j * s_right_modes;
                    for (uint32_t ms = 0u; ms < s_right_modes; ms++) {
                        mm_continued_accumulate(&acc, q_row[ms], tj[ms]);
                    }
                    if (mm_continued_narrow(acc, &c_new[(size_t)i * p_cols + j]) != MM_OK) {
                        free(r_panel); free(w_cross); free(q_row); free(c_new);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }

            memcpy(c_mat, c_new, (size_t)M * (size_t)P * sizeof(int64_t));
            free(r_panel); free(w_cross); free(q_row); free(c_new);
            return MM_OK;
        }
    }
}

/* =========================================================================
 * Track 1.8: Sub-2N^3 Multiplier-Free 5-Column Shared Ternary Horner (T5)
 * ========================================================================= */

static const uint32_t MM_T5_POW3[6] = {1u, 3u, 9u, 27u, 81u, 243u};

typedef struct t5_decomp_entry {
    uint8_t prev_code;
    int8_t  prev_sign;
    uint8_t low_pos;
    int8_t  low_sign;
} t5_decomp_entry;

typedef struct t5_block_entry {
    uint32_t block_idx;
    uint8_t  pos_code; /* 1..121 */
    int8_t   sign;     /* +1 or -1 */
} t5_block_entry;

typedef struct t5_plane_desc {
    uint8_t  plane;
    uint32_t entry_start;
    uint32_t entry_count;
} t5_plane_desc;

typedef struct t5_row_desc {
    uint32_t plane_start;
    uint32_t plane_count;
} t5_row_desc;

typedef struct t5_bank_desc {
    uint32_t num_rows;
    uint32_t row_start;
} t5_bank_desc;

struct CsdHornerT5Plan {
    uint32_t         num_banks;
    uint32_t         total_rows;
    uint32_t         n_inner;
    uint32_t         num_blocks5;
    int64_t          denominator;
    uint32_t         max_a_bits;
    uint64_t         naf_nonzero_trits;
    uint64_t         stored_block_codes;
    t5_decomp_entry  pos_decomp[122];
    t5_bank_desc    *banks;
    t5_row_desc     *rows;
    t5_plane_desc   *planes;
    uint32_t         num_planes;
    uint32_t         planes_cap;
    t5_block_entry  *entries;
    uint32_t         num_entries;
    uint32_t         entries_cap;
};

static void build_t5_pos_decomp_table(t5_decomp_entry out_decomp[122]) {
    memset(out_decomp, 0, 122u * sizeof(t5_decomp_entry));
    for (uint32_t k = 1u; k <= 121u; k++) {
        int32_t rem = (int32_t)k;
        int8_t trits[5] = {0, 0, 0, 0, 0};
        for (uint32_t pos = 0u; pos < 5u; pos++) {
            int32_t r = rem % 3;
            if (r == 2) {
                r = -1;
                rem = (rem + 1) / 3;
            } else {
                rem = (rem - r) / 3;
            }
            trits[pos] = (int8_t)r;
        }
        uint32_t low_pos = 0u;
        for (uint32_t pos = 0u; pos < 5u; pos++) {
            if (trits[pos] != 0) { low_pos = pos; break; }
        }
        int8_t low_trit = trits[low_pos];
        int32_t prev_k = (int32_t)k - (int32_t)low_trit * (int32_t)MM_T5_POW3[low_pos];
        if (prev_k == 0) {
            out_decomp[k].prev_code = 0u;
            out_decomp[k].prev_sign = 1;
        } else if (prev_k > 0) {
            out_decomp[k].prev_code = (uint8_t)prev_k;
            out_decomp[k].prev_sign = 1;
        } else {
            out_decomp[k].prev_code = (uint8_t)(-prev_k);
            out_decomp[k].prev_sign = -1;
        }
        out_decomp[k].low_pos = (uint8_t)low_pos;
        out_decomp[k].low_sign = low_trit;
    }
}

static uint32_t int64_to_naf_planes(int64_t val, uint8_t out_planes[66], int8_t out_signs[66]) {
    if (val == 0) return 0u;
    int8_t sgn_global = (val > 0) ? 1 : -1;
    uint64_t mag = mm_abs_i64(val);
    uint32_t cnt = 0u;
    uint8_t plane = 0u;
    while (mag > 0ULL) {
        if ((mag & 1ULL) != 0ULL) {
            int32_t digit = 2 - (int32_t)(mag & 3ULL); /* +1 if mag%4==1 else -1 */
            if (digit > 0) mag -= 1ULL;
            else           mag += 1ULL;
            out_planes[cnt] = plane;
            out_signs[cnt] = (int8_t)((int32_t)sgn_global * digit);
            cnt++;
        }
        mag >>= 1;
        plane++;
    }
    return cnt;
}

static mm_i256 mm_i256_shl(mm_i256 a, uint32_t sh) {
    if (sh == 0u) return a;
    if (sh >= 256u) return mm_i256_zero();
    uint32_t wsh = sh >> 6;
    uint32_t bsh = sh & 63u;
    mm_i256 r = mm_i256_zero();
    for (uint32_t i = 0u; i + wsh < 4u; i++) {
        r.w[i + wsh] |= (a.w[i] << bsh);
        if (bsh != 0u && (i + wsh + 1u) < 4u) {
            r.w[i + wsh + 1u] |= (a.w[i] >> (64u - bsh));
        }
    }
    return r;
}

MM_API int csd_horner_t5_plan_create_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5Plan **out_plan
) {
    if (!out_plan || num_banks == 0u || !bank_rows || n_inner == 0u || !bank_a_mats || denominator <= 0) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;

    uint64_t tot_rows64 = 0ULL;
    for (uint32_t b = 0u; b < num_banks; b++) {
        if (bank_rows[b] > 0u && !bank_a_mats[b]) return MM_BAD_ARGUMENT;
        tot_rows64 += bank_rows[b];
        if (tot_rows64 > (1ULL << 24)) return MM_BAD_ARGUMENT;
    }
    if (tot_rows64 == 0ULL) return MM_BAD_ARGUMENT;
    uint32_t total_rows = (uint32_t)tot_rows64;
    uint32_t nb5 = (n_inner + 4u) / 5u;

    CsdHornerT5Plan *plan = (CsdHornerT5Plan *)calloc(1, sizeof(CsdHornerT5Plan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->num_banks = num_banks;
    plan->total_rows = total_rows;
    plan->n_inner = n_inner;
    plan->num_blocks5 = nb5;
    plan->denominator = denominator;
    build_t5_pos_decomp_table(plan->pos_decomp);

    uint32_t planes_cap = total_rows * 12u + 16u;
    uint32_t entries_cap = total_rows * nb5 * 4u + 64u;
    plan->banks   = (t5_bank_desc *)calloc(num_banks, sizeof(t5_bank_desc));
    plan->rows    = (t5_row_desc *)calloc(total_rows, sizeof(t5_row_desc));
    plan->planes  = (t5_plane_desc *)malloc((size_t)planes_cap * sizeof(t5_plane_desc));
    plan->entries = (t5_block_entry *)malloc((size_t)entries_cap * sizeof(t5_block_entry));
    int16_t *plane_grid = (int16_t *)calloc((size_t)66u * (size_t)nb5, sizeof(int16_t));

    if (!plan->banks || !plan->rows || !plan->planes || !plan->entries || !plane_grid) {
        free(plane_grid);
        csd_horner_t5_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t max_a_abs = 0ULL;
    uint64_t total_trits = 0ULL;
    uint32_t global_row = 0u;
    uint8_t naf_pl[66];
    int8_t  naf_sg[66];

    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].num_rows = bank_rows[b];
        plan->banks[b].row_start = global_row;
        const int64_t *a_mat = bank_a_mats[b];

        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const int64_t *ar = a_mat + (size_t)r * n_inner;
            uint64_t active_plane_mask_lo = 0ULL;
            uint64_t active_plane_mask_hi = 0ULL;

            for (uint32_t c = 0u; c < n_inner; c++) {
                int64_t val = ar[c];
                if (val == 0) continue;
                uint64_t av = mm_abs_i64(val);
                if (av > max_a_abs) max_a_abs = av;
                uint32_t b_idx = c / 5u;
                uint32_t pos = c % 5u;
                int16_t w3 = (int16_t)MM_T5_POW3[pos];
                uint32_t nt = int64_to_naf_planes(val, naf_pl, naf_sg);
                total_trits += nt;
                for (uint32_t ti = 0u; ti < nt; ti++) {
                    uint32_t p = naf_pl[ti];
                    plane_grid[(size_t)p * nb5 + b_idx] = (int16_t)(
                        plane_grid[(size_t)p * nb5 + b_idx] + (int16_t)naf_sg[ti] * w3
                    );
                    if (p < 64u) active_plane_mask_lo |= (1ULL << p);
                    else         active_plane_mask_hi |= (1ULL << (p - 64u));
                }
            }

            plan->rows[global_row].plane_start = plan->num_planes;
            uint32_t row_planes = 0u;

            for (int32_t p = 65; p >= 0; p--) {
                uint64_t bit = ((uint32_t)p < 64u)
                    ? ((active_plane_mask_lo >> (uint32_t)p) & 1ULL)
                    : ((active_plane_mask_hi >> ((uint32_t)p - 64u)) & 1ULL);
                if (bit == 0ULL) continue;

                int16_t *prow = plane_grid + (size_t)((uint32_t)p) * nb5;
                uint32_t e_start = plan->num_entries;
                uint32_t e_cnt = 0u;

                for (uint32_t b_idx = 0u; b_idx < nb5; b_idx++) {
                    int16_t sk = prow[b_idx];
                    if (sk == 0) continue;
                    prow[b_idx] = 0;
                    if (plan->num_entries >= entries_cap) {
                        if (entries_cap > (UINT32_MAX / 2u)) {
                            free(plane_grid);
                            csd_horner_t5_plan_destroy_c11(plan);
                            return MM_ALLOCATION_FAILED;
                        }
                        entries_cap *= 2u;
                        t5_block_entry *ne = (t5_block_entry *)realloc(
                            plan->entries, (size_t)entries_cap * sizeof(t5_block_entry)
                        );
                        if (!ne) {
                            free(plane_grid);
                            csd_horner_t5_plan_destroy_c11(plan);
                            return MM_ALLOCATION_FAILED;
                        }
                        plan->entries = ne;
                    }
                    plan->entries[plan->num_entries].block_idx = b_idx;
                    if (sk > 0) {
                        plan->entries[plan->num_entries].pos_code = (uint8_t)sk;
                        plan->entries[plan->num_entries].sign = 1;
                    } else {
                        plan->entries[plan->num_entries].pos_code = (uint8_t)(-sk);
                        plan->entries[plan->num_entries].sign = -1;
                    }
                    plan->num_entries++;
                    e_cnt++;
                }

                if (e_cnt > 0u) {
                    if (plan->num_planes >= planes_cap) {
                        if (planes_cap > (UINT32_MAX / 2u)) {
                            free(plane_grid);
                            csd_horner_t5_plan_destroy_c11(plan);
                            return MM_ALLOCATION_FAILED;
                        }
                        planes_cap *= 2u;
                        t5_plane_desc *np = (t5_plane_desc *)realloc(
                            plan->planes, (size_t)planes_cap * sizeof(t5_plane_desc)
                        );
                        if (!np) {
                            free(plane_grid);
                            csd_horner_t5_plan_destroy_c11(plan);
                            return MM_ALLOCATION_FAILED;
                        }
                        plan->planes = np;
                    }
                    plan->planes[plan->num_planes].plane = (uint8_t)p;
                    plan->planes[plan->num_planes].entry_start = e_start;
                    plan->planes[plan->num_planes].entry_count = e_cnt;
                    plan->num_planes++;
                    row_planes++;
                }
            }
            plan->rows[global_row].plane_count = row_planes;
        }
    }

    free(plane_grid);
    plan->max_a_bits = mm_bitlen64(max_a_abs);
    plan->naf_nonzero_trits = total_trits;
    plan->stored_block_codes = plan->num_entries;
    plan->planes_cap = planes_cap;
    plan->entries_cap = entries_cap;
    *out_plan = plan;
    return MM_OK;
}

MM_API uint64_t csd_horner_t5_plan_requested_bytes_c11(const CsdHornerT5Plan *plan) {
    if (!plan) return 0ULL;
    return (uint64_t)sizeof(*plan)
        + (uint64_t)plan->num_banks * (uint64_t)sizeof(*plan->banks)
        + (uint64_t)plan->total_rows * (uint64_t)sizeof(*plan->rows)
        + (uint64_t)plan->planes_cap * (uint64_t)sizeof(*plan->planes)
        + (uint64_t)plan->entries_cap * (uint64_t)sizeof(*plan->entries);
}

MM_API void csd_horner_t5_plan_destroy_c11(CsdHornerT5Plan *plan) {
    if (!plan) return;
    free(plan->banks);
    free(plan->rows);
    free(plan->planes);
    free(plan->entries);
    free(plan);
}

static int64_t t5_get_code_i64(
    const t5_decomp_entry pos_decomp[122],
    int64_t *b_tbl,
    uint32_t *b_ready,
    uint32_t col_gen,
    uint8_t pcode,
    uint64_t *io_tbl_adds,
    uint64_t *io_negations
) {
    if (b_ready[pcode] == col_gen) {
        return b_tbl[pcode];
    }
    t5_decomp_entry d = pos_decomp[pcode];
    int64_t prev_v = t5_get_code_i64(pos_decomp, b_tbl, b_ready, col_gen, d.prev_code, io_tbl_adds, io_negations);
    if (d.prev_sign < 0) {
        prev_v = -prev_v;
        (*io_negations)++;
    }
    int64_t elem = b_tbl[MM_T5_POW3[d.low_pos]];
    int64_t res = (d.low_sign > 0) ? (prev_v + elem) : (prev_v - elem);
    (*io_tbl_adds)++;
    b_tbl[pcode] = res;
    b_ready[pcode] = col_gen;
    return res;
}

static mm_i256 t5_get_code_i256(
    const t5_decomp_entry pos_decomp[122],
    mm_i256 *b_tbl,
    uint32_t *b_ready,
    uint32_t col_gen,
    uint8_t pcode,
    uint64_t *io_tbl_adds,
    uint64_t *io_negations
) {
    if (b_ready[pcode] == col_gen) {
        return b_tbl[pcode];
    }
    t5_decomp_entry d = pos_decomp[pcode];
    mm_i256 prev_v = t5_get_code_i256(pos_decomp, b_tbl, b_ready, col_gen, d.prev_code, io_tbl_adds, io_negations);
    if (d.prev_sign < 0) {
        prev_v = mm_i256_neg(prev_v);
        (*io_negations)++;
    }
    mm_i256 elem = b_tbl[MM_T5_POW3[d.low_pos]];
    mm_i256 res = (d.low_sign > 0) ? mm_i256_add(prev_v, elem) : mm_i256_sub(prev_v, elem);
    (*io_tbl_adds)++;
    b_tbl[pcode] = res;
    b_ready[pcode] = col_gen;
    return res;
}

MM_API int csd_horner_t5_execute_c11(
    const CsdHornerT5Plan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    int lazy_table,
    mm_csd_t5_counters *counters
) {
    if (!plan || p_cols == 0u || !b_mat || !bank_out_mats) return MM_BAD_ARGUMENT;
    for (uint32_t b = 0u; b < plan->num_banks; b++) {
        if (plan->banks[b].num_rows > 0u && !bank_out_mats[b]) return MM_BAD_ARGUMENT;
    }

    uint32_t width = plan->n_inner;
    uint32_t nb5 = plan->num_blocks5;
    int64_t denom = plan->denominator;
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)width * (size_t)p_cols);
    uint32_t req_bits = plan->max_a_bits + mm_bitlen64(max_b) + mm_ceil_log2_u32(width + 1u) + 3u;

    uint64_t c_tbl_adds = 0u, c_in_adds = 0u, c_bet_adds = 0u;
    uint64_t c_shifts = 0u, c_negs = 0u, c_divs = 0u, c_reads = 0u;

    uint32_t *ready = (uint32_t *)calloc((size_t)nb5 * 122u, sizeof(uint32_t));
    if (!ready) return MM_ALLOCATION_FAILED;

    if (req_bits <= 62u) {
        int64_t *tbl = (int64_t *)calloc((size_t)nb5 * 122u, sizeof(int64_t));
        if (!tbl) { free(ready); return MM_ALLOCATION_FAILED; }

        uint32_t col_gen = 0u;
        for (uint32_t col_j = 0u; col_j < p_cols; col_j++) {
            col_gen++;
            if (col_gen == 0u) {
                memset(ready, 0, (size_t)nb5 * 122u * sizeof(uint32_t));
                col_gen = 1u;
            }
            for (uint32_t b_idx = 0u; b_idx < nb5; b_idx++) {
                uint32_t start = b_idx * 5u;
                uint32_t len = ((width - start) < 5u) ? (width - start) : 5u;
                int64_t  *b_tbl   = tbl   + (size_t)b_idx * 122u;
                uint32_t *b_ready = ready + (size_t)b_idx * 122u;
                b_tbl[0] = 0;
                b_ready[0] = col_gen;
                for (uint32_t pos = 0u; pos < len; pos++) {
                    uint32_t scode = MM_T5_POW3[pos];
                    b_tbl[scode] = b_mat[(size_t)(start + pos) * p_cols + col_j];
                    b_ready[scode] = col_gen;
                }
                if (!lazy_table) {
                    uint32_t b_half = (MM_T5_POW3[len] - 1u) / 2u;
                    for (uint32_t k = 1u; k <= b_half; k++) {
                        (void)t5_get_code_i64(
                            plan->pos_decomp, b_tbl, b_ready, col_gen,
                            (uint8_t)k, &c_tbl_adds, &c_negs
                        );
                    }
                }
            }

            for (uint32_t b = 0u; b < plan->num_banks; b++) {
                uint32_t r_start = plan->banks[b].row_start;
                uint32_t m_rows  = plan->banks[b].num_rows;
                int64_t *out_mat = bank_out_mats[b];

                for (uint32_t r = 0u; r < m_rows; r++) {
                    const t5_row_desc *rdesc = &plan->rows[r_start + r];
                    int64_t total = 0;
                    int has_prev = 0;
                    uint8_t prev_plane = 0u;

                    for (uint32_t pi = 0u; pi < rdesc->plane_count; pi++) {
                        const t5_plane_desc *pdesc = &plan->planes[rdesc->plane_start + pi];
                        const t5_block_entry *ents = &plan->entries[pdesc->entry_start];
                        uint32_t ecnt = pdesc->entry_count;

                        uint32_t b0 = ents[0].block_idx;
                        uint8_t  c0 = ents[0].pos_code;
                        c_reads++;
                        int64_t plane_acc = (ready[(size_t)b0 * 122u + c0] == col_gen)
                            ? tbl[(size_t)b0 * 122u + c0]
                            : t5_get_code_i64(
                                plan->pos_decomp,
                                tbl + (size_t)b0 * 122u,
                                ready + (size_t)b0 * 122u,
                                col_gen, c0, &c_tbl_adds, &c_negs
                              );
                        if (ents[0].sign < 0) {
                            plane_acc = -plane_acc;
                            c_negs++;
                        }

                        for (uint32_t ei = 1u; ei < ecnt; ei++) {
                            uint32_t bi = ents[ei].block_idx;
                            uint8_t  ci = ents[ei].pos_code;
                            c_reads++;
                            int64_t v = (ready[(size_t)bi * 122u + ci] == col_gen)
                                ? tbl[(size_t)bi * 122u + ci]
                                : t5_get_code_i64(
                                    plan->pos_decomp,
                                    tbl + (size_t)bi * 122u,
                                    ready + (size_t)bi * 122u,
                                    col_gen, ci, &c_tbl_adds, &c_negs
                                  );
                            plane_acc = (ents[ei].sign > 0) ? (plane_acc + v) : (plane_acc - v);
                            c_in_adds++;
                        }

                        if (!has_prev) {
                            total = plane_acc;
                        } else {
                            uint32_t gap = (uint32_t)(prev_plane - pdesc->plane);
                            total = (int64_t)((uint64_t)total << gap) + plane_acc;
                            c_shifts++;
                            c_bet_adds++;
                        }
                        has_prev = 1;
                        prev_plane = pdesc->plane;
                    }

                    if (has_prev && prev_plane > 0u) {
                        total = (int64_t)((uint64_t)total << prev_plane);
                        c_shifts++;
                    }
                    if (denom != 1) {
                        total /= denom;
                        c_divs++;
                    }
                    out_mat[(size_t)r * p_cols + col_j] = total;
                }
            }
        }
        free(tbl);
    } else {
        /* Exact 256-bit wide fallback with int64_t output overflow checking */
        mm_i256 *tbl = (mm_i256 *)calloc((size_t)nb5 * 122u, sizeof(mm_i256));
        if (!tbl) { free(ready); return MM_ALLOCATION_FAILED; }

        uint32_t col_gen = 0u;
        for (uint32_t col_j = 0u; col_j < p_cols; col_j++) {
            col_gen++;
            if (col_gen == 0u) {
                memset(ready, 0, (size_t)nb5 * 122u * sizeof(uint32_t));
                col_gen = 1u;
            }
            for (uint32_t b_idx = 0u; b_idx < nb5; b_idx++) {
                uint32_t start = b_idx * 5u;
                uint32_t len = ((width - start) < 5u) ? (width - start) : 5u;
                mm_i256  *b_tbl   = tbl   + (size_t)b_idx * 122u;
                uint32_t *b_ready = ready + (size_t)b_idx * 122u;
                b_tbl[0] = mm_i256_zero();
                b_ready[0] = col_gen;
                for (uint32_t pos = 0u; pos < len; pos++) {
                    uint32_t scode = MM_T5_POW3[pos];
                    b_tbl[scode] = mm_i256_from_i64(b_mat[(size_t)(start + pos) * p_cols + col_j]);
                    b_ready[scode] = col_gen;
                }
                if (!lazy_table) {
                    uint32_t b_half = (MM_T5_POW3[len] - 1u) / 2u;
                    for (uint32_t k = 1u; k <= b_half; k++) {
                        (void)t5_get_code_i256(
                            plan->pos_decomp, b_tbl, b_ready, col_gen,
                            (uint8_t)k, &c_tbl_adds, &c_negs
                        );
                    }
                }
            }

            for (uint32_t b = 0u; b < plan->num_banks; b++) {
                uint32_t r_start = plan->banks[b].row_start;
                uint32_t m_rows  = plan->banks[b].num_rows;
                int64_t *out_mat = bank_out_mats[b];

                for (uint32_t r = 0u; r < m_rows; r++) {
                    const t5_row_desc *rdesc = &plan->rows[r_start + r];
                    mm_i256 total = mm_i256_zero();
                    int has_prev = 0;
                    uint8_t prev_plane = 0u;

                    for (uint32_t pi = 0u; pi < rdesc->plane_count; pi++) {
                        const t5_plane_desc *pdesc = &plan->planes[rdesc->plane_start + pi];
                        const t5_block_entry *ents = &plan->entries[pdesc->entry_start];
                        uint32_t ecnt = pdesc->entry_count;

                        uint32_t b0 = ents[0].block_idx;
                        uint8_t  c0 = ents[0].pos_code;
                        c_reads++;
                        mm_i256 plane_acc = t5_get_code_i256(
                            plan->pos_decomp, tbl + (size_t)b0 * 122u, ready + (size_t)b0 * 122u,
                            col_gen, c0, &c_tbl_adds, &c_negs
                        );
                        if (ents[0].sign < 0) {
                            plane_acc = mm_i256_neg(plane_acc);
                            c_negs++;
                        }

                        for (uint32_t ei = 1u; ei < ecnt; ei++) {
                            uint32_t bi = ents[ei].block_idx;
                            uint8_t  ci = ents[ei].pos_code;
                            c_reads++;
                            mm_i256 v = t5_get_code_i256(
                                plan->pos_decomp, tbl + (size_t)bi * 122u, ready + (size_t)bi * 122u,
                                col_gen, ci, &c_tbl_adds, &c_negs
                            );
                            plane_acc = (ents[ei].sign > 0) ? mm_i256_add(plane_acc, v) : mm_i256_sub(plane_acc, v);
                            c_in_adds++;
                        }

                        if (!has_prev) {
                            total = plane_acc;
                        } else {
                            uint32_t gap = (uint32_t)(prev_plane - pdesc->plane);
                            total = mm_i256_add(mm_i256_shl(total, gap), plane_acc);
                            c_shifts++;
                            c_bet_adds++;
                        }
                        has_prev = 1;
                        prev_plane = pdesc->plane;
                    }

                    if (has_prev && prev_plane > 0u) {
                        total = mm_i256_shl(total, prev_plane);
                        c_shifts++;
                    }
                    if (denom != 1) {
                        total = mm_i256_div_pos_i64(total, denom);
                        c_divs++;
                    }
                    if (mm_i256_to_i64_checked(total, &out_mat[(size_t)r * p_cols + col_j]) != MM_OK) {
                        free(tbl);
                        free(ready);
                        return MM_ERR_OVERFLOW;
                    }
                }
            }
        }
        free(tbl);
    }

    free(ready);

    if (counters) {
        uint64_t named_ops = c_tbl_adds + c_in_adds + c_bet_adds + c_shifts + c_negs + c_divs;
        counters->general_multiplications = 0ULL;
        counters->response_table_additions = c_tbl_adds;
        counters->within_plane_additions = c_in_adds;
        counters->between_plane_additions = c_bet_adds;
        counters->horner_shifts = c_shifts;
        counters->sign_negations = c_negs;
        counters->exact_divisions = c_divs;
        counters->total_named_scalar_ops = named_ops;
        counters->table_reads = c_reads;
        counters->naf_nonzero_trits = plan->naf_nonzero_trits;
        counters->stored_block_codes = plan->stored_block_codes;
    }
    return MM_OK;
}

MM_API int matmul_csd_horner_t5_i64_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    mm_csd_t5_counters *counters
) {
    CsdHornerT5Plan *plan = NULL;
    int st = csd_horner_t5_plan_create_c11(num_banks, bank_rows, n_inner, bank_a_mats, 1, &plan);
    if (st != MM_OK) return st;
    st = csd_horner_t5_execute_c11(plan, p_cols, b_mat, bank_out_mats, 1, counters);
    csd_horner_t5_plan_destroy_c11(plan);
    return st;
}

/* =========================================================================
 * Track 1.9: Universal Degree-3 Port-Connector Operator & Exact PortSolve
 * ========================================================================= */

typedef struct mm_port_dir_table {
    uint32_t *slot_idx;      /* [3 * N] padded neighbor indices */
    int64_t  *slot_gain_i64; /* [3 * N] exact integer edge gains */
    double   *slot_gain_f64; /* [3 * N] IEEE-754 binary64 edge gains */
    uint8_t  *row_deg;       /* [N] true incident degree in {0..3} */
    int64_t  *row_u_i64;     /* [N] row baseline vector */
    int64_t  *col_v_i64;     /* [N] column baseline vector */
    double   *row_u_f64;     /* [N] row baseline vector (double) */
    double   *col_v_f64;     /* [N] column baseline vector (double) */
    uint32_t  max_row_bits;  /* bit-width bound for fast 64-bit integer path */
    uint64_t  nnz_edges;     /* number of nonzero edge slots */
} mm_port_dir_table;

struct PortActionPlan {
    uint32_t            input_order_n;
    uint32_t            matrix_order;
    uint32_t            num_edges;
    mm_port_dir_table   fwd;
    mm_port_dir_table   rev;
    mm_port_action_info info;
};

static void mm_port_dir_free(mm_port_dir_table *t) {
    if (!t) return;
    free(t->slot_idx);
    free(t->slot_gain_i64);
    free(t->slot_gain_f64);
    free(t->row_deg);
    free(t->row_u_i64);
    free(t->col_v_i64);
    free(t->row_u_f64);
    free(t->col_v_f64);
    memset(t, 0, sizeof(*t));
}

static int mm_port_dir_init(
    mm_port_dir_table *t,
    uint32_t n_ord,
    uint32_t num_edges,
    const uint32_t *e_src,
    const uint32_t *e_dst,
    const int64_t *e_gains,
    const int64_t *u_vec,
    const int64_t *v_vec
) {
    memset(t, 0, sizeof(*t));
    t->slot_idx      = (uint32_t *)calloc((size_t)n_ord * 3u, sizeof(uint32_t));
    t->slot_gain_i64 = (int64_t *)calloc((size_t)n_ord * 3u, sizeof(int64_t));
    t->slot_gain_f64 = (double *)calloc((size_t)n_ord * 3u, sizeof(double));
    t->row_deg       = (uint8_t *)calloc(n_ord, sizeof(uint8_t));
    t->row_u_i64     = (int64_t *)malloc((size_t)n_ord * sizeof(int64_t));
    t->col_v_i64     = (int64_t *)malloc((size_t)n_ord * sizeof(int64_t));
    t->row_u_f64     = (double *)malloc((size_t)n_ord * sizeof(double));
    t->col_v_f64     = (double *)malloc((size_t)n_ord * sizeof(double));

    if (!t->slot_idx || !t->slot_gain_i64 || !t->slot_gain_f64 || !t->row_deg ||
        !t->row_u_i64 || !t->col_v_i64 || !t->row_u_f64 || !t->col_v_f64) {
        mm_port_dir_free(t);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t i = 0u; i < n_ord; i++) {
        t->row_u_i64[i] = u_vec[i];
        t->col_v_i64[i] = v_vec[i];
        t->row_u_f64[i] = (double)u_vec[i];
        t->col_v_f64[i] = (double)v_vec[i];
    }

    uint64_t active = 0ULL;
    for (uint32_t e = 0u; e < num_edges; e++) {
        uint32_t r = e_src[e];
        uint32_t c = e_dst[e];
        int64_t  g = e_gains[e];
        if (r >= n_ord || c >= n_ord) {
            mm_port_dir_free(t);
            return MM_BAD_ARGUMENT;
        }
        uint8_t deg = t->row_deg[r];
        if (deg >= 3u) {
            mm_port_dir_free(t);
            return MM_BAD_ARGUMENT;
        }
        size_t pos = (size_t)r * 3u + (size_t)deg;
        t->slot_idx[pos]      = c;
        t->slot_gain_i64[pos] = g;
        t->slot_gain_f64[pos] = (double)g;
        t->row_deg[r]         = (uint8_t)(deg + 1u);
        if (g != 0) active++;
    }
    t->nnz_edges = active;

    uint64_t max_v = mm_max_abs_i64(v_vec, n_ord);
    uint32_t n_log2 = mm_ceil_log2_u32(n_ord + 1u);
    uint32_t v_bits = (max_v > 0ULL) ? (mm_bitlen64(max_v) + n_log2) : 0u;
    uint32_t max_rbits = 0u;

    for (uint32_t i = 0u; i < n_ord; i++) {
        uint8_t deg = t->row_deg[i];
        size_t base = (size_t)i * 3u;
        if (deg == 2u) {
            t->slot_idx[base + 2u] = t->slot_idx[base + 1u];
        } else if (deg == 1u) {
            t->slot_idx[base + 1u] = t->slot_idx[base + 0u];
            t->slot_idx[base + 2u] = t->slot_idx[base + 0u];
        }
        uint32_t u_bits = (u_vec[i] != 0) ? (mm_bitlen64(mm_abs_i64(u_vec[i])) + n_log2) : 0u;
        uint64_t gmax = 0ULL;
        for (uint32_t s = 0u; s < 3u; s++) {
            uint64_t ga = mm_abs_i64(t->slot_gain_i64[base + s]);
            if (ga > gmax) gmax = ga;
        }
        uint32_t e_bits = (gmax > 0ULL) ? (mm_bitlen64(gmax) + 2u) : 0u;
        uint32_t rb = u_bits;
        if (v_bits > rb) rb = v_bits;
        if (e_bits > rb) rb = e_bits;
        if (rb + 3u > max_rbits) max_rbits = rb + 3u;
    }
    t->max_row_bits = max_rbits;
    return MM_OK;
}

MM_API int port_action_prepare_c11(
    uint32_t input_order_n,
    uint32_t matrix_order,
    uint32_t num_edges,
    const uint32_t *edge_rows,
    const uint32_t *edge_cols,
    const int64_t *edge_gains,
    const int64_t *row_u,
    const int64_t *col_v,
    PortActionPlan **out_plan,
    mm_port_action_info *out_info
) {
    if (!out_plan || matrix_order == 0u || !row_u || !col_v) {
        return MM_BAD_ARGUMENT;
    }
    if (num_edges > 0u && (!edge_rows || !edge_cols || !edge_gains)) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;

    if (input_order_n > 0u) {
        uint64_t expected_ord = 2ULL * (uint64_t)input_order_n * (uint64_t)input_order_n - (uint64_t)input_order_n;
        if (expected_ord != (uint64_t)matrix_order) {
            return MM_BAD_ARGUMENT;
        }
    }

    PortActionPlan *plan = (PortActionPlan *)calloc(1, sizeof(PortActionPlan));
    if (!plan) return MM_ALLOCATION_FAILED;

    plan->input_order_n = input_order_n;
    plan->matrix_order  = matrix_order;
    plan->num_edges     = num_edges;

    int st = mm_port_dir_init(&plan->fwd, matrix_order, num_edges, edge_rows, edge_cols, edge_gains, row_u, col_v);
    if (st != MM_OK) {
        free(plan);
        return st;
    }
    st = mm_port_dir_init(&plan->rev, matrix_order, num_edges, edge_cols, edge_rows, edge_gains, col_v, row_u);
    if (st != MM_OK) {
        mm_port_dir_free(&plan->fwd);
        free(plan);
        return st;
    }

    uint64_t N = matrix_order;
    uint64_t E = num_edges;
    plan->info.input_order_n          = input_order_n;
    plan->info.matrix_order           = N;
    plan->info.directed_edges         = E;
    plan->info.dense_f64_bytes        = 8ULL * N * N;
    plan->info.c11_one_dir_bytes      = 52ULL * N;
    plan->info.c11_two_dir_bytes      = 88ULL * N;
    plan->info.padded64_one_dir_bytes = 64ULL * N;
    plan->info.padded64_two_dir_bytes = 112ULL * N;
    plan->info.csr_u32_one_dir_bytes  = 16ULL * N + 4ULL * (N + 1ULL) + 12ULL * E;
    plan->info.csr_64_one_dir_bytes   = 16ULL * N + 8ULL * (N + 1ULL) + 16ULL * E;

    if (out_info) *out_info = plan->info;
    *out_plan = plan;
    return MM_OK;
}

MM_API void port_action_destroy_c11(PortActionPlan *plan) {
    if (!plan) return;
    mm_port_dir_free(&plan->fwd);
    mm_port_dir_free(&plan->rev);
    free(plan);
}

MM_API int port_action_apply_c11(
    const PortActionPlan *plan,
    int transpose,
    int use_double,
    uint32_t rhs_cols,
    const void *x_in,
    void *y_out,
    mm_int_counters *counters
) {
    if (!plan || rhs_cols == 0u || !x_in || !y_out) {
        return MM_BAD_ARGUMENT;
    }

    const mm_port_dir_table *dir = (transpose != 0) ? &plan->rev : &plan->fwd;
    uint32_t n_ord = plan->matrix_order;

    if (counters) {
        uint64_t N = n_ord;
        uint64_t D = rhs_cols;
        uint64_t muls = (2ULL * N + 3ULL * N) * D;
        uint64_t adds = ((N > 1ULL ? (N - 1ULL) : 0ULL) * 2ULL + 4ULL * N) * D;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0ULL;
        counters->total_scalar_ops = muls + adds;
    }

    if (use_double != 0) {
        const double * __restrict x = (const double *)x_in;
        double * __restrict y = (double *)y_out;
        const uint32_t * __restrict ip = dir->slot_idx;
        const double   * __restrict gp = dir->slot_gain_f64;
        const double   * __restrict up = dir->row_u_f64;
        const double   * __restrict vp = dir->col_v_f64;

        if (rhs_cols == 1u) {
            double sum_x = 0.0;
            double dot_vx = 0.0;
            for (uint32_t j = 0u; j < n_ord; j++) {
                double xj = x[j];
                sum_x += xj;
                dot_vx += vp[j] * xj;
            }
            uint32_t i = 0u;
            for (; i + 1u < n_ord; i += 2u) {
                uint32_t j0 = ip[0], j1 = ip[1], j2 = ip[2];
                uint32_t j3 = ip[3], j4 = ip[4], j5 = ip[5];
                y[i]      = up[i]      * sum_x + dot_vx + gp[0] * x[j0] + gp[1] * x[j1] + gp[2] * x[j2];
                y[i + 1u] = up[i + 1u] * sum_x + dot_vx + gp[3] * x[j3] + gp[4] * x[j4] + gp[5] * x[j5];
                ip += 6;
                gp += 6;
            }
            for (; i < n_ord; i++) {
                uint32_t j0 = ip[0], j1 = ip[1], j2 = ip[2];
                y[i] = up[i] * sum_x + dot_vx + gp[0] * x[j0] + gp[1] * x[j1] + gp[2] * x[j2];
                ip += 3;
                gp += 3;
            }
            return MM_OK;
        }

        if (rhs_cols == 8u) {
            double sum_x8[8]  = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double dot_vx8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (uint32_t j = 0u; j < n_ord; j++) {
                const double * __restrict xj = x + (size_t)j * 8u;
                double vj = vp[j];
                for (uint32_t c = 0u; c < 8u; c++) {
                    double v = xj[c];
                    sum_x8[c]  += v;
                    dot_vx8[c] += vj * v;
                }
            }
            for (uint32_t i = 0u; i < n_ord; i++) {
                double * __restrict yi = y + (size_t)i * 8u;
                const double *x0 = x + (size_t)ip[0] * 8u;
                const double *x1 = x + (size_t)ip[1] * 8u;
                const double *x2 = x + (size_t)ip[2] * 8u;
                double ui = up[i];
                double g0 = gp[0], g1 = gp[1], g2 = gp[2];
                for (uint32_t c = 0u; c < 8u; c++) {
                    yi[c] = ui * sum_x8[c] + dot_vx8[c] + g0 * x0[c] + g1 * x1[c] + g2 * x2[c];
                }
                ip += 3;
                gp += 3;
            }
            return MM_OK;
        }

        double sum_stack[16];
        double dot_stack[16];
        double *sum_x = (rhs_cols <= 16u) ? sum_stack : (double *)calloc(rhs_cols, sizeof(double));
        double *dot_vx = (rhs_cols <= 16u) ? dot_stack : (double *)calloc(rhs_cols, sizeof(double));
        if (!sum_x || !dot_vx) {
            if (rhs_cols > 16u) { free(sum_x); free(dot_vx); }
            return MM_ALLOCATION_FAILED;
        }
        if (rhs_cols <= 16u) {
            memset(sum_x, 0, (size_t)rhs_cols * sizeof(double));
            memset(dot_vx, 0, (size_t)rhs_cols * sizeof(double));
        }
        for (uint32_t j = 0u; j < n_ord; j++) {
            const double * __restrict xj = x + (size_t)j * rhs_cols;
            double vj = vp[j];
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                double v = xj[c];
                sum_x[c]  += v;
                dot_vx[c] += vj * v;
            }
        }
        for (uint32_t i = 0u; i < n_ord; i++) {
            double * __restrict yi = y + (size_t)i * rhs_cols;
            const double *x0 = x + (size_t)ip[0] * rhs_cols;
            const double *x1 = x + (size_t)ip[1] * rhs_cols;
            const double *x2 = x + (size_t)ip[2] * rhs_cols;
            double ui = up[i];
            double g0 = gp[0], g1 = gp[1], g2 = gp[2];
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                yi[c] = ui * sum_x[c] + dot_vx[c] + g0 * x0[c] + g1 * x1[c] + g2 * x2[c];
            }
            ip += 3;
            gp += 3;
        }
        if (rhs_cols > 16u) {
            free(sum_x);
            free(dot_vx);
        }
        return MM_OK;
    }

    /* Exact int64_t execution with automatic 256-bit overflow safety */
    {
        const int64_t * __restrict x = (const int64_t *)x_in;
        int64_t * __restrict y = (int64_t *)y_out;
        const uint32_t * __restrict ip = dir->slot_idx;
        const int64_t  * __restrict gp = dir->slot_gain_i64;
        const int64_t  * __restrict up = dir->row_u_i64;
        const int64_t  * __restrict vp = dir->col_v_i64;

        uint64_t max_x = mm_max_abs_i64(x, (size_t)n_ord * (size_t)rhs_cols);
        if (max_x == 0ULL) {
            memset(y, 0, (size_t)n_ord * (size_t)rhs_cols * sizeof(int64_t));
            return MM_OK;
        }

        uint32_t req_bits = dir->max_row_bits + mm_bitlen64(max_x);
        if (req_bits <= 62u) {
            if (rhs_cols == 1u) {
                int64_t sum_x = 0;
                int64_t dot_vx = 0;
                for (uint32_t j = 0u; j < n_ord; j++) {
                    int64_t xj = x[j];
                    sum_x  += xj;
                    dot_vx += vp[j] * xj;
                }
                for (uint32_t i = 0u; i < n_ord; i++) {
                    y[i] = up[i] * sum_x + dot_vx + gp[0] * x[ip[0]] + gp[1] * x[ip[1]] + gp[2] * x[ip[2]];
                    ip += 3;
                    gp += 3;
                }
                return MM_OK;
            }

            int64_t sum_stack[16];
            int64_t dot_stack[16];
            int64_t *sum_x = (rhs_cols <= 16u) ? sum_stack : (int64_t *)calloc(rhs_cols, sizeof(int64_t));
            int64_t *dot_vx = (rhs_cols <= 16u) ? dot_stack : (int64_t *)calloc(rhs_cols, sizeof(int64_t));
            if (!sum_x || !dot_vx) {
                if (rhs_cols > 16u) { free(sum_x); free(dot_vx); }
                return MM_ALLOCATION_FAILED;
            }
            if (rhs_cols <= 16u) {
                memset(sum_x, 0, (size_t)rhs_cols * sizeof(int64_t));
                memset(dot_vx, 0, (size_t)rhs_cols * sizeof(int64_t));
            }
            for (uint32_t j = 0u; j < n_ord; j++) {
                const int64_t * __restrict xj = x + (size_t)j * rhs_cols;
                int64_t vj = vp[j];
                for (uint32_t c = 0u; c < rhs_cols; c++) {
                    int64_t v = xj[c];
                    sum_x[c]  += v;
                    dot_vx[c] += vj * v;
                }
            }
            for (uint32_t i = 0u; i < n_ord; i++) {
                int64_t * __restrict yi = y + (size_t)i * rhs_cols;
                const int64_t *x0 = x + (size_t)ip[0] * rhs_cols;
                const int64_t *x1 = x + (size_t)ip[1] * rhs_cols;
                const int64_t *x2 = x + (size_t)ip[2] * rhs_cols;
                int64_t ui = up[i];
                int64_t g0 = gp[0], g1 = gp[1], g2 = gp[2];
                for (uint32_t c = 0u; c < rhs_cols; c++) {
                    yi[c] = ui * sum_x[c] + dot_vx[c] + g0 * x0[c] + g1 * x1[c] + g2 * x2[c];
                }
                ip += 3;
                gp += 3;
            }
            if (rhs_cols > 16u) {
                free(sum_x);
                free(dot_vx);
            }
            return MM_OK;
        }

        mm_i128 *sum_x128 = (mm_i128 *)calloc(rhs_cols, sizeof(mm_i128));
        mm_i256 *dot_vx256 = (mm_i256 *)calloc(rhs_cols, sizeof(mm_i256));
        if (!sum_x128 || !dot_vx256) {
            free(sum_x128);
            free(dot_vx256);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t j = 0u; j < n_ord; j++) {
            const int64_t *xj = x + (size_t)j * rhs_cols;
            mm_i128 vj128 = mm_i128_from_i64(vp[j]);
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                mm_i128 xc128 = mm_i128_from_i64(xj[c]);
                sum_x128[c]  = mm_i128_add(sum_x128[c], xc128);
                dot_vx256[c] = mm_i256_add(dot_vx256[c], mm_i256_mul_i128(vj128, xc128));
            }
        }
        int st_out = MM_OK;
        for (uint32_t i = 0u; i < n_ord && st_out == MM_OK; i++) {
            int64_t *yi = y + (size_t)i * rhs_cols;
            const int64_t *x0 = x + (size_t)ip[0] * rhs_cols;
            const int64_t *x1 = x + (size_t)ip[1] * rhs_cols;
            const int64_t *x2 = x + (size_t)ip[2] * rhs_cols;
            mm_i128 ui128 = mm_i128_from_i64(up[i]);
            mm_i128 g0_128 = mm_i128_from_i64(gp[0]);
            mm_i128 g1_128 = mm_i128_from_i64(gp[1]);
            mm_i128 g2_128 = mm_i128_from_i64(gp[2]);
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                mm_i256 acc = mm_i256_add(mm_i256_mul_i128(ui128, sum_x128[c]), dot_vx256[c]);
                acc = mm_i256_add(acc, mm_i256_mul_i128(g0_128, mm_i128_from_i64(x0[c])));
                acc = mm_i256_add(acc, mm_i256_mul_i128(g1_128, mm_i128_from_i64(x1[c])));
                acc = mm_i256_add(acc, mm_i256_mul_i128(g2_128, mm_i128_from_i64(x2[c])));
                if (mm_i256_to_i64_checked(acc, &yi[c]) != MM_OK) {
                    st_out = MM_ERR_OVERFLOW;
                    break;
                }
            }
            ip += 3;
            gp += 3;
        }
        free(sum_x128);
        free(dot_vx256);
        return st_out;
    }
}

/* ---------- Exact Schur-Complement + 2x2 Woodbury Linear Solver over F_65537 ---------- */

#define MM_PORT_PRIME 65537u

static uint32_t mm_mod_f65537(int64_t x) {
    int64_t r = x % (int64_t)MM_PORT_PRIME;
    if (r < 0) r += (int64_t)MM_PORT_PRIME;
    return (uint32_t)r;
}

static uint32_t mm_inv_f65537(uint32_t a) {
    if (a == 0u) return 0u;
    uint64_t base = (uint64_t)a;
    uint64_t res = 1ULL;
    uint32_t exp = MM_PORT_PRIME - 2u; /* 65535 */
    while (exp != 0u) {
        if ((exp & 1u) != 0u) {
            res = (res * base) % (uint64_t)MM_PORT_PRIME;
        }
        base = (base * base) % (uint64_t)MM_PORT_PRIME;
        exp >>= 1;
    }
    return (uint32_t)res;
}

static int mm_invert_dense_f65537(uint32_t n, const uint32_t *mat, uint32_t *out_inv, uint64_t *io_muls, uint64_t *io_adds) {
    uint32_t w = 2u * n;
    uint32_t *aug = (uint32_t *)calloc((size_t)n * (size_t)w, sizeof(uint32_t));
    if (!aug) return MM_ALLOCATION_FAILED;

    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            aug[(size_t)i * w + j] = mat[(size_t)i * n + j] % MM_PORT_PRIME;
        }
        aug[(size_t)i * w + (n + i)] = 1u;
    }

    for (uint32_t col = 0u; col < n; col++) {
        uint32_t piv = n;
        for (uint32_t r = col; r < n; r++) {
            if (aug[(size_t)r * w + col] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == n) {
            free(aug);
            return MM_BAD_ARGUMENT;
        }
        if (piv != col) {
            for (uint32_t j = col; j < w; j++) {
                uint32_t tmp = aug[(size_t)col * w + j];
                aug[(size_t)col * w + j] = aug[(size_t)piv * w + j];
                aug[(size_t)piv * w + j] = tmp;
            }
        }
        uint32_t inv_p = mm_inv_f65537(aug[(size_t)col * w + col]);
        for (uint32_t j = col; j < w; j++) {
            aug[(size_t)col * w + j] = (uint32_t)(((uint64_t)aug[(size_t)col * w + j] * inv_p) % (uint64_t)MM_PORT_PRIME);
        }
        if (io_muls) *io_muls += (uint64_t)(w - col);

        for (uint32_t r = 0u; r < n; r++) {
            if (r == col) continue;
            uint32_t fac = aug[(size_t)r * w + col];
            if (fac == 0u) continue;
            uint32_t *rr = aug + (size_t)r * w;
            const uint32_t *cr = aug + (size_t)col * w;
            for (uint32_t j = col; j < w; j++) {
                uint32_t sub = (uint32_t)(((uint64_t)fac * cr[j]) % (uint64_t)MM_PORT_PRIME);
                rr[j] = (rr[j] + MM_PORT_PRIME - sub) % MM_PORT_PRIME;
            }
            if (io_muls) *io_muls += (uint64_t)(w - col);
            if (io_adds) *io_adds += (uint64_t)(w - col);
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        memcpy(out_inv + (size_t)i * n, aug + (size_t)i * w + n, (size_t)n * sizeof(uint32_t));
    }
    free(aug);
    return MM_OK;
}

struct PortSolvePlan {
    uint32_t  n;
    uint32_t  order_N;
    uint32_t *w;          /* [n * n] */
    uint32_t *r_left;     /* [n * (n - 1)] */
    uint32_t *r_right;    /* [n * (n - 1)] */
    uint32_t *c_left;     /* [n * (n - 1)] */
    uint32_t *c_right;    /* [n * (n - 1)] */
    uint32_t *left_inv;   /* [n * (n - 1)] */
    uint32_t *right_inv;  /* [n * (n - 1)] */
    uint32_t *ratio;      /* [n * (n - 1)] */
    uint32_t *h;          /* [n * n] */
    uint32_t *alpha;      /* [n * n] */
    uint32_t *schur_inv;  /* [n * n] */
    uint32_t *u_int;      /* [N] */
    uint32_t *v_int;      /* [N] */
    uint32_t *resp0;      /* [N] E^{-1} * u_int */
    uint32_t *resp1;      /* [N] E^{-1} * 1_N */
    uint32_t  small_inv[4]; /* 2x2 (I + V^T * R)^{-1} */
    uint32_t *row_perm;   /* [N] external row index for internal row i */
    uint32_t *col_perm;   /* [N] external col index for internal col j */
    /* Pre-allocated scratch buffers so port_solve_c11 performs 0 heap allocations */
    uint32_t *scratch_rhs;
    uint32_t *scratch_c;
    uint32_t *scratch_red;
    uint32_t *scratch_a;
    uint32_t *scratch_z;
};

static void mm_port_solve_sparse_internal(
    const PortSolvePlan *plan,
    const uint32_t *rhs_int,
    uint32_t *z_out,
    uint64_t *io_muls,
    uint64_t *io_adds
) {
    uint32_t n = plan->n;
    uint32_t nm1 = (n > 1u) ? (n - 1u) : 0u;
    const uint32_t *s = rhs_int;
    const uint32_t *t = rhs_int + (size_t)n * (size_t)n;
    uint32_t *c_mat = plan->scratch_c;
    uint32_t *reduced = plan->scratch_red;
    uint32_t *a_vec = plan->scratch_a;

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t *ci = c_mat + (size_t)i * n;
        ci[0] = 0u;
        const uint32_t *rat_i = plan->ratio + (size_t)i * nm1;
        const uint32_t *rinv_i = plan->right_inv + (size_t)i * nm1;
        const uint32_t *ti = t + (size_t)i * nm1;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            uint64_t val = (uint64_t)rat_i[k] * (uint64_t)ci[k] + (uint64_t)rinv_i[k] * (uint64_t)ti[k];
            ci[k + 1u] = (uint32_t)(val % (uint64_t)MM_PORT_PRIME);
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint64_t acc = 0ULL;
        const uint32_t *wi = plan->w + (size_t)i * n;
        const uint32_t *si = s + (size_t)i * n;
        const uint32_t *ali = plan->alpha + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t wc = (uint32_t)(((uint64_t)wi[j] * (uint64_t)c_mat[(size_t)j * n + i]) % (uint64_t)MM_PORT_PRIME);
            uint32_t diff = (si[j] + MM_PORT_PRIME - wc) % MM_PORT_PRIME;
            acc += (uint64_t)ali[j] * (uint64_t)diff;
        }
        reduced[i] = (uint32_t)(acc % (uint64_t)MM_PORT_PRIME);
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint64_t acc = 0ULL;
        const uint32_t *sinv_i = plan->schur_inv + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            acc += (uint64_t)sinv_i[j] * (uint64_t)reduced[j];
        }
        a_vec[i] = (uint32_t)(acc % (uint64_t)MM_PORT_PRIME);
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint64_t ai = (uint64_t)a_vec[i];
        const uint32_t *hi = plan->h + (size_t)i * n;
        const uint32_t *ci = c_mat + (size_t)i * n;
        uint32_t *pi = z_out + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            pi[j] = (uint32_t)(((uint64_t)hi[j] * ai + (uint64_t)ci[j]) % (uint64_t)MM_PORT_PRIME);
        }
    }

    uint32_t *conn_base = z_out + (size_t)n * (size_t)n;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t last = 0u;
        const uint32_t *wi = plan->w + (size_t)i * n;
        const uint32_t *si = s + (size_t)i * n;
        const uint32_t *linv_i = plan->left_inv + (size_t)i * nm1;
        const uint32_t *rr_i = plan->r_right + (size_t)i * nm1;
        uint32_t *conni = conn_base + (size_t)i * nm1;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            uint32_t wp_ki = (uint32_t)(((uint64_t)wi[k] * (uint64_t)z_out[(size_t)k * n + i]) % (uint64_t)MM_PORT_PRIME);
            uint32_t need_ik = (si[k] + MM_PORT_PRIME - wp_ki) % MM_PORT_PRIME;
            uint32_t rem = (need_ik + MM_PORT_PRIME - last) % MM_PORT_PRIME;
            uint32_t ck = (uint32_t)(((uint64_t)linv_i[k] * (uint64_t)rem) % (uint64_t)MM_PORT_PRIME);
            conni[k] = ck;
            last = (uint32_t)(((uint64_t)rr_i[k] * (uint64_t)ck) % (uint64_t)MM_PORT_PRIME);
        }
    }

    if (io_muls) {
        uint64_t nn = (uint64_t)n * (uint64_t)n;
        uint64_t nc = (uint64_t)n * (uint64_t)nm1;
        *io_muls += 4ULL * nn + 5ULL * nc;
    }
    if (io_adds) {
        uint64_t nn = (uint64_t)n * (uint64_t)n;
        uint64_t nc = (uint64_t)n * (uint64_t)nm1;
        *io_adds += 3ULL * nn + 4ULL * nc;
    }
}

MM_API void port_solve_destroy_c11(PortSolvePlan *plan) {
    if (!plan) return;
    free(plan->w);
    free(plan->r_left);
    free(plan->r_right);
    free(plan->c_left);
    free(plan->c_right);
    free(plan->left_inv);
    free(plan->right_inv);
    free(plan->ratio);
    free(plan->h);
    free(plan->alpha);
    free(plan->schur_inv);
    free(plan->u_int);
    free(plan->v_int);
    free(plan->resp0);
    free(plan->resp1);
    free(plan->row_perm);
    free(plan->col_perm);
    free(plan->scratch_rhs);
    free(plan->scratch_c);
    free(plan->scratch_red);
    free(plan->scratch_a);
    free(plan->scratch_z);
    free(plan);
}

MM_API int port_solve_prepare_c11(
    uint32_t n_grid,
    const int64_t *external_w,
    const int64_t *row_left,
    const int64_t *row_right,
    const int64_t *col_left,
    const int64_t *col_right,
    const int64_t *u_int,
    const int64_t *v_int,
    const uint32_t *row_perm,
    const uint32_t *col_perm,
    PortSolvePlan **out_plan,
    mm_int_counters *prep_counters
) {
    if (!out_plan || n_grid == 0u || n_grid > 16000u || !external_w || !u_int || !v_int) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;

    uint32_t n = n_grid;
    uint32_t N = 2u * n * n - n;
    uint32_t nm1 = (n > 1u) ? (n - 1u) : 0u;
    size_t nn_sz = (size_t)n * (size_t)n;
    size_t nc_sz = (nm1 > 0u) ? ((size_t)n * (size_t)nm1) : 1u;

    PortSolvePlan *plan = (PortSolvePlan *)calloc(1, sizeof(PortSolvePlan));
    uint32_t *schur = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    uint8_t  *seen_r = (uint8_t *)calloc(N, sizeof(uint8_t));
    uint8_t  *seen_c = (uint8_t *)calloc(N, sizeof(uint8_t));
    if (!plan || !schur || !seen_r || !seen_c) {
        free(plan); free(schur); free(seen_r); free(seen_c);
        return MM_ALLOCATION_FAILED;
    }

    plan->n           = n;
    plan->order_N     = N;
    plan->w           = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    plan->r_left      = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->r_right     = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->c_left      = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->c_right     = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->left_inv    = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->right_inv   = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->ratio       = (uint32_t *)malloc(nc_sz * sizeof(uint32_t));
    plan->h           = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    plan->alpha       = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    plan->schur_inv   = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    plan->u_int       = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->v_int       = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->resp0       = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->resp1       = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->row_perm    = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->col_perm    = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->scratch_rhs = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    plan->scratch_c   = (uint32_t *)malloc(nn_sz * sizeof(uint32_t));
    plan->scratch_red = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    plan->scratch_a   = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    plan->scratch_z   = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));

    if (!plan->w || !plan->r_left || !plan->r_right || !plan->c_left || !plan->c_right ||
        !plan->left_inv || !plan->right_inv || !plan->ratio || !plan->h || !plan->alpha ||
        !plan->schur_inv || !plan->u_int || !plan->v_int || !plan->resp0 || !plan->resp1 ||
        !plan->row_perm || !plan->col_perm || !plan->scratch_rhs || !plan->scratch_c ||
        !plan->scratch_red || !plan->scratch_a || !plan->scratch_z) {
        free(schur); free(seen_r); free(seen_c);
        port_solve_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t idx = 0u; idx < N; idx++) {
        uint32_t rp = row_perm ? row_perm[idx] : idx;
        uint32_t cp = col_perm ? col_perm[idx] : idx;
        if (rp >= N || cp >= N || seen_r[rp] || seen_c[cp]) {
            free(schur); free(seen_r); free(seen_c);
            port_solve_destroy_c11(plan);
            return MM_BAD_ARGUMENT;
        }
        seen_r[rp] = 1u;
        seen_c[cp] = 1u;
        plan->row_perm[idx] = rp;
        plan->col_perm[idx] = cp;
        plan->u_int[idx] = mm_mod_f65537(u_int[idx]);
        plan->v_int[idx] = mm_mod_f65537(v_int[idx]);
    }
    free(seen_r);
    free(seen_c);

    for (size_t idx = 0u; idx < nn_sz; idx++) {
        plan->w[idx] = mm_mod_f65537(external_w[idx]);
    }

    uint64_t pmuls = 0ULL, padds = 0ULL;
    for (uint32_t i = 0u; i < n; i++) {
        plan->h[(size_t)i * n + 0u] = 1u;
        plan->alpha[(size_t)i * n + 0u] = 1u;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            size_t cidx = (size_t)i * nm1 + k;
            uint32_t rl = row_left  ? mm_mod_f65537(row_left[cidx])  : 1u;
            uint32_t rr = row_right ? mm_mod_f65537(row_right[cidx]) : 1u;
            uint32_t cl = col_left  ? mm_mod_f65537(col_left[cidx])  : 1u;
            uint32_t cr = col_right ? mm_mod_f65537(col_right[cidx]) : 1u;
            if (rl == 0u || rr == 0u || cr == 0u) {
                free(schur);
                port_solve_destroy_c11(plan);
                return MM_BAD_ARGUMENT;
            }
            uint32_t linv = mm_inv_f65537(rl);
            uint32_t rinv = mm_inv_f65537(cr);
            uint32_t rrinv = mm_inv_f65537(rr);
            uint32_t rat = (uint32_t)(((uint64_t)(MM_PORT_PRIME - cl) * (uint64_t)rinv) % (uint64_t)MM_PORT_PRIME);
            uint32_t rrat = (uint32_t)(((uint64_t)(MM_PORT_PRIME - rl) * (uint64_t)rrinv) % (uint64_t)MM_PORT_PRIME);

            plan->r_left[cidx]    = rl;
            plan->r_right[cidx]   = rr;
            plan->c_left[cidx]    = cl;
            plan->c_right[cidx]   = cr;
            plan->left_inv[cidx]  = linv;
            plan->right_inv[cidx] = rinv;
            plan->ratio[cidx]     = rat;

            plan->h[(size_t)i * n + (k + 1u)] =
                (uint32_t)(((uint64_t)plan->h[(size_t)i * n + k] * (uint64_t)rat) % (uint64_t)MM_PORT_PRIME);
            plan->alpha[(size_t)i * n + (k + 1u)] =
                (uint32_t)(((uint64_t)plan->alpha[(size_t)i * n + k] * (uint64_t)rrat) % (uint64_t)MM_PORT_PRIME);
            pmuls += 4ULL;
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            uint64_t aw = ((uint64_t)plan->alpha[(size_t)i * n + j] * (uint64_t)plan->w[(size_t)i * n + j]) % (uint64_t)MM_PORT_PRIME;
            schur[(size_t)i * n + j] = (uint32_t)((aw * (uint64_t)plan->h[(size_t)j * n + i]) % (uint64_t)MM_PORT_PRIME);
            pmuls += 2ULL;
        }
    }

    int st = mm_invert_dense_f65537(n, schur, plan->schur_inv, &pmuls, &padds);
    free(schur);
    if (st != MM_OK) {
        port_solve_destroy_c11(plan);
        return st;
    }

    /* Solve sparse core on U = [u_int, 1_N] and invert 2x2 capacitance matrix (I_2 + V^T * R) */
    mm_port_solve_sparse_internal(plan, plan->u_int, plan->resp0, &pmuls, &padds);
    for (uint32_t idx = 0u; idx < N; idx++) {
        plan->scratch_rhs[idx] = 1u;
    }
    mm_port_solve_sparse_internal(plan, plan->scratch_rhs, plan->resp1, &pmuls, &padds);

    uint64_t s00 = 1ULL, s01 = 0ULL, s10 = 0ULL, s11 = 1ULL;
    for (uint32_t idx = 0u; idx < N; idx++) {
        uint64_t r0 = plan->resp0[idx];
        uint64_t r1 = plan->resp1[idx];
        uint64_t vi = plan->v_int[idx];
        s00 += r0;
        s01 += r1;
        s10 += vi * r0;
        s11 += vi * r1;
    }
    pmuls += 2ULL * (uint64_t)N;
    padds += 4ULL * (uint64_t)N;

    uint32_t m00 = (uint32_t)(s00 % (uint64_t)MM_PORT_PRIME);
    uint32_t m01 = (uint32_t)(s01 % (uint64_t)MM_PORT_PRIME);
    uint32_t m10 = (uint32_t)(s10 % (uint64_t)MM_PORT_PRIME);
    uint32_t m11 = (uint32_t)(s11 % (uint64_t)MM_PORT_PRIME);

    uint32_t p_diag = (uint32_t)(((uint64_t)m00 * (uint64_t)m11) % (uint64_t)MM_PORT_PRIME);
    uint32_t p_off  = (uint32_t)(((uint64_t)m01 * (uint64_t)m10) % (uint64_t)MM_PORT_PRIME);
    uint32_t det2   = (p_diag + MM_PORT_PRIME - p_off) % MM_PORT_PRIME;
    if (det2 == 0u) {
        port_solve_destroy_c11(plan);
        return MM_BAD_ARGUMENT;
    }
    uint32_t inv_det2 = mm_inv_f65537(det2);
    plan->small_inv[0] = (uint32_t)(((uint64_t)m11 * inv_det2) % (uint64_t)MM_PORT_PRIME);
    plan->small_inv[1] = (uint32_t)(((uint64_t)(MM_PORT_PRIME - m01) * inv_det2) % (uint64_t)MM_PORT_PRIME);
    plan->small_inv[2] = (uint32_t)(((uint64_t)(MM_PORT_PRIME - m10) * inv_det2) % (uint64_t)MM_PORT_PRIME);
    plan->small_inv[3] = (uint32_t)(((uint64_t)m00 * inv_det2) % (uint64_t)MM_PORT_PRIME);
    pmuls += 6ULL;
    padds += 3ULL;

    if (prep_counters) {
        prep_counters->multiplications = pmuls;
        prep_counters->additions = padds;
        prep_counters->divisions = 0ULL;
        prep_counters->total_scalar_ops = pmuls + padds;
    }
    *out_plan = plan;
    return MM_OK;
}

MM_API int port_solve_c11(
    const PortSolvePlan *plan,
    const int64_t *external_rhs,
    int64_t *out_external_x,
    mm_int_counters *counters
) {
    if (!plan || !external_rhs || !out_external_x) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t N = plan->order_N;
    uint32_t *rhs_int = plan->scratch_rhs;
    uint32_t *z_vec   = plan->scratch_z;

    for (uint32_t i = 0u; i < N; i++) {
        rhs_int[i] = mm_mod_f65537(external_rhs[plan->row_perm[i]]);
    }

    uint64_t muls = 0ULL, adds = 0ULL;
    mm_port_solve_sparse_internal(plan, rhs_int, z_vec, &muls, &adds);

    uint64_t vz0_acc = 0ULL;
    uint64_t vz1_acc = 0ULL;
    const uint32_t * __restrict v_int = plan->v_int;
    for (uint32_t idx = 0u; idx < N; idx++) {
        uint64_t zi = z_vec[idx];
        vz0_acc += zi;
        vz1_acc += (uint64_t)v_int[idx] * zi;
    }
    uint64_t vz0 = vz0_acc % (uint64_t)MM_PORT_PRIME;
    uint64_t vz1 = vz1_acc % (uint64_t)MM_PORT_PRIME;

    uint64_t w0 = ((uint64_t)plan->small_inv[0] * vz0 + (uint64_t)plan->small_inv[1] * vz1) % (uint64_t)MM_PORT_PRIME;
    uint64_t w1 = ((uint64_t)plan->small_inv[2] * vz0 + (uint64_t)plan->small_inv[3] * vz1) % (uint64_t)MM_PORT_PRIME;

    const uint32_t * __restrict r0 = plan->resp0;
    const uint32_t * __restrict r1 = plan->resp1;
    const uint32_t * __restrict cp = plan->col_perm;
    for (uint32_t idx = 0u; idx < N; idx++) {
        uint32_t sub0 = (uint32_t)(((uint64_t)r0[idx] * w0) % (uint64_t)MM_PORT_PRIME);
        uint32_t sub1 = (uint32_t)(((uint64_t)r1[idx] * w1) % (uint64_t)MM_PORT_PRIME);
        uint32_t xi = (z_vec[idx] + 2u * MM_PORT_PRIME - sub0 - sub1) % MM_PORT_PRIME;
        out_external_x[cp[idx]] = (int64_t)xi;
    }

    if (counters) {
        muls += 3ULL * (uint64_t)N + 4ULL;
        adds += 4ULL * (uint64_t)N;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0ULL;
        counters->total_scalar_ops = muls + adds;
    }
    return MM_OK;
}

MM_API int port_solve_apply_mod_c11(
    const PortSolvePlan *plan,
    const int64_t *external_x,
    int64_t *out_external_y,
    mm_int_counters *counters
) {
    if (!plan || !external_x || !out_external_y) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t n = plan->n;
    uint32_t N = plan->order_N;
    uint32_t nm1 = (n > 1u) ? (n - 1u) : 0u;
    uint32_t *x_int = plan->scratch_rhs;
    uint32_t *y_int = plan->scratch_z;

    uint64_t sum_x = 0ULL;
    uint64_t dot_vx = 0ULL;
    for (uint32_t j = 0u; j < N; j++) {
        uint32_t xj = mm_mod_f65537(external_x[plan->col_perm[j]]);
        x_int[j] = xj;
        sum_x  += (uint64_t)xj;
        dot_vx += (uint64_t)plan->v_int[j] * (uint64_t)xj;
    }
    sum_x  %= (uint64_t)MM_PORT_PRIME;
    dot_vx %= (uint64_t)MM_PORT_PRIME;

    const uint32_t *z_ports = x_int;
    const uint32_t *b_conns = x_int + (size_t)n * (size_t)n;

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t *row_out = y_int + (size_t)i * n;
        const uint32_t *wi = plan->w + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            row_out[j] = (uint32_t)(((uint64_t)wi[j] * (uint64_t)z_ports[(size_t)j * n + i]) % (uint64_t)MM_PORT_PRIME);
        }
        const uint32_t *rli = plan->r_left + (size_t)i * nm1;
        const uint32_t *rri = plan->r_right + (size_t)i * nm1;
        const uint32_t *bi  = b_conns + (size_t)i * nm1;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            row_out[k]      = (uint32_t)(((uint64_t)row_out[k]      + (uint64_t)rli[k] * (uint64_t)bi[k]) % (uint64_t)MM_PORT_PRIME);
            row_out[k + 1u] = (uint32_t)(((uint64_t)row_out[k + 1u] + (uint64_t)rri[k] * (uint64_t)bi[k]) % (uint64_t)MM_PORT_PRIME);
        }
    }

    uint32_t *aux_out = y_int + (size_t)n * (size_t)n;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t *zi  = z_ports + (size_t)i * n;
        const uint32_t *cli = plan->c_left + (size_t)i * nm1;
        const uint32_t *cri = plan->c_right + (size_t)i * nm1;
        uint32_t *ai = aux_out + (size_t)i * nm1;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            ai[k] = (uint32_t)(((uint64_t)cli[k] * (uint64_t)zi[k] + (uint64_t)cri[k] * (uint64_t)zi[k + 1u]) % (uint64_t)MM_PORT_PRIME);
        }
    }

    for (uint32_t i = 0u; i < N; i++) {
        uint64_t bg = ((uint64_t)plan->u_int[i] * sum_x + dot_vx) % (uint64_t)MM_PORT_PRIME;
        out_external_y[plan->row_perm[i]] = (int64_t)(((uint64_t)y_int[i] + bg) % (uint64_t)MM_PORT_PRIME);
    }

    if (counters) {
        uint64_t nn = (uint64_t)n * (uint64_t)n;
        uint64_t nc = (uint64_t)n * (uint64_t)nm1;
        uint64_t muls = nn + 4ULL * nc + 2ULL * (uint64_t)N;
        uint64_t adds = 3ULL * nc + 4ULL * (uint64_t)N;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0ULL;
        counters->total_scalar_ops = muls + adds;
    }
    return MM_OK;
}

MM_API int csr_plus_rank2_apply_c11(
    uint32_t matrix_order,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const void *values,
    const void *row_u,
    const void *col_v,
    int use_double,
    uint32_t rhs_cols,
    const void *x_in,
    void *y_out,
    mm_int_counters *counters
) {
    if (matrix_order == 0u || !row_ptr || !row_u || !col_v || rhs_cols == 0u || !x_in || !y_out) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t nnz = row_ptr[matrix_order];
    if (nnz > 0u && (!col_idx || !values)) {
        return MM_BAD_ARGUMENT;
    }

    if (counters) {
        uint64_t N = matrix_order;
        uint64_t D = rhs_cols;
        uint64_t muls = (2ULL * N + (uint64_t)nnz) * D;
        uint64_t adds = ((N > 1ULL ? (N - 1ULL) : 0ULL) * 2ULL + N + (uint64_t)nnz) * D;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0ULL;
        counters->total_scalar_ops = muls + adds;
    }

    if (use_double != 0) {
        const double * __restrict vals = (const double *)values;
        const double * __restrict up   = (const double *)row_u;
        const double * __restrict vp   = (const double *)col_v;
        const double * __restrict x    = (const double *)x_in;
        double * __restrict y          = (double *)y_out;

        if (rhs_cols == 1u) {
            double sum_x = 0.0;
            double dot_vx = 0.0;
            for (uint32_t j = 0u; j < matrix_order; j++) {
                double xj = x[j];
                sum_x  += xj;
                dot_vx += vp[j] * xj;
            }
            for (uint32_t i = 0u; i < matrix_order; i++) {
                double acc = up[i] * sum_x + dot_vx;
                uint32_t beg = row_ptr[i];
                uint32_t end = row_ptr[i + 1u];
                for (uint32_t p = beg; p < end; p++) {
                    acc += vals[p] * x[col_idx[p]];
                }
                y[i] = acc;
            }
            return MM_OK;
        }

        double sum_stack[16];
        double dot_stack[16];
        double *sum_x  = (rhs_cols <= 16u) ? sum_stack : (double *)calloc(rhs_cols, sizeof(double));
        double *dot_vx = (rhs_cols <= 16u) ? dot_stack : (double *)calloc(rhs_cols, sizeof(double));
        if (!sum_x || !dot_vx) {
            if (rhs_cols > 16u) { free(sum_x); free(dot_vx); }
            return MM_ALLOCATION_FAILED;
        }
        if (rhs_cols <= 16u) {
            memset(sum_x, 0, (size_t)rhs_cols * sizeof(double));
            memset(dot_vx, 0, (size_t)rhs_cols * sizeof(double));
        }
        for (uint32_t j = 0u; j < matrix_order; j++) {
            const double * __restrict xj = x + (size_t)j * rhs_cols;
            double vj = vp[j];
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                double v = xj[c];
                sum_x[c]  += v;
                dot_vx[c] += vj * v;
            }
        }
        for (uint32_t i = 0u; i < matrix_order; i++) {
            double * __restrict yi = y + (size_t)i * rhs_cols;
            double ui = up[i];
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                yi[c] = ui * sum_x[c] + dot_vx[c];
            }
            uint32_t beg = row_ptr[i];
            uint32_t end = row_ptr[i + 1u];
            for (uint32_t p = beg; p < end; p++) {
                double g = vals[p];
                const double * __restrict xp = x + (size_t)col_idx[p] * rhs_cols;
                for (uint32_t c = 0u; c < rhs_cols; c++) {
                    yi[c] += g * xp[c];
                }
            }
        }
        if (rhs_cols > 16u) {
            free(sum_x);
            free(dot_vx);
        }
        return MM_OK;
    }

    {
        const int64_t * __restrict vals = (const int64_t *)values;
        const int64_t * __restrict up   = (const int64_t *)row_u;
        const int64_t * __restrict vp   = (const int64_t *)col_v;
        const int64_t * __restrict x    = (const int64_t *)x_in;
        int64_t * __restrict y          = (int64_t *)y_out;

        mm_i128 *sum_x128  = (mm_i128 *)calloc(rhs_cols, sizeof(mm_i128));
        mm_i256 *dot_vx256 = (mm_i256 *)calloc(rhs_cols, sizeof(mm_i256));
        if (!sum_x128 || !dot_vx256) {
            free(sum_x128);
            free(dot_vx256);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t j = 0u; j < matrix_order; j++) {
            const int64_t *xj = x + (size_t)j * rhs_cols;
            mm_i128 vj128 = mm_i128_from_i64(vp[j]);
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                mm_i128 xc128 = mm_i128_from_i64(xj[c]);
                sum_x128[c]  = mm_i128_add(sum_x128[c], xc128);
                dot_vx256[c] = mm_i256_add(dot_vx256[c], mm_i256_mul_i128(vj128, xc128));
            }
        }
        int st_out = MM_OK;
        for (uint32_t i = 0u; i < matrix_order && st_out == MM_OK; i++) {
            int64_t *yi = y + (size_t)i * rhs_cols;
            mm_i128 ui128 = mm_i128_from_i64(up[i]);
            uint32_t beg = row_ptr[i];
            uint32_t end = row_ptr[i + 1u];
            for (uint32_t c = 0u; c < rhs_cols; c++) {
                mm_i256 acc = mm_i256_add(mm_i256_mul_i128(ui128, sum_x128[c]), dot_vx256[c]);
                for (uint32_t p = beg; p < end; p++) {
                    mm_i128 gp128 = mm_i128_from_i64(vals[p]);
                    mm_i128 xp128 = mm_i128_from_i64(x[(size_t)col_idx[p] * rhs_cols + c]);
                    acc = mm_i256_add(acc, mm_i256_mul_i128(gp128, xp128));
                }
                if (mm_i256_to_i64_checked(acc, &yi[c]) != MM_OK) {
                    st_out = MM_ERR_OVERFLOW;
                    break;
                }
            }
        }
        free(sum_x128);
        free(dot_vx256);
        return st_out;
    }
}

MM_API int dense_solve_f65537_c11(
    uint32_t matrix_order,
    const int64_t *a_dense,
    const int64_t *rhs,
    int64_t *out_x,
    mm_int_counters *counters
) {
    if (matrix_order == 0u || !a_dense || !rhs || !out_x) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t n = matrix_order;
    uint32_t w = n + 1u;
    uint64_t *aug = (uint64_t *)malloc((size_t)n * (size_t)w * sizeof(uint64_t));
    uint32_t *x_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!aug || !x_u32) {
        free(aug);
        free(x_u32);
        return MM_ALLOCATION_FAILED;
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint64_t *ar = aug + (size_t)i * w;
        const int64_t *sr = a_dense + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            ar[j] = (uint64_t)mm_mod_f65537(sr[j]);
        }
        ar[n] = (uint64_t)mm_mod_f65537(rhs[i]);
    }

    uint64_t muls = 0ULL;
    uint64_t adds = 0ULL;
    uint64_t divs = 0ULL;

    /* Deferred-reduction Gaussian elimination over F_65537 (zero inner-loop % divisions) */
    for (uint32_t col = 0u; col < n; col++) {
        uint32_t piv = n;
        for (uint32_t r = col; r < n; r++) {
            uint64_t v = aug[(size_t)r * w + col] % (uint64_t)MM_PORT_PRIME;
            aug[(size_t)r * w + col] = v;
            if (piv == n && v != 0ULL) {
                piv = r;
            }
        }
        if (piv == n) {
            free(aug);
            free(x_u32);
            return MM_BAD_ARGUMENT;
        }
        if (piv != col) {
            uint64_t *r_col = aug + (size_t)col * w;
            uint64_t *r_piv = aug + (size_t)piv * w;
            for (uint32_t j = col; j < w; j++) {
                uint64_t tmp = r_col[j];
                r_col[j] = r_piv[j];
                r_piv[j] = tmp;
            }
        }

        uint64_t *cr = aug + (size_t)col * w;
        uint64_t inv_p = (uint64_t)mm_inv_f65537((uint32_t)cr[col]);
        divs += 1ULL;
        cr[col] = 1ULL;
        for (uint32_t j = col + 1u; j < w; j++) {
            cr[j] = ((cr[j] % (uint64_t)MM_PORT_PRIME) * inv_p) % (uint64_t)MM_PORT_PRIME;
        }
        muls += (uint64_t)(w - col - 1u);

        for (uint32_t r = col + 1u; r < n; r++) {
            uint64_t * __restrict rr = aug + (size_t)r * w;
            uint64_t fac = rr[col];
            if (fac == 0ULL) continue;
            uint64_t neg_fac = (uint64_t)MM_PORT_PRIME - fac;
            for (uint32_t j = col + 1u; j < w; j++) {
                rr[j] += neg_fac * cr[j];
            }
            uint64_t span = (uint64_t)(w - col - 1u);
            muls += span;
            adds += span;
        }
    }

    for (uint32_t step = 0u; step < n; step++) {
        uint32_t col = n - 1u - step;
        const uint64_t * __restrict cr = aug + (size_t)col * w;
        uint64_t acc = cr[n];
        for (uint32_t j = col + 1u; j < n; j++) {
            uint64_t xj = (uint64_t)x_u32[j];
            if (xj != 0ULL) {
                acc += ((uint64_t)MM_PORT_PRIME - xj) * cr[j];
            }
        }
        muls += (uint64_t)(n - 1u - col);
        adds += (uint64_t)(n - 1u - col);
        uint32_t xv = (uint32_t)(acc % (uint64_t)MM_PORT_PRIME);
        x_u32[col] = xv;
        out_x[col] = (int64_t)xv;
    }

    if (counters) {
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

    free(aug);
    free(x_u32);
    return MM_OK;
}

/* =========================================================================
 * Track 1.10: Hidden-Shuffled F_5^d Blind 2-Adic/GCD Chart Discovery &
 *             O(N) Exact Arbitrary-Precision Multi-Limb Determinant
 * ========================================================================= */

static uint64_t mm_gcd_u64(uint64_t ua, uint64_t ub) {
    while (ub != 0ULL) {
        uint64_t r = ua % ub;
        ua = ub;
        ub = r;
    }
    return ua;
}

MM_API int shuffled_f5_discover_chart_c11(
    uint32_t n_order,
    const int64_t *a_mat,
    uint32_t *out_dimension,
    uint32_t *out_row_labels,
    uint32_t *out_col_labels,
    int64_t *out_col_gains,
    int64_t *out_row_taps,
    mm_int_counters *counters
) {
    if (!a_mat || !out_dimension || !out_row_labels || !out_col_labels ||
        !out_col_gains || !out_row_taps || n_order < 5u) {
        return MM_BAD_ARGUMENT;
    }

    uint32_t dim = 0u;
    uint32_t p5 = 1u;
    while (p5 < n_order && dim < 8u) {
        p5 *= 5u;
        dim++;
    }
    if (dim == 0u || dim > 7u || p5 != n_order) {
        return MM_BAD_ARGUMENT;
    }

    size_t nn = (size_t)n_order * (size_t)n_order;
    uint8_t  *tags      = (uint8_t *)malloc(nn * sizeof(uint8_t));
    uint8_t  *echelon   = (uint8_t *)malloc((size_t)dim * (size_t)n_order * sizeof(uint8_t));
    uint8_t  *work_row  = (uint8_t *)malloc((size_t)n_order * sizeof(uint8_t));
    uint32_t *place     = (uint32_t *)malloc((size_t)n_order * sizeof(uint32_t));
    uint8_t  *seen_row  = (uint8_t *)calloc(n_order, sizeof(uint8_t));
    uint8_t  *row_digs  = (uint8_t *)malloc((size_t)n_order * (size_t)dim * sizeof(uint8_t));
    uint8_t  *col_digs  = (uint8_t *)malloc((size_t)n_order * (size_t)dim * sizeof(uint8_t));

    if (!tags || !echelon || !work_row || !place || !seen_row || !row_digs || !col_digs) {
        free(tags); free(echelon); free(work_row); free(place);
        free(seen_row); free(row_digs); free(col_digs);
        return MM_ALLOCATION_FAILED;
    }

    int st = MM_OK;
    uint64_t muls = 0ULL, adds = 0ULL, divs = 0ULL;

    /* 1. Extract 2-adic trailing-zero phase tags in {0, 1, 2, 3, 4} */
    for (size_t idx = 0u; idx < nn; idx++) {
        int64_t x = a_mat[idx];
        if (x == 0) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_discover;
        }
        uint64_t ux = mm_abs_i64(x);
        uint32_t low5 = (uint32_t)(ux & 31ULL);
        if (low5 == 0u) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_discover;
        }
        tags[idx] = (uint8_t)mm_ctz32_nonzero(low5);
    }

    /* 2. Select d linearly independent rows over F_5 via normalized echelon elimination */
    {
        uint32_t pivots[8];
        uint32_t echelon_slot[8];
        uint32_t chosen[8];
        uint32_t num_chosen = 0u;

        for (uint32_t r = 0u; r < n_order && num_chosen < dim; r++) {
            memcpy(work_row, tags + (size_t)r * n_order, (size_t)n_order * sizeof(uint8_t));
            for (uint32_t p_idx = 0u; p_idx < num_chosen; p_idx++) {
                uint32_t p_col = pivots[p_idx];
                uint32_t fac = work_row[p_col];
                if (fac != 0u) {
                    const uint8_t *erow = echelon + (size_t)echelon_slot[p_idx] * n_order;
                    for (uint32_t j = 0u; j < n_order; j++) {
                        uint32_t sub = (fac * (uint32_t)erow[j]) % 5u;
                        work_row[j] = (uint8_t)((work_row[j] + 5u - sub) % 5u);
                    }
                    muls += n_order;
                    adds += n_order;
                }
            }
            uint32_t found_piv = n_order;
            for (uint32_t j = 0u; j < n_order; j++) {
                if (work_row[j] != 0u) {
                    found_piv = j;
                    break;
                }
            }
            if (found_piv < n_order) {
                static const uint32_t inv5_tbl[5] = {0u, 1u, 3u, 2u, 4u};
                uint32_t inv_v = inv5_tbl[work_row[found_piv]];
                uint8_t *dst_e = echelon + (size_t)num_chosen * n_order;
                for (uint32_t j = 0u; j < n_order; j++) {
                    dst_e[j] = (uint8_t)(((uint32_t)work_row[j] * inv_v) % 5u);
                }
                muls += n_order;

                uint32_t ins = num_chosen;
                while (ins > 0u && pivots[ins - 1u] > found_piv) {
                    pivots[ins] = pivots[ins - 1u];
                    echelon_slot[ins] = echelon_slot[ins - 1u];
                    ins--;
                }
                pivots[ins] = found_piv;
                echelon_slot[ins] = num_chosen;
                chosen[num_chosen] = r;
                num_chosen++;
            }
        }
        if (num_chosen < dim) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_discover;
        }

        /* 3. Recover column coordinates in F_5^d and locate standard unit-basis columns */
        for (uint32_t j = 0u; j < n_order; j++) {
            place[j] = UINT32_MAX;
        }
        for (uint32_t j = 0u; j < n_order; j++) {
            uint8_t *cd = col_digs + (size_t)j * dim;
            for (uint32_t axis = 0u; axis < dim; axis++) {
                cd[axis] = tags[(size_t)chosen[axis] * n_order + j];
            }
            uint32_t q_code = encode_base5_u32(cd, dim);
            if (q_code >= n_order || place[q_code] != UINT32_MAX) {
                st = MM_BAD_ARGUMENT;
                goto cleanup_discover;
            }
            place[q_code] = j;
            out_col_labels[j] = q_code;
        }

        uint32_t unit_cols[8];
        uint32_t pow5_axis = 1u;
        for (uint32_t axis = 0u; axis < dim; axis++) {
            unit_cols[axis] = place[pow5_axis];
            pow5_axis *= 5u;
        }

        /* 4. Recover row coordinates in F_5^d by pairing against unit-basis columns */
        uint32_t origin_row = UINT32_MAX;
        for (uint32_t i = 0u; i < n_order; i++) {
            uint8_t *rd = row_digs + (size_t)i * dim;
            for (uint32_t axis = 0u; axis < dim; axis++) {
                rd[axis] = tags[(size_t)i * n_order + unit_cols[axis]];
            }
            uint32_t p_code = encode_base5_u32(rd, dim);
            if (p_code >= n_order || seen_row[p_code] != 0u) {
                st = MM_BAD_ARGUMENT;
                goto cleanup_discover;
            }
            seen_row[p_code] = 1u;
            out_row_labels[i] = p_code;
            if (p_code == 0u) origin_row = i;
        }
        if (origin_row == UINT32_MAX) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_discover;
        }

        /* 5. Extract odd column gains via GCD across the origin row (p = 0) */
        const int64_t *orig_ptr = a_mat + (size_t)origin_row * n_order;
        uint64_t g_orig = 0ULL;
        for (uint32_t j = 0u; j < n_order; j++) {
            g_orig = mm_gcd_u64(g_orig, mm_abs_i64(orig_ptr[j]));
        }
        if (g_orig == 0ULL || g_orig > (uint64_t)INT64_MAX) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_discover;
        }
        int64_t div_orig = (int64_t)g_orig;
        for (uint32_t j = 0u; j < n_order; j++) {
            int64_t gj = orig_ptr[j] / div_orig;
            if (gj == 0 || (gj & 1) == 0) {
                st = MM_BAD_ARGUMENT;
                goto cleanup_discover;
            }
            out_col_gains[j] = gj;
        }
        divs += n_order;

        /* 6. Recover and certify all per-row 5-tap profiles across all N^2 entries */
        for (uint32_t i = 0u; i < n_order; i++) {
            uint8_t has_tap[5] = {0u, 0u, 0u, 0u, 0u};
            int64_t tap_val[5] = {0, 0, 0, 0, 0};
            const uint8_t *rd = row_digs + (size_t)i * dim;
            const int64_t *ar = a_mat + (size_t)i * n_order;
            const uint8_t *tr = tags + (size_t)i * n_order;

            for (uint32_t j = 0u; j < n_order; j++) {
                const uint8_t *cd = col_digs + (size_t)j * dim;
                uint32_t dot_acc = 0u;
                for (uint32_t axis = 0u; axis < dim; axis++) {
                    dot_acc += (uint32_t)rd[axis] * (uint32_t)cd[axis];
                }
                uint32_t t = dot_acc % 5u;
                if (t != (uint32_t)tr[j]) {
                    st = MM_BAD_ARGUMENT;
                    goto cleanup_discover;
                }
                int64_t a_ij = ar[j];
                int64_t g_j  = out_col_gains[j];
                if (g_j == -1 && a_ij == INT64_MIN) {
                    st = MM_ERR_OVERFLOW;
                    goto cleanup_discover;
                }
                if ((a_ij % g_j) != 0) {
                    st = MM_BAD_ARGUMENT;
                    goto cleanup_discover;
                }
                int64_t val = a_ij / g_j;
                if (has_tap[t] != 0u && tap_val[t] != val) {
                    st = MM_BAD_ARGUMENT;
                    goto cleanup_discover;
                }
                has_tap[t] = 1u;
                tap_val[t] = val;
            }
            for (uint32_t t = 0u; t < 5u; t++) {
                out_row_taps[(size_t)i * 5u + t] = (has_tap[t] != 0u) ? tap_val[t] : 0;
            }
        }
        divs += (uint64_t)nn;
        muls += (uint64_t)nn * (uint64_t)dim;
        if (dim > 1u) adds += (uint64_t)nn * (uint64_t)(dim - 1u);
    }

    *out_dimension = dim;
    if (counters) {
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

cleanup_discover:
    free(tags);
    free(echelon);
    free(work_row);
    free(place);
    free(seen_row);
    free(row_digs);
    free(col_digs);
    return st;
}

/* ---------- Exact 320-Bit Signed 4x4 Minor Arithmetic & Multi-Limb BigInt ---------- */

typedef struct mm_s320 {
    uint64_t w[5];
} mm_s320;

static mm_s320 mm_s320_from_i128(mm_i128 a) {
    uint64_t lo = 0ULL, hi = 0ULL;
    mm_i128_tc_limbs(a, &lo, &hi);
    uint64_t ext = mm_i128_is_neg(a) ? ~0ULL : 0ULL;
    mm_s320 r;
    r.w[0] = lo;
    r.w[1] = hi;
    r.w[2] = ext;
    r.w[3] = ext;
    r.w[4] = ext;
    return r;
}

static mm_s320 mm_s320_add(mm_s320 a, mm_s320 b) {
    mm_s320 r;
    uint64_t c = 0ULL;
    for (int i = 0; i < 5; i++) {
        uint64_t s1 = a.w[i] + b.w[i];
        uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        r.w[i] = s2;
        c = c1 + c2;
    }
    return r;
}

static mm_s320 mm_s320_sub(mm_s320 a, mm_s320 b) {
    mm_s320 r;
    uint64_t brw = 0ULL;
    for (int i = 0; i < 5; i++) {
        uint64_t bi = b.w[i] + brw;
        uint64_t b1 = (bi < b.w[i]) ? 1ULL : 0ULL;
        uint64_t b2 = (a.w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = a.w[i] - bi;
        brw = b1 | b2;
    }
    return r;
}

static mm_s320 mm_s320_mul_low(mm_s320 a, mm_s320 b) {
    mm_s320 r = {{0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};
    for (int i = 0; i < 5; i++) {
        uint64_t carry = 0ULL;
        uint64_t ai = a.w[i];
        for (int j = 0; i + j < 5; j++) {
            uint64_t hi = 0ULL;
            uint64_t lo = mm_u128_mul_u64(ai, b.w[j], &hi);
            uint64_t s1 = r.w[i + j] + lo;
            uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            r.w[i + j] = s2;
            carry = hi + c1 + c2;
        }
    }
    return r;
}

static void mm_det4x4_i128_abs(mm_i128 m[4][4], int32_t *out_sign, uint64_t out_mag[5], uint32_t *out_mag_len) {
    mm_s320 a[4][4];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            a[r][c] = mm_s320_from_i128(m[r][c]);
        }
    }
    mm_s320 u01 = mm_s320_sub(mm_s320_mul_low(a[0][0], a[1][1]), mm_s320_mul_low(a[0][1], a[1][0]));
    mm_s320 u02 = mm_s320_sub(mm_s320_mul_low(a[0][0], a[1][2]), mm_s320_mul_low(a[0][2], a[1][0]));
    mm_s320 u03 = mm_s320_sub(mm_s320_mul_low(a[0][0], a[1][3]), mm_s320_mul_low(a[0][3], a[1][0]));
    mm_s320 u12 = mm_s320_sub(mm_s320_mul_low(a[0][1], a[1][2]), mm_s320_mul_low(a[0][2], a[1][1]));
    mm_s320 u13 = mm_s320_sub(mm_s320_mul_low(a[0][1], a[1][3]), mm_s320_mul_low(a[0][3], a[1][1]));
    mm_s320 u23 = mm_s320_sub(mm_s320_mul_low(a[0][2], a[1][3]), mm_s320_mul_low(a[0][3], a[1][2]));

    mm_s320 l01 = mm_s320_sub(mm_s320_mul_low(a[2][0], a[3][1]), mm_s320_mul_low(a[2][1], a[3][0]));
    mm_s320 l02 = mm_s320_sub(mm_s320_mul_low(a[2][0], a[3][2]), mm_s320_mul_low(a[2][2], a[3][0]));
    mm_s320 l03 = mm_s320_sub(mm_s320_mul_low(a[2][0], a[3][3]), mm_s320_mul_low(a[2][3], a[3][0]));
    mm_s320 l12 = mm_s320_sub(mm_s320_mul_low(a[2][1], a[3][2]), mm_s320_mul_low(a[2][2], a[3][1]));
    mm_s320 l13 = mm_s320_sub(mm_s320_mul_low(a[2][1], a[3][3]), mm_s320_mul_low(a[2][3], a[3][1]));
    mm_s320 l23 = mm_s320_sub(mm_s320_mul_low(a[2][2], a[3][3]), mm_s320_mul_low(a[2][3], a[3][2]));

    mm_s320 acc = mm_s320_mul_low(u01, l23);
    acc = mm_s320_sub(acc, mm_s320_mul_low(u02, l13));
    acc = mm_s320_add(acc, mm_s320_mul_low(u03, l12));
    acc = mm_s320_add(acc, mm_s320_mul_low(u12, l03));
    acc = mm_s320_sub(acc, mm_s320_mul_low(u13, l02));
    acc = mm_s320_add(acc, mm_s320_mul_low(u23, l01));

    if ((acc.w[0] | acc.w[1] | acc.w[2] | acc.w[3] | acc.w[4]) == 0ULL) {
        *out_sign = 0;
        *out_mag_len = 0u;
        return;
    }
    int neg = ((acc.w[4] >> 63) & 1ULL) != 0ULL;
    if (neg) {
        mm_s320 zero = {{0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};
        acc = mm_s320_sub(zero, acc);
    }
    *out_sign = neg ? -1 : 1;
    uint32_t len = 5u;
    for (uint32_t i = 0u; i < 5u; i++) out_mag[i] = acc.w[i];
    while (len > 0u && out_mag[len - 1u] == 0ULL) len--;
    *out_mag_len = len;
}

static uint32_t mm_bigint_mul_u64(uint64_t *limbs, uint32_t len, uint64_t factor) {
    if (len == 0u || factor == 0ULL) return 0u;
    if (factor == 1ULL) return len;
    uint64_t carry = 0ULL;
    for (uint32_t i = 0u; i < len; i++) {
        uint64_t hi = 0ULL;
        uint64_t lo = mm_u128_mul_u64(limbs[i], factor, &hi);
        uint64_t s = lo + carry;
        uint64_t c1 = (s < lo) ? 1ULL : 0ULL;
        limbs[i] = s;
        carry = hi + c1;
    }
    if (carry != 0ULL) {
        limbs[len++] = carry;
    }
    return len;
}

static uint32_t mm_bigint_mul_limbs(
    uint64_t *limbs,
    uint32_t len,
    const uint64_t *f_limbs,
    uint32_t f_len,
    uint64_t *scratch
) {
    while (f_len > 0u && f_limbs[f_len - 1u] == 0ULL) f_len--;
    if (len == 0u || f_len == 0u) return 0u;
    if (f_len == 1u) return mm_bigint_mul_u64(limbs, len, f_limbs[0]);

    uint32_t out_len = len + f_len;
    memset(scratch, 0, (size_t)out_len * sizeof(uint64_t));
    for (uint32_t j = 0u; j < f_len; j++) {
        uint64_t fj = f_limbs[j];
        if (fj == 0ULL) continue;
        uint64_t carry = 0ULL;
        for (uint32_t i = 0u; i < len; i++) {
            uint64_t hi = 0ULL;
            uint64_t lo = mm_u128_mul_u64(limbs[i], fj, &hi);
            uint64_t s1 = scratch[i + j] + lo;
            uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            scratch[i + j] = s2;
            carry = hi + c1 + c2;
        }
        scratch[len + j] = carry;
    }
    while (out_len > 0u && scratch[out_len - 1u] == 0ULL) out_len--;
    memcpy(limbs, scratch, (size_t)out_len * sizeof(uint64_t));
    return out_len;
}

static int32_t mm_perm_sign_u32(const uint32_t *perm, uint32_t n, uint8_t *seen_buf) {
    memset(seen_buf, 0, (size_t)n * sizeof(uint8_t));
    uint32_t cycles = 0u;
    for (uint32_t start = 0u; start < n; start++) {
        if (seen_buf[start] != 0u) continue;
        cycles++;
        uint32_t cur = start;
        while (seen_buf[cur] == 0u) {
            seen_buf[cur] = 1u;
            cur = perm[cur];
        }
    }
    return (((n - cycles) & 1u) == 0u) ? 1 : -1;
}

static uint32_t mm_pow_mod_u32(uint32_t base, uint64_t exp, uint32_t mod_p) {
    uint64_t b = (uint64_t)(base % mod_p);
    uint64_t r = 1ULL;
    while (exp != 0ULL) {
        if ((exp & 1ULL) != 0ULL) r = (r * b) % (uint64_t)mod_p;
        b = (b * b) % (uint64_t)mod_p;
        exp >>= 1;
    }
    return (uint32_t)r;
}

MM_API int shuffled_f5_exact_determinant_c11(
    uint32_t dimension,
    const uint32_t *row_labels,
    const uint32_t *col_labels,
    const int64_t *col_gains,
    const int64_t *row_taps,
    int32_t *out_sign,
    uint32_t *out_bit_length,
    uint64_t *out_limbs_le,
    uint32_t max_limbs,
    uint32_t *out_num_limbs,
    mm_int_counters *counters
) {
    if (dimension < 1u || dimension > 7u || !row_taps || !out_sign ||
        !out_bit_length || !out_num_limbs || (max_limbs > 0u && !out_limbs_le)) {
        return MM_BAD_ARGUMENT;
    }

    uint32_t n = 1u;
    for (uint32_t s = 0u; s < dimension; s++) n *= 5u;
    uint32_t count_lines = (n - 1u) / 4u;
    int64_t num_exp5 = (int64_t)dimension + (4 * (int64_t)dimension - 5) * (int64_t)count_lines;
    uint64_t exponent5 = (num_exp5 > 0) ? ((uint64_t)num_exp5 / 2ULL) : 0ULL;
    uint32_t cap = n + 5u * count_lines + (uint32_t)(exponent5 / 16ULL) + 16u;

    uint32_t *r_perm       = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *c_perm       = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *label_to_row = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint8_t  *seen_a       = (uint8_t *)calloc(n, sizeof(uint8_t));
    uint8_t  *seen_b       = (uint8_t *)calloc(n, sizeof(uint8_t));
    uint64_t *limbs        = (uint64_t *)calloc(cap, sizeof(uint64_t));
    uint64_t *scratch      = (uint64_t *)calloc(cap, sizeof(uint64_t));

    if (!r_perm || !c_perm || !label_to_row || !seen_a || !seen_b || !limbs || !scratch) {
        free(r_perm); free(c_perm); free(label_to_row);
        free(seen_a); free(seen_b); free(limbs); free(scratch);
        return MM_ALLOCATION_FAILED;
    }

    int st = MM_OK;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t rl = row_labels ? row_labels[i] : i;
        uint32_t cl = col_labels ? col_labels[i] : i;
        if (rl >= n || cl >= n || seen_a[rl] || seen_b[cl]) {
            st = MM_BAD_ARGUMENT;
            goto cleanup_det;
        }
        seen_a[rl] = 1u;
        seen_b[cl] = 1u;
        r_perm[i] = rl;
        c_perm[i] = cl;
        label_to_row[rl] = i;
    }

    int32_t total_sign = mm_perm_sign_u32(r_perm, n, seen_a) * mm_perm_sign_u32(c_perm, n, seen_b);

    /* Constructive mod-31 Kronecker reference orientation check (h_t = 2^t, local 4x4 minor = -33072 == 5 mod 31) */
    {
        uint32_t gram_mod31 = mm_pow_mod_u32(5u, exponent5, 31u);
        uint32_t ref_mod31  = (gram_mod31 * mm_pow_mod_u32(5u, count_lines, 31u)) % 31u;
        uint32_t kron_mod31 = mm_pow_mod_u32(5u, (uint64_t)dimension * (uint64_t)(n / 5u), 31u);
        int32_t orient = 1;
        if (ref_mod31 == kron_mod31) {
            orient = 1;
        } else if (((31u - ref_mod31) % 31u) == kron_mod31) {
            orient = -1;
        } else {
            st = MM_BAD_ARGUMENT;
            goto cleanup_det;
        }
        total_sign *= orient;
    }

    /* Origin tap factor h_{origin, 0} */
    int64_t h00 = row_taps[(size_t)label_to_row[0] * 5u + 0u];
    if (h00 == 0) {
        *out_sign = 0;
        *out_bit_length = 0u;
        *out_num_limbs = 0u;
        goto cleanup_det;
    }
    if (h00 < 0) total_sign = -total_sign;
    limbs[0] = mm_abs_i64(h00);
    uint32_t len = 1u;

    /* Column gain factors prod_j v_j */
    if (col_gains != NULL) {
        for (uint32_t j = 0u; j < n; j++) {
            int64_t gj = col_gains[j];
            if (gj == 0) {
                *out_sign = 0;
                *out_bit_length = 0u;
                *out_num_limbs = 0u;
                goto cleanup_det;
            }
            if (gj < 0) total_sign = -total_sign;
            len = mm_bigint_mul_u64(limbs, len, mm_abs_i64(gj));
        }
    }

    /* Projective-line 4x4 minor factors */
    memset(seen_a, 0, (size_t)n * sizeof(uint8_t));
    for (uint32_t p = 1u; p < n; p++) {
        if (seen_a[p] != 0u) continue;
        uint8_t coords[8];
        uint8_t scaled[8];
        uint32_t line[4];
        decode_base5_u32(p, dimension, coords);
        for (uint32_t k = 1u; k <= 4u; k++) {
            for (uint32_t s = 0u; s < dimension; s++) {
                scaled[s] = (uint8_t)(((uint32_t)coords[s] * k) % 5u);
            }
            uint32_t q = encode_base5_u32(scaled, dimension);
            seen_a[q] = 1u;
            line[k - 1u] = q;
        }

        mm_i128 m4[4][4];
        for (uint32_t r = 0u; r < 4u; r++) {
            const int64_t *wq = row_taps + (size_t)label_to_row[line[r]] * 5u;
            mm_i128 wq0 = mm_i128_from_i64(wq[0]);
            uint32_t k_mul = r + 1u;
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t t_idx = (k_mul * (c + 1u)) % 5u;
                m4[r][c] = mm_i128_sub(mm_i128_from_i64(wq[t_idx]), wq0);
            }
        }

        int32_t minor_sign = 0;
        uint64_t minor_mag[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        uint32_t minor_len = 0u;
        mm_det4x4_i128_abs(m4, &minor_sign, minor_mag, &minor_len);
        if (minor_sign == 0) {
            *out_sign = 0;
            *out_bit_length = 0u;
            *out_num_limbs = 0u;
            goto cleanup_det;
        }
        if (minor_sign < 0) total_sign = -total_sign;
        len = mm_bigint_mul_limbs(limbs, len, minor_mag, minor_len, scratch);
    }

    /* Multiply by Gram magnitude 5^exponent5 in 5^27 chunks (5^27 = 7450580596923828125ULL < 2^63) */
    {
        static const uint64_t POW5_27 = 7450580596923828125ULL;
        uint64_t rem_exp = exponent5;
        while (rem_exp >= 27ULL) {
            len = mm_bigint_mul_u64(limbs, len, POW5_27);
            rem_exp -= 27ULL;
        }
        if (rem_exp > 0ULL) {
            uint64_t p5_tail = 1ULL;
            for (uint64_t e = 0ULL; e < rem_exp; e++) p5_tail *= 5ULL;
            len = mm_bigint_mul_u64(limbs, len, p5_tail);
        }
    }

    uint32_t bit_len = (len - 1u) * 64u + mm_bitlen64(limbs[len - 1u]);
    *out_sign = total_sign;
    *out_bit_length = bit_len;
    *out_num_limbs = len;

    if (counters) {
        /* Exact executed scalar algebraic operation count:
         *   - col_gains != NULL: n gain multiplications
         *   - per 4x4 projective line: 30 minor multiplications (twelve 2x2 minors + six pair products)
         *     + 1 product-accumulation multiplication, and 33 additions/subtractions
         *     (16 contrast subtractions + 17 minor additions/subtractions)
         *   - Gram factor 5^exponent5 */
        uint64_t gain_muls = (col_gains != NULL) ? (uint64_t)n : 0ULL;
        uint64_t muls = gain_muls + 31ULL * (uint64_t)count_lines + exponent5;
        uint64_t adds = 33ULL * (uint64_t)count_lines;
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = 0ULL;
        counters->total_scalar_ops = muls + adds;
    }

    if (len > max_limbs) {
        st = MM_ERR_OVERFLOW;
        goto cleanup_det;
    }
    memcpy(out_limbs_le, limbs, (size_t)len * sizeof(uint64_t));

cleanup_det:
    free(r_perm);
    free(c_perm);
    free(label_to_row);
    free(seen_a);
    free(seen_b);
    free(limbs);
    free(scratch);
    return st;
}

static int mm_is_prime_u32(uint32_t x) {
    if (x < 2u) return 0;
    if ((x & 1u) == 0u) return (x == 2u) ? 1 : 0;
    if (x % 3u == 0u) return (x == 3u) ? 1 : 0;
    for (uint32_t d = 5u; (uint64_t)d * (uint64_t)d <= (uint64_t)x; d += 6u) {
        if ((x % d) == 0u || (x % (d + 2u)) == 0u) return 0;
    }
    return 1;
}

static uint32_t mm_bigint_mod_u32(const uint64_t *limbs, uint32_t len, uint32_t mod_p) {
    if (len == 0u) return 0u;
    uint64_t p = (uint64_t)mod_p;
    uint64_t two32_mod = (1ULL << 32) % p;
    uint64_t two64_mod = (two32_mod * two32_mod) % p;
    uint64_t rem = 0ULL;
    for (uint32_t i = len; i > 0u; i--) {
        uint64_t w_mod = limbs[i - 1u] % p;
        rem = (rem * two64_mod + w_mod) % p;
    }
    return (uint32_t)rem;
}

/* Compute X <- X + c * M in base-2^64 little-endian limbs (0 <= c < 2^32) */
static uint32_t mm_bigint_add_mul_u32(
    uint64_t *x_limbs,
    uint32_t x_len,
    const uint64_t *m_limbs,
    uint32_t m_len,
    uint32_t c_factor
) {
    if (c_factor == 0u || m_len == 0u) return x_len;
    uint64_t cf = (uint64_t)c_factor;
    uint32_t lim = (x_len > m_len) ? x_len : m_len;
    uint64_t carry = 0ULL;
    for (uint32_t i = 0u; i < lim; i++) {
        uint64_t xi = (i < x_len) ? x_limbs[i] : 0ULL;
        uint64_t hi = 0ULL;
        uint64_t lo = (i < m_len) ? mm_u128_mul_u64(m_limbs[i], cf, &hi) : 0ULL;
        uint64_t s1 = xi + lo;
        uint64_t c1 = (s1 < xi) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        x_limbs[i] = s2;
        carry = hi + c1 + c2;
    }
    while (carry != 0ULL) {
        x_limbs[lim++] = carry;
        carry = 0ULL;
    }
    while (lim > 0u && x_limbs[lim - 1u] == 0ULL) lim--;
    return lim;
}

MM_API int dense_det_mod_primes_c11(
    uint32_t n_order,
    const int64_t *a_dense,
    uint32_t num_primes,
    const uint32_t *primes,
    uint32_t *out_residues,
    mm_int_counters *counters
) {
    if (n_order == 0u || !a_dense || num_primes == 0u || !primes || !out_residues) {
        return MM_BAD_ARGUMENT;
    }
    for (uint32_t m = 0u; m < num_primes; m++) {
        if (primes[m] < 3u || primes[m] >= (1u << 29)) {
            return MM_BAD_ARGUMENT;
        }
    }

    size_t nn = (size_t)n_order * (size_t)n_order;
    uint64_t *work = (uint64_t *)malloc(nn * sizeof(uint64_t));
    if (!work) return MM_ALLOCATION_FAILED;

    uint64_t muls = 0ULL;
    uint64_t adds = 0ULL;
    uint64_t divs = 0ULL;

    for (uint32_t m = 0u; m < num_primes; m++) {
        uint32_t p32 = primes[m];
        uint64_t p = (uint64_t)p32;
        int64_t sp = (int64_t)p32;

        for (size_t idx = 0u; idx < nn; idx++) {
            int64_t r = a_dense[idx] % sp;
            if (r < 0) r += sp;
            work[idx] = (uint64_t)r;
        }

        uint64_t det_mod = 1ULL;
        uint32_t steps_since_reduce = 0u;

        for (uint32_t col = 0u; col < n_order; col++) {
            uint32_t piv = n_order;
            for (uint32_t r = col; r < n_order; r++) {
                uint64_t v = work[(size_t)r * n_order + col] % p;
                work[(size_t)r * n_order + col] = v;
                if (piv == n_order && v != 0ULL) {
                    piv = r;
                }
            }
            if (piv == n_order) {
                det_mod = 0ULL;
                break;
            }
            if (piv != col) {
                uint64_t *r_col = work + (size_t)col * n_order;
                uint64_t *r_piv = work + (size_t)piv * n_order;
                for (uint32_t j = col; j < n_order; j++) {
                    uint64_t tmp = r_col[j];
                    r_col[j] = r_piv[j];
                    r_piv[j] = tmp;
                }
                if (det_mod != 0ULL) det_mod = p - det_mod;
            }

            uint64_t * __restrict cr = work + (size_t)col * n_order;
            uint64_t piv_val = cr[col];
            det_mod = (det_mod * piv_val) % p;
            muls += 1ULL;

            if (col + 1u == n_order) break;

            uint64_t inv_p = (uint64_t)mm_pow_mod_u32((uint32_t)piv_val, p32 - 2u, p32);
            divs += 1ULL;
            for (uint32_t j = col + 1u; j < n_order; j++) {
                cr[j] %= p;
            }

            uint64_t span = (uint64_t)(n_order - col - 1u);
            for (uint32_t r = col + 1u; r < n_order; r++) {
                uint64_t * __restrict rr = work + (size_t)r * n_order;
                uint64_t a_rc = rr[col];
                if (a_rc == 0ULL) continue;
                uint64_t fac = (a_rc * inv_p) % p;
                uint64_t neg_fac = p - fac;
                for (uint32_t j = col + 1u; j < n_order; j++) {
                    rr[j] += neg_fac * cr[j];
                }
                muls += 1ULL + span;
                adds += span;
            }

            /* Since p < 2^29, neg_fac * cr[j] < 2^58, so 60 updates fit strictly below 2^64 */
            steps_since_reduce++;
            if (steps_since_reduce >= 60u) {
                for (uint32_t r = col + 1u; r < n_order; r++) {
                    uint64_t * __restrict rr = work + (size_t)r * n_order;
                    for (uint32_t j = col + 1u; j < n_order; j++) {
                        rr[j] %= p;
                    }
                }
                steps_since_reduce = 0u;
            }
        }
        out_residues[m] = (uint32_t)det_mod;
    }

    if (counters) {
        counters->multiplications = muls;
        counters->additions = adds;
        counters->divisions = divs;
        counters->total_scalar_ops = muls + adds + divs;
    }

    free(work);
    return MM_OK;
}

MM_API int dense_det_crt_c11(
    uint32_t n_order,
    const int64_t *a_dense,
    uint32_t target_bits,
    int32_t *out_sign,
    uint32_t *out_bit_length,
    uint64_t *out_limbs_le,
    uint32_t max_limbs,
    uint32_t *out_num_limbs,
    uint32_t *out_primes_used,
    mm_int_counters *counters
) {
    if (n_order == 0u || !a_dense || !out_sign || !out_bit_length || !out_num_limbs ||
        (max_limbs > 0u && !out_limbs_le)) {
        return MM_BAD_ARGUMENT;
    }

    /* Compute certified Hadamard log2(2 * |det(A)|) upper bound when target_bits == 0 */
    uint32_t req_bits = target_bits;
    if (req_bits == 0u) {
        double log2_bound = 1.0;
        for (uint32_t i = 0u; i < n_order; i++) {
            const int64_t *ar = a_dense + (size_t)i * n_order;
            uint64_t row_max = mm_max_abs_i64(ar, n_order);
            if (row_max == 0ULL) {
                *out_sign = 0;
                *out_bit_length = 0u;
                *out_num_limbs = 0u;
                if (out_primes_used) *out_primes_used = 0u;
                if (counters) memset(counters, 0, sizeof(*counters));
                return MM_OK;
            }
            double scale = (double)row_max;
            double sum_sq = 0.0;
            for (uint32_t j = 0u; j < n_order; j++) {
                double q = (double)mm_abs_i64(ar[j]) / scale;
                sum_sq += q * q;
            }
            /* Upper bound on log2(row_2_norm) with FP safety margin */
            double row_bits = log((double)row_max * (1.0 + 1e-11)) / log(2.0)
                            + 0.5 * (log(sum_sq * (1.0 + 1e-11)) / log(2.0));
            log2_bound += row_bits;
        }
        req_bits = (uint32_t)ceil(log2_bound) + 32u;
    } else {
        req_bits += 4u; /* >= 2 * |det(A)| for signed symmetric range [-M/2, M/2) */
    }

    /* Each prime near 2^29 - k contributes >= 28.99 bits */
    uint32_t max_p = (req_bits / 28u) + 8u;
    uint32_t *primes = (uint32_t *)malloc((size_t)max_p * sizeof(uint32_t));
    uint32_t *residues = (uint32_t *)malloc((size_t)max_p * sizeof(uint32_t));
    uint32_t limb_cap = (req_bits / 64u) + 16u;
    uint64_t *m_limbs = (uint64_t *)calloc(limb_cap, sizeof(uint64_t));
    uint64_t *x_limbs = (uint64_t *)calloc(limb_cap, sizeof(uint64_t));
    uint64_t *two_x   = (uint64_t *)calloc(limb_cap, sizeof(uint64_t));
    if (!primes || !residues || !m_limbs || !x_limbs || !two_x) {
        free(primes); free(residues); free(m_limbs); free(x_limbs); free(two_x);
        return MM_ALLOCATION_FAILED;
    }

    m_limbs[0] = 1ULL;
    uint32_t m_len = 1u;
    uint32_t m_bits = 1u;
    uint32_t p_cnt = 0u;
    uint32_t cand = (1u << 29) - 3u;
    while (m_bits <= req_bits) {
        while (!mm_is_prime_u32(cand)) {
            cand -= 2u;
        }
        if (p_cnt >= max_p) {
            free(primes); free(residues); free(m_limbs); free(x_limbs); free(two_x);
            return MM_ALLOCATION_FAILED;
        }
        primes[p_cnt++] = cand;
        m_len = mm_bigint_mul_u64(m_limbs, m_len, (uint64_t)cand);
        m_bits = (m_len - 1u) * 64u + mm_bitlen64(m_limbs[m_len - 1u]);
        cand -= 2u;
    }

    if (out_primes_used) *out_primes_used = p_cnt;

    int st = dense_det_mod_primes_c11(n_order, a_dense, p_cnt, primes, residues, counters);
    if (st != MM_OK) {
        free(primes); free(residues); free(m_limbs); free(x_limbs); free(two_x);
        return st;
    }

    /* Incremental Garner CRT reconstruction into unsigned X in [0, M) */
    memset(m_limbs, 0, (size_t)limb_cap * sizeof(uint64_t));
    m_limbs[0] = 1ULL;
    m_len = 1u;
    uint32_t x_len = 0u;

    for (uint32_t k = 0u; k < p_cnt; k++) {
        uint32_t pk = primes[k];
        uint32_t rk = residues[k];
        uint32_t x_mod = mm_bigint_mod_u32(x_limbs, x_len, pk);
        uint32_t m_mod = mm_bigint_mod_u32(m_limbs, m_len, pk);
        uint32_t m_inv = mm_pow_mod_u32(m_mod, pk - 2u, pk);
        uint32_t diff  = (rk >= x_mod) ? (rk - x_mod) : (rk + pk - x_mod);
        uint32_t ck    = (uint32_t)(((uint64_t)diff * (uint64_t)m_inv) % (uint64_t)pk);
        if (ck != 0u) {
            x_len = mm_bigint_add_mul_u32(x_limbs, x_len, m_limbs, m_len, ck);
        }
        m_len = mm_bigint_mul_u64(m_limbs, m_len, (uint64_t)pk);
    }

    if (x_len == 0u) {
        *out_sign = 0;
        *out_bit_length = 0u;
        *out_num_limbs = 0u;
        free(primes); free(residues); free(m_limbs); free(x_limbs); free(two_x);
        return MM_OK;
    }

    /* Compare 2 * X against M to map [0, M) -> symmetric (-M/2, M/2) */
    uint32_t two_x_len = x_len;
    uint64_t sh_c = 0ULL;
    for (uint32_t i = 0u; i < x_len; i++) {
        two_x[i] = (x_limbs[i] << 1) | sh_c;
        sh_c = x_limbs[i] >> 63;
    }
    if (sh_c != 0ULL) {
        two_x[two_x_len++] = sh_c;
    }

    int is_neg = 0;
    if (two_x_len != m_len) {
        is_neg = (two_x_len > m_len) ? 1 : 0;
    } else {
        for (uint32_t i = m_len; i > 0u; i--) {
            if (two_x[i - 1u] != m_limbs[i - 1u]) {
                is_neg = (two_x[i - 1u] > m_limbs[i - 1u]) ? 1 : 0;
                break;
            }
        }
    }

    uint32_t mag_len = x_len;
    if (is_neg) {
        /* x_limbs <- M - X */
        uint64_t brw = 0ULL;
        for (uint32_t i = 0u; i < m_len; i++) {
            uint64_t xi = (i < x_len) ? x_limbs[i] : 0ULL;
            uint64_t bi = xi + brw;
            uint64_t b1 = (bi < xi) ? 1ULL : 0ULL;
            uint64_t b2 = (m_limbs[i] < bi) ? 1ULL : 0ULL;
            x_limbs[i] = m_limbs[i] - bi;
            brw = b1 | b2;
        }
        mag_len = m_len;
        while (mag_len > 0u && x_limbs[mag_len - 1u] == 0ULL) mag_len--;
    }

    uint32_t bit_len = (mag_len - 1u) * 64u + mm_bitlen64(x_limbs[mag_len - 1u]);
    *out_sign = is_neg ? -1 : 1;
    *out_bit_length = bit_len;
    *out_num_limbs = mag_len;

    if (mag_len > max_limbs) {
        free(primes); free(residues); free(m_limbs); free(x_limbs); free(two_x);
        return MM_ERR_OVERFLOW;
    }
    memcpy(out_limbs_le, x_limbs, (size_t)mag_len * sizeof(uint64_t));

    free(primes);
    free(residues);
    free(m_limbs);
    free(x_limbs);
    free(two_x);
    return MM_OK;
}

/* =========================================================================
 * Track 2: Exact Arbitrary IEEE-754 BF16 Multi-Bank Matrix Multiplication
 * ========================================================================= */

typedef struct big576 {
    uint64_t limb[MM_BF16_OUT_LIMBS];
    int32_t  sign;
} big576;

static void big576_zero(big576 *a) {
    memset(a->limb, 0, sizeof(a->limb));
    a->sign = 0;
}

static int big576_is_zero(const big576 *a) {
    for (int i = 0; i < MM_BF16_OUT_LIMBS; i++) {
        if (a->limb[i] != 0u) return 0;
    }
    return 1;
}

static int big576_cmp_mag(const uint64_t *a, const uint64_t *b) {
    for (int i = MM_BF16_OUT_LIMBS - 1; i >= 0; i--) {
        if (a[i] > b[i]) return 1;
        if (a[i] < b[i]) return -1;
    }
    return 0;
}

static void big576_add_mag(uint64_t *dst, const uint64_t *a, const uint64_t *b) {
    uint64_t carry = 0u;
    for (int i = 0; i < MM_BF16_OUT_LIMBS; i++) {
        uint64_t s1 = a[i] + b[i];
        uint64_t c1 = (s1 < a[i]) ? 1u : 0u;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1u : 0u;
        dst[i] = s2;
        carry = c1 + c2;
    }
}

static void big576_sub_mag(uint64_t *dst, const uint64_t *a, const uint64_t *b) {
    uint64_t borrow = 0u;
    for (int i = 0; i < MM_BF16_OUT_LIMBS; i++) {
        uint64_t bi = b[i] + borrow;
        uint64_t b1 = (bi < b[i]) ? 1u : 0u;
        uint64_t b2 = (a[i] < bi) ? 1u : 0u;
        dst[i] = a[i] - bi;
        borrow = b1 | b2;
    }
}

static void big576_add_signed(big576 *acc, const big576 *term, int32_t term_mul_sign) {
    int32_t ts = term->sign * term_mul_sign;
    if (ts == 0) return;
    if (acc->sign == 0) {
        memcpy(acc->limb, term->limb, sizeof(acc->limb));
        acc->sign = ts;
        return;
    }
    if (acc->sign == ts) {
        big576_add_mag(acc->limb, acc->limb, term->limb);
    } else {
        int cmp = big576_cmp_mag(acc->limb, term->limb);
        if (cmp == 0) {
            big576_zero(acc);
        } else if (cmp > 0) {
            big576_sub_mag(acc->limb, acc->limb, term->limb);
        } else {
            big576_sub_mag(acc->limb, term->limb, acc->limb);
            acc->sign = ts;
        }
    }
}

static big576 big576_neg_copy(const big576 *a) {
    big576 r = *a;
    r.sign = -a->sign;
    return r;
}

static void big576_sum2(big576 *dst, const big576 *a, const big576 *b, int32_t b_mul_sign) {
    *dst = *a;
    big576_add_signed(dst, b, b_mul_sign);
}

static void big576_shl(big576 *dst, const big576 *src, uint32_t shift) {
    if (src->sign == 0) {
        big576_zero(dst);
        return;
    }
    if (shift == 0u) {
        *dst = *src;
        return;
    }
    uint32_t word_shift = shift / 64u;
    uint32_t bit_shift = shift % 64u;
    uint64_t tmp[MM_BF16_OUT_LIMBS];
    memset(tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < MM_BF16_OUT_LIMBS; i++) {
        if (i + word_shift < MM_BF16_OUT_LIMBS) {
            tmp[i + word_shift] |= (src->limb[i] << bit_shift);
        }
        if (bit_shift != 0u && (i + word_shift + 1u) < MM_BF16_OUT_LIMBS) {
            tmp[i + word_shift + 1u] |= (src->limb[i] >> (64u - bit_shift));
        }
    }
    memcpy(dst->limb, tmp, sizeof(tmp));
    dst->sign = big576_is_zero(dst) ? 0 : src->sign;
}

static void big576_from_u64(big576 *dst, uint64_t mag, int32_t sign) {
    big576_zero(dst);
    if (mag != 0u && sign != 0) {
        dst->limb[0] = mag;
        dst->sign = sign;
    }
}

/* Direct two's-complement 576-bit accumulator for fast exact per-cell 2^-266 updates */
static void tc576_add_shifted_signed(uint64_t *tc, uint64_t mag, int32_t sgn, uint32_t shift) {
    if (mag == 0u || sgn == 0) return;
    uint32_t w = shift >> 6;
    uint32_t b = shift & 63u;
    if (w >= MM_BF16_OUT_LIMBS) return;

    uint64_t lo = mag << b;
    uint64_t hi = (b == 0u) ? 0u : (mag >> (64u - b));

    if (sgn > 0) {
        uint64_t s0 = tc[w] + lo;
        uint64_t c = (s0 < tc[w]) ? 1u : 0u;
        tc[w] = s0;
        if (w + 1u < MM_BF16_OUT_LIMBS) {
            uint64_t s1 = tc[w + 1u] + hi;
            uint64_t c1 = (s1 < tc[w + 1u]) ? 1u : 0u;
            uint64_t s2 = s1 + c;
            uint64_t c2 = (s2 < s1) ? 1u : 0u;
            tc[w + 1u] = s2;
            c = c1 + c2;
            for (uint32_t k = w + 2u; c != 0u && k < MM_BF16_OUT_LIMBS; k++) {
                uint64_t sk = tc[k] + c;
                c = (sk < tc[k]) ? 1u : 0u;
                tc[k] = sk;
            }
        }
    } else {
        uint64_t d0 = tc[w] - lo;
        uint64_t brw = (tc[w] < lo) ? 1u : 0u;
        tc[w] = d0;
        if (w + 1u < MM_BF16_OUT_LIMBS) {
            uint64_t sub1 = hi + brw;
            uint64_t b1 = (sub1 < hi) ? 1u : 0u;
            uint64_t b2 = (tc[w + 1u] < sub1) ? 1u : 0u;
            tc[w + 1u] -= sub1;
            brw = b1 | b2;
            for (uint32_t k = w + 2u; brw != 0u && k < MM_BF16_OUT_LIMBS; k++) {
                uint64_t prev = tc[k];
                tc[k] = prev - brw;
                brw = (prev < brw) ? 1u : 0u;
            }
        }
    }
}

static void tc576_to_big576(const uint64_t *tc, big576 *out) {
    int is_neg = ((tc[MM_BF16_OUT_LIMBS - 1] >> 63) & 1u) != 0u;
    if (!is_neg) {
        memcpy(out->limb, tc, sizeof(out->limb));
        out->sign = big576_is_zero(out) ? 0 : 1;
    } else {
        uint64_t carry = 1u;
        for (int i = 0; i < MM_BF16_OUT_LIMBS; i++) {
            uint64_t inv = ~tc[i];
            uint64_t s = inv + carry;
            carry = (s < inv) ? 1u : 0u;
            out->limb[i] = s;
        }
        out->sign = big576_is_zero(out) ? 0 : -1;
    }
}

/* Portable 128-bit signed two-limb integer for Fast128 BF16 lane */
typedef struct int128_s {
    uint64_t lo;
    int64_t  hi;
} int128_s;

static int128_s i128_zero(void) {
    int128_s z = {0u, 0};
    return z;
}

static int128_s i128_from_i64(int64_t v) {
    int128_s r;
    r.lo = (uint64_t)v;
    r.hi = (v < 0) ? -1 : 0;
    return r;
}

static int128_s i128_add(int128_s a, int128_s b) {
    int128_s r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = (int64_t)((uint64_t)a.hi + (uint64_t)b.hi + carry);
    return r;
}

static int128_s i128_neg(int128_s a) {
    int128_s r;
    r.lo = ~a.lo + 1u;
    r.hi = (int64_t)(~((uint64_t)a.hi) + ((r.lo == 0u) ? 1ULL : 0ULL));
    return r;
}

static int128_s i128_shl(int128_s a, uint32_t s) {
    if (s == 0u) return a;
    int128_s r = {0u, 0};
    if (s < 64u) {
        r.lo = a.lo << s;
        r.hi = (int64_t)(((uint64_t)a.hi << s) | (a.lo >> (64u - s)));
    } else if (s < 128u) {
        r.lo = 0u;
        r.hi = (int64_t)(a.lo << (s - 64u));
    }
    return r;
}

/* Branchless 128-bit left shift for certified 0 <= s < 128 (all sub-shifts < 64, zero UB) */
static int128_s i128_shl_lt128_branchless(int128_s a, uint32_t s) {
    uint32_t sh = s & 63u;
    uint64_t nz_sh_mask = 0ULL - (uint64_t)(sh != 0u);
    uint64_t ge64_mask  = 0ULL - (uint64_t)((s >> 6) & 1u);
    uint64_t lo_lt64    = a.lo << sh;
    uint64_t carry_bits = ((a.lo >> 1) >> (63u - sh)) & nz_sh_mask;
    uint64_t hi_lt64    = ((uint64_t)a.hi << sh) | carry_bits;
    int128_s r;
    r.lo = lo_lt64 & ~ge64_mask;
    r.hi = (int64_t)((hi_lt64 & ~ge64_mask) | (lo_lt64 & ge64_mask));
    return r;
}

static void big576_from_i128_shifted(big576 *dst, int128_s v, uint32_t scale_shift) {
    big576_zero(dst);
    if (v.lo == 0u && v.hi == 0) return;
    int32_t sign = (v.hi < 0) ? -1 : 1;
    int128_s mag = (v.hi < 0) ? i128_neg(v) : v;
    big576 tmp;
    big576_zero(&tmp);
    tmp.limb[0] = mag.lo;
    tmp.limb[1] = (uint64_t)mag.hi;
    tmp.sign = sign;
    big576_shl(dst, &tmp, scale_shift);
}

/* Single final IEEE-754 ties-to-even BF16 rounding from exact 2^-266 numerator */
static uint16_t round_exact_to_bf16(const big576 *val) {
    if (val->sign == 0 || big576_is_zero(val)) {
        return 0x0000u;
    }
    uint16_t sign_bit = (val->sign < 0) ? 0x8000u : 0x0000u;

    int top_limb = -1;
    for (int i = MM_BF16_OUT_LIMBS - 1; i >= 0; i--) {
        if (val->limb[i] != 0u) { top_limb = i; break; }
    }
    if (top_limb < 0) return 0x0000u;
    uint32_t top_bit = mm_bitlen64(val->limb[top_limb]) - 1u;
    int32_t msb = top_limb * 64 + (int32_t)top_bit;
    int32_t exp2 = msb - 266;

    #define MM_GET_BIT(p) (((p) >= 0 && (p) < (MM_BF16_OUT_LIMBS * 64)) ? \
        ((uint32_t)((val->limb[(p) >> 6] >> ((p) & 63)) & 1u)) : 0u)

    int any_below = 0;
    if (exp2 >= -126) {
        if (exp2 > 127) {
            return (uint16_t)(sign_bit | 0x7F80u);
        }
        int32_t lsb_pos = msb - 7;
        int32_t guard_pos = msb - 8;
        uint32_t sig8 = 0u;
        for (int b = 0; b < 8; b++) {
            sig8 = (sig8 << 1) | MM_GET_BIT(msb - b);
        }
        uint32_t guard = MM_GET_BIT(guard_pos);
        if (guard_pos > 0) {
            int32_t full_limbs = (guard_pos - 1) >> 6;
            for (int l = 0; l < full_limbs; l++) {
                if (val->limb[l] != 0u) { any_below = 1; break; }
            }
            int32_t rem_bit = (guard_pos - 1) & 63;
            if (!any_below && guard_pos >= 1) {
                uint64_t mask = (rem_bit == 63) ? ~0ULL : ((1ULL << (rem_bit + 1)) - 1ULL);
                if ((val->limb[full_limbs] & mask) != 0u) any_below = 1;
            }
        }
        uint32_t lsb = MM_GET_BIT(lsb_pos);
        uint32_t round_up = guard & (any_below ? 1u : lsb);
        sig8 += round_up;
        int32_t biased_e = exp2 + 127;
        if (sig8 >= 256u) {
            sig8 >>= 1;
            biased_e += 1;
            if (biased_e >= 255) {
                return (uint16_t)(sign_bit | 0x7F80u);
            }
        }
        return (uint16_t)(sign_bit | ((uint16_t)biased_e << 7) | (uint16_t)(sig8 & 0x7Fu));
    } else {
        uint32_t frac = 0u;
        for (int b = 6; b >= 0; b--) {
            frac = (frac << 1) | MM_GET_BIT(133 + b);
        }
        uint32_t guard = MM_GET_BIT(132);
        if (val->limb[0] != 0u || val->limb[1] != 0u || (val->limb[2] & 0xFULL) != 0u) {
            any_below = 1;
        }
        uint32_t lsb = frac & 1u;
        uint32_t round_up = guard & (any_below ? 1u : lsb);
        frac += round_up;
        if (frac >= 128u) {
            return (uint16_t)(sign_bit | (1u << 7));
        }
        return (uint16_t)(sign_bit | (uint16_t)frac);
    }
    #undef MM_GET_BIT
}

/* Direct zero-big576 IEEE-754 RNE BF16 rounding from (sgn * mag * 2^scale_shift) * 2^-266 */
static uint16_t round_scaled_u64_to_bf16(uint64_t mag, int32_t sgn, uint32_t scale_shift) {
    if (mag == 0ULL || sgn == 0) {
        return 0x0000u;
    }
    uint16_t sign_bit = (sgn < 0) ? 0x8000u : 0x0000u;
    uint32_t top_bit = mm_bitlen64(mag) - 1u;
    int32_t msb = (int32_t)scale_shift + (int32_t)top_bit;
    int32_t exp2 = msb - 266;

    if (exp2 >= -126) {
        if (exp2 > 127) {
            return (uint16_t)(sign_bit | 0x7F80u);
        }
        uint32_t sig8;
        if (top_bit >= 8u) {
            uint32_t shift_to_lsb = top_bit - 7u;
            sig8 = (uint32_t)(mag >> shift_to_lsb);
            uint32_t guard = (uint32_t)((mag >> (shift_to_lsb - 1u)) & 1ULL);
            int any_below = 0;
            if (shift_to_lsb >= 2u) {
                uint64_t mask = (1ULL << (shift_to_lsb - 1u)) - 1ULL;
                if ((mag & mask) != 0ULL) any_below = 1;
            }
            sig8 += guard & (any_below ? 1u : (sig8 & 1u));
        } else {
            sig8 = (uint32_t)(mag << (7u - top_bit));
        }
        int32_t biased_e = exp2 + 127;
        if (sig8 >= 256u) {
            sig8 >>= 1;
            biased_e += 1;
            if (biased_e >= 255) {
                return (uint16_t)(sign_bit | 0x7F80u);
            }
        }
        return (uint16_t)(sign_bit | ((uint16_t)biased_e << 7) | (uint16_t)(sig8 & 0x7Fu));
    } else {
        uint32_t frac = 0u;
        if (scale_shift >= 133u) {
            frac = (uint32_t)(mag << (scale_shift - 133u));
        } else {
            uint32_t rsh = 133u - scale_shift;
            frac = (rsh >= 64u) ? 0u : (uint32_t)(mag >> rsh);
            uint32_t g_bit = rsh - 1u;
            uint32_t guard = (g_bit >= 64u) ? 0u : (uint32_t)((mag >> g_bit) & 1ULL);
            int any_below = 0;
            if (g_bit >= 64u) {
                any_below = 1;
            } else if (g_bit > 0u) {
                uint64_t mask = (((uint64_t)1 << g_bit) - 1ULL);
                if ((mag & mask) != 0ULL) any_below = 1;
            }
            frac += guard & (any_below ? 1u : (frac & 1u));
            if (frac >= 128u) {
                return (uint16_t)(sign_bit | (1u << 7));
            }
        }
        return (uint16_t)(sign_bit | (uint16_t)frac);
    }
}

static uint16_t round_scaled_i128_to_bf16(int128_s v, uint32_t scale_shift) {
    if (v.lo == 0u && v.hi == 0) {
        return 0x0000u;
    }
    int32_t sgn = (v.hi < 0) ? -1 : 1;
    int128_s mag = (v.hi < 0) ? i128_neg(v) : v;
    uint64_t lo = mag.lo;
    uint64_t hi = (uint64_t)mag.hi;
    if (hi == 0ULL) {
        return round_scaled_u64_to_bf16(lo, sgn, scale_shift);
    }
    uint32_t hi_bits = mm_bitlen64(hi);
    uint64_t top64;
    if (hi_bits == 64u) {
        top64 = hi | ((lo != 0ULL) ? 1ULL : 0ULL);
    } else {
        top64 = (hi << (64u - hi_bits)) | (lo >> hi_bits);
        uint64_t rem_mask = (1ULL << hi_bits) - 1ULL;
        if ((lo & rem_mask) != 0ULL) {
            top64 |= 1ULL;
        }
    }
    return round_scaled_u64_to_bf16(top64, sgn, scale_shift + hi_bits);
}

static int bf16_decode(uint16_t w, int32_t *sign, uint8_t *odd, uint16_t *shift_u133) {
    uint32_t e = (w >> 7) & 0xFFu;
    uint32_t f = w & 0x7Fu;
    if (e == 255u) return MM_NONFINITE;
    uint32_t mant = (e == 0u) ? f : (128u + f);
    if (mant == 0u) {
        *sign = 0;
        *odd = 0u;
        *shift_u133 = 0u;
        return MM_OK;
    }
    uint32_t tz = mm_ctz32_nonzero(mant);
    *sign = (w & 0x8000u) ? -1 : 1;
    *odd = (uint8_t)(mant >> tz);
    *shift_u133 = (uint16_t)(((e == 0u) ? 0u : (e - 1u)) + tz);
    return MM_OK;
}

/* ---------- Plan Data Structures Covering All 5 Exact BF16 Methods ---------- */

typedef struct per_cell_term {
    uint32_t col;
    int16_t  signed_odd;  /* in [-255..+255], odd */
    uint8_t  bin_idx;     /* (odd - 1) >> 1 in [0..127] for UCNN/Tapson 128-bin */
    uint16_t shift_u133;  /* raw shift in [0..260] */
    uint16_t rel_shift;   /* shift_u133 - row.e_min */
} per_cell_term;

/* Compact 4-byte/weight term + exponent-grouped Horner header for like-for-like CertifiedFastMul */
typedef struct fast_mul_term {
    uint16_t local_col;   /* col & 0xFFFFu */
    int16_t  signed_odd;  /* in [-255..+255], odd */
} fast_mul_term;

typedef struct fast_mul_exp_group {
    uint16_t shift_u133;    /* raw shift in [0..260] */
    uint16_t shift_to_next; /* Horner shift gap to next lower group (0 on final e_min group) */
    uint16_t col_hi;        /* col >> 16 (0 for columns <= 65536) */
    uint16_t pad;
    uint32_t term_start;
    uint32_t term_count;
} fast_mul_exp_group;

typedef struct dag_node {
    uint32_t parent_ref;
    uint32_t col_idx;
    int8_t   col_sign;
} dag_node;

typedef struct signed_ref {
    uint32_t ref_idx;
    int8_t   sign;
} signed_ref;

typedef struct shift_group {
    uint16_t rel_shift;
    uint32_t ref_start;
    uint32_t ref_count;
} shift_group;

typedef struct row_bin {
    uint8_t  odd_val;
    uint8_t  half_gap;
    uint32_t group_start;
    uint32_t group_count;
} row_bin;

#define MM_T4_POS_ENTRIES 40u
#define MM_T4_ROW_TILE    128u

typedef struct csd_plane {
    uint16_t shift_to_next;
    uint16_t pos_count;
    uint32_t slot_start;
    uint32_t slot_count;
} csd_plane;

typedef struct compiled_row {
    uint16_t e_min;
    uint16_t max_rel_shift;
    uint8_t  nnz_bits;
    uint32_t nnz_count;
    uint32_t item_start; /* cell_start (0/1), bin_start (2), plane_start (3), or exp_group_start (4) */
    uint32_t item_count; /* nnz_count  (0/1), bin_count (2), plane_count (3), or exp_group_count (4) */
} compiled_row;

typedef struct compiled_bank {
    uint32_t num_rows;
    uint32_t row_start;
    uint32_t plane_start;
    uint32_t plane_count;
    uint32_t rt_start;
    uint32_t rt_count;
} compiled_bank;

struct mm_bf16_plan {
    uint32_t method;
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t columns;
    int      has_nonempty_row;
    uint32_t min_nonempty_row_extra;
    uint32_t max_nonempty_row_extra;

    compiled_bank *banks;
    compiled_row  *rows;

    /* Methods 0 (Exact Per-Cell Full576) & 1 (UCNN/Tapson 128-Odd-Bin) */
    per_cell_term *cells;
    uint32_t       num_cells;

    /* Method 4 (CertifiedFastMul: compact 4-byte exponent-grouped plan) */
    fast_mul_exp_group *fast_groups;
    uint32_t            num_fast_groups;
    fast_mul_term      *fast_terms;
    uint32_t            num_fast_terms;

    /* Method 2 (Odd-Group Subset-DAG Stream) */
    row_bin       *bins;
    uint32_t       num_bins;
    shift_group   *groups;
    uint32_t       num_groups;
    signed_ref    *refs;
    uint32_t       num_refs;
    dag_node      *dag;
    uint32_t       num_dag;

    /* Method 3 (SharedTernaryHornerT4: 40-entry positive table, split +/- slots & L2 row-tiling) */
    csd_plane     *csd_planes;
    uint32_t       num_csd_planes;
    uint16_t      *csd_slots_u16;
    uint32_t       num_csd_slots;
    uint32_t       t4_chunk_blocks;
    uint32_t       t4_num_subpanels;
    uint32_t       t4_num_row_tiles;
    uint32_t       t4_max_rt_planes;
    uint32_t      *t4_rt_row_start;
    uint32_t      *t4_rt_row_count;
    uint32_t      *t4_rt_plane_start;
    uint32_t      *t4_rt_plane_count;
    uint8_t       *t4_sp_counts;
    uint32_t      *t4_rt_sp_cnt_off;
    uint32_t      *t4_rt_sp_slot_off;

    mm_bf16_plan_info info;
};

struct mm_bf16_source {
    uint32_t columns;
    uint32_t num_dag;
    uint32_t num_blocks4;
    uint16_t s_min;
    uint32_t input_mag_bits;
    int      all_zero;
    int      fast_source_valid;

    /* Raw decoded input factors for Per-Cell 2^-266 method & Full576 fallback */
    int16_t  *x_signed_odd;
    uint16_t *x_shift_u133;

    int64_t  *x_i64;
    int64_t  *dag_i64;
    int64_t  *t4_i64;
    big576   *x_big;
    big576   *dag_big;
    big576   *t4_big;
};

/* ---------- Compilation Helpers for Methods 0..4 ---------- */

static int compile_cells_plan(
    mm_bf16_plan *plan,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights
) {
    uint32_t total_rows = plan->total_rows;
    uint64_t cells_cap64 = (uint64_t)total_rows * (uint64_t)columns;
    if (cells_cap64 == 0ULL) cells_cap64 = 1ULL;
    if (cells_cap64 > (1ULL << 29)) cells_cap64 = (1ULL << 29);
    uint32_t cells_cap = (uint32_t)cells_cap64;
    plan->cells = (per_cell_term *)malloc((size_t)cells_cap * sizeof(per_cell_term));
    if (!plan->cells) return MM_ALLOCATION_FAILED;

    uint32_t cell_pos = 0u;
    uint64_t occupied_bins_sum = 0u;
    uint32_t global_row = 0u;

    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].num_rows = bank_rows[b];
        plan->banks[b].row_start = global_row;
        const uint16_t *w_mat = bank_weights[b];

        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const uint16_t *w_row = w_mat + (size_t)r * columns;
            uint32_t start = cell_pos;
            uint16_t e_min = 0xFFFFu;
            uint16_t e_max = 0u;
            uint8_t seen_bin[128];
            memset(seen_bin, 0, sizeof(seen_bin));

            for (uint32_t c = 0u; c < columns; c++) {
                int32_t sgn; uint8_t odd; uint16_t sh;
                int st = bf16_decode(w_row[c], &sgn, &odd, &sh);
                if (st != MM_OK) return st;
                if (sgn == 0) continue;
                if (sh < e_min) e_min = sh;
                if (sh > e_max) e_max = sh;
                uint8_t bidx = (uint8_t)((odd - 1u) >> 1);
                seen_bin[bidx] = 1u;

                if (cell_pos >= cells_cap) {
                    if (cells_cap > (UINT32_MAX / 2u)) return MM_ALLOCATION_FAILED;
                    cells_cap *= 2u;
                    per_cell_term *nc = (per_cell_term *)realloc(plan->cells, (size_t)cells_cap * sizeof(per_cell_term));
                    if (!nc) return MM_ALLOCATION_FAILED;
                    plan->cells = nc;
                }
                plan->cells[cell_pos].col = c;
                plan->cells[cell_pos].signed_odd = (int16_t)(sgn * (int32_t)odd);
                plan->cells[cell_pos].bin_idx = bidx;
                plan->cells[cell_pos].shift_u133 = sh;
                plan->cells[cell_pos].rel_shift = 0u;
                cell_pos++;
            }

            uint32_t nnz = cell_pos - start;
            compiled_row *crow = &plan->rows[global_row];
            crow->nnz_count = nnz;
            crow->nnz_bits = (uint8_t)mm_ceil_log2_u32(nnz);
            crow->item_start = start;
            crow->item_count = nnz;
            if (nnz == 0u) {
                crow->e_min = 0u;
                crow->max_rel_shift = 0u;
            } else {
                crow->e_min = e_min;
                crow->max_rel_shift = (uint16_t)(e_max - e_min);
                for (uint32_t k = start; k < cell_pos; k++) {
                    plan->cells[k].rel_shift = (uint16_t)(plan->cells[k].shift_u133 - e_min);
                }
                for (uint32_t bi = 0u; bi < 128u; bi++) {
                    occupied_bins_sum += seen_bin[bi];
                }
            }
        }
    }

    size_t shrink_cells = (cell_pos > 0u) ? (size_t)cell_pos : 1u;
    per_cell_term *sc = (per_cell_term *)realloc(plan->cells, shrink_cells * sizeof(per_cell_term));
    if (sc) plan->cells = sc;

    plan->num_cells = cell_pos;
    uint64_t struct_bytes = (uint64_t)sizeof(mm_bf16_plan)
        + (uint64_t)num_banks * sizeof(compiled_bank)
        + (uint64_t)(total_rows > 0u ? total_rows : 1u) * sizeof(compiled_row)
        + (uint64_t)shrink_cells * sizeof(per_cell_term);

    plan->info.method = plan->method;
    plan->info.num_banks = num_banks;
    plan->info.total_rows = total_rows;
    plan->info.columns = columns;
    plan->info.raw_weight_bytes = 2ULL * total_rows * columns;
    plan->info.packed_plan_bytes = (plan->method == MM_BF16_EXACT_PER_CELL)
        ? (2ULL * total_rows * columns)
        : (32ULL + 8ULL * num_banks + 6ULL * total_rows + 5ULL * cell_pos);
    plan->info.allocated_struct_footprint_bytes = struct_bytes;
    plan->info.shared_table_or_dag_nodes = 0u;
    plan->info.reused_term_merges = 0u;
    plan->info.total_nonzero_weights = cell_pos;
    plan->info.total_occupied_bins_or_planes = (plan->method == MM_BF16_UCNN_TAPSON_128BIN)
        ? (128ULL * total_rows)
        : occupied_bins_sum;
    plan->info.multi_member_groups = 0u;
    plan->info.singleton_terms = cell_pos;
    plan->info.rtl_gap_shift_cycles = (plan->method == MM_BF16_UCNN_TAPSON_128BIN)
        ? (128ULL * total_rows)
        : 0ULL;
    plan->info.rtl_exact_tile_clocks_per_drive = (plan->method == MM_BF16_UCNN_TAPSON_128BIN)
        ? ((uint64_t)total_rows * (2ULL * columns + 130ULL))
        : 0ULL;
    return MM_OK;
}

typedef struct temp_fast_cell {
    uint32_t col;
    int16_t  signed_odd;
    uint16_t shift_u133;
} temp_fast_cell;

static int cmp_temp_fast_cell(const void *pa, const void *pb) {
    const temp_fast_cell *a = (const temp_fast_cell *)pa;
    const temp_fast_cell *b = (const temp_fast_cell *)pb;
    if (a->shift_u133 != b->shift_u133) return (a->shift_u133 < b->shift_u133) ? 1 : -1;
    if (a->col != b->col) return (a->col > b->col) ? 1 : -1;
    return 0;
}

static int compile_fast_mul_plan(
    mm_bf16_plan *plan,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights
) {
    uint32_t total_rows = plan->total_rows;
    uint64_t grps_cap64 = (uint64_t)total_rows * 16ULL + 16ULL;
    if (grps_cap64 > (1ULL << 29)) grps_cap64 = (1ULL << 29);
    uint64_t terms_cap64 = (uint64_t)total_rows * (uint64_t)columns;
    if (terms_cap64 == 0ULL) terms_cap64 = 1ULL;
    if (terms_cap64 > (1ULL << 29)) terms_cap64 = (1ULL << 29);
    uint32_t grps_cap = (uint32_t)grps_cap64;
    uint32_t terms_cap = (uint32_t)terms_cap64;

    plan->fast_groups = (fast_mul_exp_group *)malloc((size_t)grps_cap * sizeof(fast_mul_exp_group));
    plan->fast_terms  = (fast_mul_term *)malloc((size_t)terms_cap * sizeof(fast_mul_term));
    temp_fast_cell *row_buf    = (temp_fast_cell *)malloc((size_t)columns * sizeof(temp_fast_cell));
    temp_fast_cell *sorted_buf = (temp_fast_cell *)malloc((size_t)columns * sizeof(temp_fast_cell));
    if (!plan->fast_groups || !plan->fast_terms || !row_buf || !sorted_buf) {
        free(row_buf);
        free(sorted_buf);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t multi_grps = 0u;
    uint64_t singletons = 0u;
    uint32_t global_row = 0u;

    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].num_rows = bank_rows[b];
        plan->banks[b].row_start = global_row;
        const uint16_t *w_mat = bank_weights[b];

        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const uint16_t *w_row = w_mat + (size_t)r * columns;
            uint32_t nnz = 0u;
            uint16_t e_min = 0xFFFFu;
            uint16_t e_max = 0u;

            for (uint32_t c = 0u; c < columns; c++) {
                int32_t sgn; uint8_t odd; uint16_t sh;
                int st = bf16_decode(w_row[c], &sgn, &odd, &sh);
                if (st != MM_OK) { free(row_buf); free(sorted_buf); return st; }
                if (sgn == 0) continue;
                if (sh < e_min) e_min = sh;
                if (sh > e_max) e_max = sh;
                row_buf[nnz].col = c;
                row_buf[nnz].signed_odd = (int16_t)(sgn * (int32_t)odd);
                row_buf[nnz].shift_u133 = sh;
                nnz++;
            }

            compiled_row *crow = &plan->rows[global_row];
            crow->nnz_count = nnz;
            crow->nnz_bits = (uint8_t)mm_ceil_log2_u32(nnz);
            crow->item_start = plan->num_fast_groups;

            if (nnz == 0u) {
                crow->e_min = 0u;
                crow->max_rel_shift = 0u;
                crow->item_count = 0u;
                continue;
            }

            crow->e_min = e_min;
            crow->max_rel_shift = (uint16_t)(e_max - e_min);

            const temp_fast_cell *view = row_buf;
            if (e_max < 272u) {
                uint32_t sh_cnt[272];
                uint32_t sh_off[272];
                memset(sh_cnt + e_min, 0, (size_t)(e_max - e_min + 1u) * sizeof(uint32_t));
                for (uint32_t k = 0u; k < nnz; k++) {
                    sh_cnt[row_buf[k].shift_u133]++;
                }
                uint32_t running = 0u;
                for (int32_t sp_e = (int32_t)e_max; sp_e >= (int32_t)e_min; sp_e--) {
                    sh_off[sp_e] = running;
                    running += sh_cnt[sp_e];
                }
                for (uint32_t k = 0u; k < nnz; k++) {
                    uint16_t sh = row_buf[k].shift_u133;
                    sorted_buf[sh_off[sh]++] = row_buf[k];
                }
                view = sorted_buf;
            } else {
                qsort(row_buf, nnz, sizeof(temp_fast_cell), cmp_temp_fast_cell);
            }

            uint32_t idx = 0u;
            uint32_t row_groups_added = 0u;
            while (idx < nnz) {
                uint16_t cur_sh = view[idx].shift_u133;
                uint16_t cur_hi = (uint16_t)(view[idx].col >> 16);
                uint32_t t_start = plan->num_fast_terms;
                uint32_t t_cnt = 0u;

                while (idx < nnz &&
                       view[idx].shift_u133 == cur_sh &&
                       (uint16_t)(view[idx].col >> 16) == cur_hi) {
                    if (plan->num_fast_terms >= terms_cap) {
                        if (terms_cap > (UINT32_MAX / 2u)) { free(row_buf); free(sorted_buf); return MM_ALLOCATION_FAILED; }
                        terms_cap *= 2u;
                        fast_mul_term *nt = (fast_mul_term *)realloc(plan->fast_terms, (size_t)terms_cap * sizeof(fast_mul_term));
                        if (!nt) { free(row_buf); free(sorted_buf); return MM_ALLOCATION_FAILED; }
                        plan->fast_terms = nt;
                    }
                    plan->fast_terms[plan->num_fast_terms].local_col = (uint16_t)(view[idx].col & 0xFFFFu);
                    plan->fast_terms[plan->num_fast_terms].signed_odd = view[idx].signed_odd;
                    plan->num_fast_terms++;
                    t_cnt++;
                    idx++;
                }

                uint16_t next_sh = (idx < nnz) ? view[idx].shift_u133 : e_min;
                if (plan->num_fast_groups >= grps_cap) {
                    if (grps_cap > (UINT32_MAX / 2u)) { free(row_buf); free(sorted_buf); return MM_ALLOCATION_FAILED; }
                    grps_cap *= 2u;
                    fast_mul_exp_group *ng = (fast_mul_exp_group *)realloc(
                        plan->fast_groups, (size_t)grps_cap * sizeof(fast_mul_exp_group)
                    );
                    if (!ng) { free(row_buf); free(sorted_buf); return MM_ALLOCATION_FAILED; }
                    plan->fast_groups = ng;
                }
                plan->fast_groups[plan->num_fast_groups].shift_u133 = cur_sh;
                plan->fast_groups[plan->num_fast_groups].shift_to_next = (uint16_t)(cur_sh - next_sh);
                plan->fast_groups[plan->num_fast_groups].col_hi = cur_hi;
                plan->fast_groups[plan->num_fast_groups].pad = 0u;
                plan->fast_groups[plan->num_fast_groups].term_start = t_start;
                plan->fast_groups[plan->num_fast_groups].term_count = t_cnt;
                plan->num_fast_groups++;
                row_groups_added++;

                if (t_cnt > 1u) multi_grps++;
                else            singletons++;
            }
            crow->item_count = row_groups_added;
        }
    }
    free(row_buf);
    free(sorted_buf);

    size_t sg = (plan->num_fast_groups > 0u) ? (size_t)plan->num_fast_groups : 1u;
    size_t st_cnt = (plan->num_fast_terms > 0u) ? (size_t)plan->num_fast_terms : 1u;
    fast_mul_exp_group *rg = (fast_mul_exp_group *)realloc(plan->fast_groups, sg * sizeof(fast_mul_exp_group));
    fast_mul_term      *rt = (fast_mul_term *)realloc(plan->fast_terms, st_cnt * sizeof(fast_mul_term));
    if (rg) plan->fast_groups = rg;
    if (rt) plan->fast_terms = rt;

    uint64_t packed_bytes = 32ULL
        + 8ULL * num_banks
        + 6ULL * total_rows
        + 6ULL * plan->num_fast_groups
        + 4ULL * plan->num_fast_terms;
    uint64_t struct_bytes = (uint64_t)sizeof(mm_bf16_plan)
        + (uint64_t)num_banks * sizeof(compiled_bank)
        + (uint64_t)(total_rows > 0u ? total_rows : 1u) * sizeof(compiled_row)
        + (uint64_t)sg * sizeof(fast_mul_exp_group)
        + (uint64_t)st_cnt * sizeof(fast_mul_term);

    plan->info.method = MM_BF16_EXACT_PER_CELL_FAST;
    plan->info.num_banks = num_banks;
    plan->info.total_rows = total_rows;
    plan->info.columns = columns;
    plan->info.raw_weight_bytes = 2ULL * total_rows * columns;
    plan->info.packed_plan_bytes = packed_bytes;
    plan->info.allocated_struct_footprint_bytes = struct_bytes;
    plan->info.shared_table_or_dag_nodes = 0u;
    plan->info.reused_term_merges = 0u;
    plan->info.total_nonzero_weights = plan->num_fast_terms;
    plan->info.total_occupied_bins_or_planes = plan->num_fast_groups;
    plan->info.multi_member_groups = multi_grps;
    plan->info.singleton_terms = singletons;
    plan->info.rtl_gap_shift_cycles = 0ULL;
    plan->info.rtl_exact_tile_clocks_per_drive = 0ULL;
    return MM_OK;
}

typedef struct temp_cell {
    uint32_t col;
    int8_t   sign;
    uint8_t  odd;
    uint16_t rel_shift;
} temp_cell;

static int cmp_temp_cell(const void *pa, const void *pb) {
    const temp_cell *a = (const temp_cell *)pa;
    const temp_cell *b = (const temp_cell *)pb;
    if (a->odd != b->odd) return (b->odd > a->odd) ? 1 : -1;
    if (a->rel_shift != b->rel_shift) return (a->rel_shift > b->rel_shift) ? 1 : -1;
    if (a->col != b->col) return (a->col > b->col) ? 1 : -1;
    return 0;
}

typedef struct block_occurrence {
    uint32_t block_id;
    uint16_t pattern;
    uint32_t group_idx;
    int8_t   use_sign;
} block_occurrence;

static int cmp_block_occ_by_key(const void *pa, const void *pb) {
    const block_occurrence *a = (const block_occurrence *)pa;
    const block_occurrence *b = (const block_occurrence *)pb;
    if (a->block_id != b->block_id) return (a->block_id > b->block_id) ? 1 : -1;
    if (a->pattern != b->pattern) return (a->pattern > b->pattern) ? 1 : -1;
    if (a->group_idx != b->group_idx) return (a->group_idx > b->group_idx) ? 1 : -1;
    return 0;
}

typedef struct block_dag_map {
    uint16_t pattern;
    uint32_t ref_idx;
} block_dag_map;

static uint32_t ensure_block_dag_node(
    uint32_t block_start,
    uint16_t pattern,
    uint32_t columns,
    block_dag_map *map,
    uint32_t *map_len,
    dag_node **dag_arr,
    uint32_t *dag_len,
    uint32_t *dag_cap
) {
    uint8_t pos = (uint8_t)(pattern & 0xFFu);
    uint8_t neg = (uint8_t)((pattern >> 8) & 0xFFu);
    uint8_t active = (uint8_t)(pos | neg);

    if ((active & (active - 1u)) == 0u) {
        uint32_t bit = mm_ctz32_nonzero((uint32_t)active);
        return block_start + bit;
    }
    for (uint32_t i = 0u; i < *map_len; i++) {
        if (map[i].pattern == pattern) return map[i].ref_idx;
    }

    uint32_t hi_bit = 0u;
    for (uint32_t b = 7u; b > 0u; b--) {
        if ((active >> b) & 1u) { hi_bit = b; break; }
    }
    uint8_t bit_mask = (uint8_t)(1u << hi_bit);
    int8_t hi_sign = (pos & bit_mask) ? 1 : -1;
    uint16_t parent_pat = (uint16_t)((pos & ~bit_mask) | ((uint16_t)(neg & ~bit_mask) << 8));

    uint32_t parent_ref = ensure_block_dag_node(
        block_start, parent_pat, columns, map, map_len, dag_arr, dag_len, dag_cap
    );
    if (parent_ref == UINT32_MAX) return UINT32_MAX;

    if (*dag_len >= *dag_cap) {
        if (*dag_cap > (UINT32_MAX / 2u)) return UINT32_MAX;
        uint32_t ncap = (*dag_cap == 0u) ? 256u : (*dag_cap * 2u);
        dag_node *narr = (dag_node *)realloc(*dag_arr, (size_t)ncap * sizeof(dag_node));
        if (!narr) return UINT32_MAX;
        *dag_arr = narr;
        *dag_cap = ncap;
    }
    uint32_t node_id = *dag_len;
    (*dag_arr)[node_id].parent_ref = parent_ref;
    (*dag_arr)[node_id].col_idx = block_start + hi_bit;
    (*dag_arr)[node_id].col_sign = hi_sign;
    (*dag_len)++;

    uint32_t ref_idx = columns + node_id;
    map[*map_len].pattern = pattern;
    map[*map_len].ref_idx = ref_idx;
    (*map_len)++;
    return ref_idx;
}

static int compile_odd_group_dag_plan(
    mm_bf16_plan *plan,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights
) {
    const uint32_t g = 8u;
    const uint32_t min_fanout = 2u;
    uint32_t total_rows = plan->total_rows;

    temp_cell *row_buf = (temp_cell *)malloc((size_t)columns * sizeof(temp_cell));
    uint64_t bins_cap64 = (uint64_t)total_rows * 16ULL + 16ULL;
    if (bins_cap64 > (1ULL << 29)) bins_cap64 = (1ULL << 29);
    uint64_t grps_cap64 = (uint64_t)total_rows * 32ULL + 32ULL;
    if (grps_cap64 > (1ULL << 29)) grps_cap64 = (1ULL << 29);
    uint64_t refs_cap64 = ((uint64_t)total_rows * (uint64_t)columns) / 2ULL + 64ULL;
    if (refs_cap64 > (1ULL << 29)) refs_cap64 = (1ULL << 29);
    uint32_t bins_cap = (uint32_t)bins_cap64;
    uint32_t grps_cap = (uint32_t)grps_cap64;
    uint32_t refs_cap = (uint32_t)refs_cap64;
    plan->bins   = (row_bin *)malloc((size_t)bins_cap * sizeof(row_bin));
    plan->groups = (shift_group *)malloc((size_t)grps_cap * sizeof(shift_group));
    plan->refs   = (signed_ref *)malloc((size_t)refs_cap * sizeof(signed_ref));
    if (!row_buf || !plan->bins || !plan->groups || !plan->refs) {
        free(row_buf);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t total_nnz = 0u;
    uint32_t global_row = 0u;

    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].num_rows = bank_rows[b];
        plan->banks[b].row_start = global_row;
        const uint16_t *w_mat = bank_weights[b];

        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const uint16_t *w_row = w_mat + (size_t)r * columns;
            uint32_t nnz = 0u;
            uint16_t e_min = 0xFFFFu;
            uint16_t e_max = 0u;

            for (uint32_t c = 0u; c < columns; c++) {
                int32_t sgn; uint8_t odd; uint16_t sh;
                int st = bf16_decode(w_row[c], &sgn, &odd, &sh);
                if (st != MM_OK) { free(row_buf); return st; }
                if (sgn == 0) continue;
                if (sh < e_min) e_min = sh;
                if (sh > e_max) e_max = sh;
                row_buf[nnz].col = c;
                row_buf[nnz].sign = (int8_t)sgn;
                row_buf[nnz].odd = odd;
                row_buf[nnz].rel_shift = sh;
                nnz++;
            }

            compiled_row *crow = &plan->rows[global_row];
            crow->nnz_count = nnz;
            crow->nnz_bits = (uint8_t)mm_ceil_log2_u32(nnz);
            crow->item_start = plan->num_bins;

            if (nnz == 0u) {
                crow->e_min = 0u;
                crow->max_rel_shift = 0u;
                crow->item_count = 0u;
                continue;
            }

            total_nnz += nnz;
            crow->e_min = e_min;
            crow->max_rel_shift = (uint16_t)(e_max - e_min);
            for (uint32_t k = 0u; k < nnz; k++) {
                row_buf[k].rel_shift = (uint16_t)(row_buf[k].rel_shift - e_min);
            }

            qsort(row_buf, nnz, sizeof(temp_cell), cmp_temp_cell);

            uint32_t idx = 0u;
            uint32_t row_bins_added = 0u;
            while (idx < nnz) {
                uint8_t cur_odd = row_buf[idx].odd;
                uint32_t grp_start = plan->num_groups;
                uint32_t bin_grps = 0u;

                while (idx < nnz && row_buf[idx].odd == cur_odd) {
                    uint16_t cur_sh = row_buf[idx].rel_shift;
                    uint32_t ref_start = plan->num_refs;
                    uint32_t grp_refs = 0u;

                    while (idx < nnz && row_buf[idx].odd == cur_odd && row_buf[idx].rel_shift == cur_sh) {
                        if (plan->num_refs >= refs_cap) {
                            if (refs_cap > (UINT32_MAX / 2u)) { free(row_buf); return MM_ALLOCATION_FAILED; }
                            refs_cap *= 2u;
                            signed_ref *nr = (signed_ref *)realloc(plan->refs, (size_t)refs_cap * sizeof(signed_ref));
                            if (!nr) { free(row_buf); return MM_ALLOCATION_FAILED; }
                            plan->refs = nr;
                        }
                        plan->refs[plan->num_refs].ref_idx = row_buf[idx].col;
                        plan->refs[plan->num_refs].sign = row_buf[idx].sign;
                        plan->num_refs++;
                        grp_refs++;
                        idx++;
                    }

                    if (plan->num_groups >= grps_cap) {
                        if (grps_cap > (UINT32_MAX / 2u)) { free(row_buf); return MM_ALLOCATION_FAILED; }
                        grps_cap *= 2u;
                        shift_group *ng = (shift_group *)realloc(plan->groups, (size_t)grps_cap * sizeof(shift_group));
                        if (!ng) { free(row_buf); return MM_ALLOCATION_FAILED; }
                        plan->groups = ng;
                    }
                    plan->groups[plan->num_groups].rel_shift = cur_sh;
                    plan->groups[plan->num_groups].ref_start = ref_start;
                    plan->groups[plan->num_groups].ref_count = grp_refs;
                    plan->num_groups++;
                    bin_grps++;
                }

                if (plan->num_bins >= bins_cap) {
                    if (bins_cap > (UINT32_MAX / 2u)) { free(row_buf); return MM_ALLOCATION_FAILED; }
                    bins_cap *= 2u;
                    row_bin *nb = (row_bin *)realloc(plan->bins, (size_t)bins_cap * sizeof(row_bin));
                    if (!nb) { free(row_buf); return MM_ALLOCATION_FAILED; }
                    plan->bins = nb;
                }
                uint8_t next_odd = (idx < nnz) ? row_buf[idx].odd : 1u;
                uint8_t half_gap = (idx < nnz) ? (uint8_t)((cur_odd - next_odd) >> 1)
                                               : (uint8_t)((cur_odd - 1u) >> 1);
                plan->bins[plan->num_bins].odd_val = cur_odd;
                plan->bins[plan->num_bins].half_gap = half_gap;
                plan->bins[plan->num_bins].group_start = grp_start;
                plan->bins[plan->num_bins].group_count = bin_grps;
                plan->num_bins++;
                row_bins_added++;
            }
            crow->item_count = row_bins_added;
        }
    }
    free(row_buf);

    /* Hoist static shared g=8 block subsets across rows & banks into topological DAG */
    uint64_t dag_reused_refs = 0u;
    if (plan->num_groups > 0u) {
        uint64_t occ_cap64 = (uint64_t)plan->num_groups * 2ULL + 64ULL;
        if (occ_cap64 > (1ULL << 29)) occ_cap64 = (1ULL << 29);
        uint32_t occ_cap = (uint32_t)occ_cap64;
        uint32_t occ_len = 0u;
        block_occurrence *occs = (block_occurrence *)malloc((size_t)occ_cap * sizeof(block_occurrence));
        if (!occs) return MM_ALLOCATION_FAILED;

        for (uint32_t gi = 0u; gi < plan->num_groups; gi++) {
            shift_group *grp = &plan->groups[gi];
            if (grp->ref_count < 2u) continue;
            uint32_t p = grp->ref_start;
            uint32_t end = p + grp->ref_count;
            while (p < end) {
                uint32_t blk = plan->refs[p].ref_idx / g;
                uint32_t blk_start = blk * g;
                uint32_t q = p;
                uint8_t pos_m = 0u, neg_m = 0u;
                int8_t first_sign = plan->refs[p].sign;
                while (q < end && (plan->refs[q].ref_idx / g) == blk) {
                    uint32_t bit = plan->refs[q].ref_idx - blk_start;
                    int8_t rel_sgn = (plan->refs[q].sign == first_sign) ? 1 : -1;
                    if (rel_sgn > 0) pos_m |= (uint8_t)(1u << bit);
                    else             neg_m |= (uint8_t)(1u << bit);
                    q++;
                }
                if ((q - p) >= 2u) {
                    if (occ_len >= occ_cap) {
                        if (occ_cap > (UINT32_MAX / 2u)) { free(occs); return MM_ALLOCATION_FAILED; }
                        occ_cap *= 2u;
                        block_occurrence *no = (block_occurrence *)realloc(occs, (size_t)occ_cap * sizeof(block_occurrence));
                        if (!no) { free(occs); return MM_ALLOCATION_FAILED; }
                        occs = no;
                    }
                    occs[occ_len].block_id = blk;
                    occs[occ_len].pattern = (uint16_t)(pos_m | ((uint16_t)neg_m << 8));
                    occs[occ_len].group_idx = gi;
                    occs[occ_len].use_sign = first_sign;
                    occ_len++;
                }
                p = q;
            }
        }

        if (occ_len > 0u) {
            qsort(occs, occ_len, sizeof(block_occurrence), cmp_block_occ_by_key);
            dag_node *dag_arr = NULL;
            uint32_t dag_len = 0u, dag_cap = 0u;
            block_dag_map *bmap = (block_dag_map *)malloc(6561u * sizeof(block_dag_map));
            typedef struct grp_sub { uint32_t group_idx; uint32_t block_id; uint32_t ref_idx; int8_t sign; } grp_sub;
            grp_sub *subs = (grp_sub *)malloc((size_t)occ_len * sizeof(grp_sub));
            uint32_t subs_len = 0u;

            if (!bmap || !subs) {
                free(bmap); free(subs); free(occs);
                return MM_ALLOCATION_FAILED;
            }

            uint32_t cur_blk = UINT32_MAX;
            uint32_t bmap_len = 0u;
            uint32_t i = 0u;
            while (i < occ_len) {
                uint32_t blk = occs[i].block_id;
                if (blk != cur_blk) { cur_blk = blk; bmap_len = 0u; }
                uint16_t pat = occs[i].pattern;
                uint32_t j = i;
                while (j < occ_len && occs[j].block_id == blk && occs[j].pattern == pat) j++;
                if ((j - i) >= min_fanout) {
                    uint32_t ref_idx = ensure_block_dag_node(
                        blk * g, pat, columns, bmap, &bmap_len, &dag_arr, &dag_len, &dag_cap
                    );
                    if (ref_idx == UINT32_MAX) {
                        free(bmap); free(subs); free(occs); free(dag_arr);
                        return MM_ALLOCATION_FAILED;
                    }
                    for (uint32_t k = i; k < j; k++) {
                        subs[subs_len].group_idx = occs[k].group_idx;
                        subs[subs_len].block_id = blk;
                        subs[subs_len].ref_idx = ref_idx;
                        subs[subs_len].sign = occs[k].use_sign;
                        subs_len++;
                        dag_reused_refs++;
                    }
                }
                i = j;
            }
            free(bmap);
            free(occs);

            if (subs_len > 0u) {
                uint32_t *g_counts = (uint32_t *)calloc(plan->num_groups, sizeof(uint32_t));
                uint32_t *g_offsets = (uint32_t *)calloc(plan->num_groups + 1u, sizeof(uint32_t));
                grp_sub  *sorted_subs = (grp_sub *)malloc((size_t)subs_len * sizeof(grp_sub));
                signed_ref *new_refs = (signed_ref *)malloc((size_t)plan->num_refs * sizeof(signed_ref));
                if (!g_counts || !g_offsets || !sorted_subs || !new_refs) {
                    free(g_counts); free(g_offsets); free(sorted_subs); free(new_refs);
                    free(subs); free(dag_arr);
                    return MM_ALLOCATION_FAILED;
                }
                for (uint32_t s = 0u; s < subs_len; s++) g_counts[subs[s].group_idx]++;
                for (uint32_t gi = 0u; gi < plan->num_groups; gi++) g_offsets[gi + 1u] = g_offsets[gi] + g_counts[gi];
                memset(g_counts, 0, plan->num_groups * sizeof(uint32_t));
                for (uint32_t s = 0u; s < subs_len; s++) {
                    uint32_t gi = subs[s].group_idx;
                    sorted_subs[g_offsets[gi] + g_counts[gi]++] = subs[s];
                }

                uint32_t new_ref_len = 0u;
                for (uint32_t gi = 0u; gi < plan->num_groups; gi++) {
                    shift_group *grp = &plan->groups[gi];
                    uint32_t s_begin = g_offsets[gi];
                    uint32_t s_end   = g_offsets[gi + 1u];
                    uint32_t new_start = new_ref_len;
                    if (s_begin == s_end) {
                        memcpy(new_refs + new_ref_len, plan->refs + grp->ref_start,
                               (size_t)grp->ref_count * sizeof(signed_ref));
                        new_ref_len += grp->ref_count;
                    } else {
                        uint32_t p = grp->ref_start;
                        uint32_t end = p + grp->ref_count;
                        while (p < end) {
                            uint32_t blk = plan->refs[p].ref_idx / g;
                            uint32_t q = p;
                            while (q < end && (plan->refs[q].ref_idx / g) == blk) q++;
                            int replaced = 0;
                            for (uint32_t si = s_begin; si < s_end; si++) {
                                if (sorted_subs[si].block_id == blk) {
                                    new_refs[new_ref_len].ref_idx = sorted_subs[si].ref_idx;
                                    new_refs[new_ref_len].sign = sorted_subs[si].sign;
                                    new_ref_len++;
                                    replaced = 1;
                                    break;
                                }
                            }
                            if (!replaced) {
                                for (uint32_t c = p; c < q; c++) new_refs[new_ref_len++] = plan->refs[c];
                            }
                            p = q;
                        }
                    }
                    grp->ref_start = new_start;
                    grp->ref_count = new_ref_len - new_start;
                }
                free(plan->refs);
                plan->refs = new_refs;
                plan->num_refs = new_ref_len;
                plan->dag = dag_arr;
                plan->num_dag = dag_len;
                free(g_counts); free(g_offsets); free(sorted_subs);
            } else {
                free(dag_arr);
            }
            free(subs);
        } else {
            free(occs);
        }
    }

    size_t sb = (plan->num_bins > 0u)   ? (size_t)plan->num_bins   : 1u;
    size_t sg = (plan->num_groups > 0u) ? (size_t)plan->num_groups : 1u;
    size_t sr = (plan->num_refs > 0u)   ? (size_t)plan->num_refs   : 1u;
    row_bin     *rb = (row_bin *)realloc(plan->bins, sb * sizeof(row_bin));
    shift_group *rg = (shift_group *)realloc(plan->groups, sg * sizeof(shift_group));
    signed_ref  *rr = (signed_ref *)realloc(plan->refs, sr * sizeof(signed_ref));
    if (rb) plan->bins = rb;
    if (rg) plan->groups = rg;
    if (rr) plan->refs = rr;
    if (plan->dag && plan->num_dag > 0u) {
        dag_node *rd = (dag_node *)realloc(plan->dag, (size_t)plan->num_dag * sizeof(dag_node));
        if (rd) plan->dag = rd;
    }

    uint64_t multi_grps = 0u, singletons = 0u;
    for (uint32_t gi = 0u; gi < plan->num_groups; gi++) {
        if (plan->groups[gi].ref_count > 1u) multi_grps++;
        else                                 singletons++;
    }
    uint64_t ref_bytes = ((columns + plan->num_dag) > 32767u) ? 3ULL : 2ULL;
    uint64_t multi_ref_total = plan->num_refs - singletons;
    uint64_t packed_bytes = 32ULL
        + 8ULL * num_banks
        + 6ULL * total_rows
        + 5ULL * plan->num_dag
        + 3ULL * plan->num_bins
        + singletons * (2ULL + ref_bytes)
        + multi_grps * 4ULL + multi_ref_total * ref_bytes;

    uint64_t struct_bytes = (uint64_t)sizeof(mm_bf16_plan)
        + (uint64_t)num_banks * sizeof(compiled_bank)
        + (uint64_t)(total_rows > 0u ? total_rows : 1u) * sizeof(compiled_row)
        + (uint64_t)sb * sizeof(row_bin)
        + (uint64_t)sg * sizeof(shift_group)
        + (uint64_t)sr * sizeof(signed_ref)
        + (uint64_t)plan->num_dag * sizeof(dag_node);

    uint64_t gap_shift_clocks = 0u;
    for (uint32_t bi = 0u; bi < plan->num_bins; bi++) {
        /* [DEPRECATED STALL REMOVED]: Bit 0 of half_gap (including adjacent odd bins half_gap == 1)
         * folds directly on the ST_EXEC bin-completion edge in ResidentBinStreamTile (0 stall clocks);
         * ST_GAP_SHIFT steps strictly over set bits k >= 1 in popcount(half_gap >> 1) clocks. */
        gap_shift_clocks += mm_popcount32((uint32_t)(plan->bins[bi].half_gap >> 1));
    }
    /* Exact ResidentBinStreamTile state-machine clocks per active drive:
     *   columns (input SRAM load) + num_dag (shared subset DAG SRAM build)
     *   + total_rows * (1 ST_IDLE + 1 ST_OUT) + num_refs (ST_EXEC uops) + sum popcount(half_gap) (ST_GAP_SHIFT) */
    uint64_t exact_rtl_clocks = (uint64_t)columns
        + (uint64_t)plan->num_dag
        + 2ULL * (uint64_t)total_rows
        + (uint64_t)plan->num_refs
        + gap_shift_clocks;

    plan->info.method = MM_BF16_ODD_GROUP_DAG;
    plan->info.num_banks = num_banks;
    plan->info.total_rows = total_rows;
    plan->info.columns = columns;
    plan->info.raw_weight_bytes = 2ULL * total_rows * columns;
    plan->info.packed_plan_bytes = packed_bytes;
    plan->info.allocated_struct_footprint_bytes = struct_bytes;
    plan->info.shared_table_or_dag_nodes = plan->num_dag;
    plan->info.reused_term_merges = dag_reused_refs;
    plan->info.total_nonzero_weights = total_nnz;
    plan->info.total_occupied_bins_or_planes = plan->num_bins;
    plan->info.multi_member_groups = multi_grps;
    plan->info.singleton_terms = singletons;
    plan->info.rtl_gap_shift_cycles = gap_shift_clocks;
    plan->info.rtl_exact_tile_clocks_per_drive = exact_rtl_clocks;
    return MM_OK;
}

typedef struct temp_csd_trit {
    uint16_t plane;
    uint32_t block4;
    uint8_t  pos4;
    int8_t   trit;
} temp_csd_trit;

static int cmp_temp_csd_trit(const void *pa, const void *pb) {
    const temp_csd_trit *a = (const temp_csd_trit *)pa;
    const temp_csd_trit *b = (const temp_csd_trit *)pb;
    if (a->plane != b->plane) return (a->plane < b->plane) ? 1 : -1;
    if (a->block4 != b->block4) return (a->block4 > b->block4) ? 1 : -1;
    if (a->pos4 != b->pos4) return (a->pos4 > b->pos4) ? 1 : -1;
    return 0;
}

static uint32_t recode_naf_u32(
    uint32_t odd_mag,
    int32_t sgn,
    uint16_t base_shift,
    uint32_t col,
    temp_csd_trit *dst,
    uint16_t *io_h_min,
    uint16_t *io_h_max
) {
    uint32_t v = odd_mag;
    uint16_t pos = base_shift;
    uint32_t count = 0u;
    while (v > 0u) {
        if ((v & 1u) != 0u) {
            int32_t d = 2 - (int32_t)(v & 3u);
            int8_t final_trit = (int8_t)(sgn * d);
            if (pos < *io_h_min) *io_h_min = pos;
            if (pos > *io_h_max) *io_h_max = pos;
            dst[count].plane = pos;
            dst[count].block4 = col >> 2;
            dst[count].pos4 = (uint8_t)(col & 3u);
            dst[count].trit = final_trit;
            count++;
            v = (uint32_t)((int32_t)v - d);
        }
        v >>= 1;
        pos++;
    }
    return count;
}

static int compile_shared_ternary_horner_t4_plan(
    mm_bf16_plan *plan,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights
) {
    /* 40-entry canonical positive sign-symmetric T4 table + split pos/neg uint16_t slots + L2 row-tiling:
     *   - T4[80 - c] = -T4[c] and T4[40] = 0, so only the 40 canonical positive entries c in {41..80}
     *     (mapped to pos_idx = c - 41 in {0..39}) are stored per 4-column block (cutting table size
     *     in half: 640 KB at K=1024 with num_sp=1, and 320 KB per 128-block sub-panel for K > 1024).
     *   - Slots within each plane (or (row_tile, sp_id, plane)) are split into pos_cnt unconditional
     *     additions (+= tv[...]) followed by neg_cnt unconditional subtractions (-= tv[...]).
     *   - For K > 1024 (num_sp > 1), rows are tiled into L2-resident tiles of MM_T4_ROW_TILE (128) rows
     *     so active plane_acc (~150 KB) + active sub-panel table (320 KB) stay 100% L2-resident. */
    uint32_t total_rows = plan->total_rows;
    uint32_t nb4 = (columns + 3u) / 4u;
    uint32_t chunk_blocks = (nb4 <= 256u) ? ((nb4 > 0u) ? nb4 : 1u) : 128u;
    uint32_t num_sp = (nb4 > 0u) ? ((nb4 + chunk_blocks - 1u) / chunk_blocks) : 1u;
    plan->t4_chunk_blocks = chunk_blocks;
    plan->t4_num_subpanels = num_sp;

    uint64_t planes_cap64 = (uint64_t)total_rows * 16ULL + 16ULL;
    if (planes_cap64 > (1ULL << 29)) planes_cap64 = (1ULL << 29);
    uint64_t slots_cap64 = ((uint64_t)total_rows * (uint64_t)nb4) * 3ULL + 64ULL;
    if (slots_cap64 > (1ULL << 29)) slots_cap64 = (1ULL << 29);
    uint32_t planes_cap = (uint32_t)planes_cap64;
    uint32_t slots_cap = (uint32_t)slots_cap64;

    plan->csd_planes    = (csd_plane *)malloc((size_t)planes_cap * sizeof(csd_plane));
    plan->csd_slots_u16 = (uint16_t *)malloc((size_t)slots_cap * sizeof(uint16_t));
    uint8_t *raw_sp_cnt = NULL;
    if (num_sp > 1u) {
        raw_sp_cnt = (uint8_t *)calloc((size_t)planes_cap * (size_t)num_sp * 2u, sizeof(uint8_t));
    }
    temp_csd_trit *trit_buf    = (temp_csd_trit *)malloc((size_t)columns * 5u * sizeof(temp_csd_trit));
    temp_csd_trit *sorted_trit = (temp_csd_trit *)malloc((size_t)columns * 5u * sizeof(temp_csd_trit));
    uint16_t *pos_tmp = (uint16_t *)malloc(((size_t)nb4 + 1u) * sizeof(uint16_t));
    uint16_t *neg_tmp = (uint16_t *)malloc(((size_t)nb4 + 1u) * sizeof(uint16_t));
    if (!plan->csd_planes || !plan->csd_slots_u16 || (num_sp > 1u && !raw_sp_cnt) ||
        !trit_buf || !sorted_trit || !pos_tmp || !neg_tmp) {
        free(raw_sp_cnt);
        free(trit_buf);
        free(sorted_trit);
        free(pos_tmp);
        free(neg_tmp);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t total_nnz = 0u;
    uint64_t multi_col_slots = 0u;
    uint64_t single_col_slots = 0u;
    uint64_t reused_trit_merges = 0u;
    uint64_t rtl_t4_4slot_clocks = 0u;
    uint32_t col_bits = mm_ceil_log2_u32(columns);
    uint32_t global_row = 0u;

    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].num_rows = bank_rows[b];
        plan->banks[b].row_start = global_row;
        plan->banks[b].plane_start = plan->num_csd_planes;
        plan->banks[b].rt_start = 0u;
        plan->banks[b].rt_count = 0u;
        const uint16_t *w_mat = bank_weights[b];

        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const uint16_t *w_row = w_mat + (size_t)r * columns;
            uint32_t nnz = 0u;
            uint32_t ntrits = 0u;
            uint16_t h_min = 0xFFFFu;
            uint16_t h_max = 0u;

            for (uint32_t c = 0u; c < columns; c++) {
                int32_t sgn; uint8_t odd; uint16_t sh;
                int st = bf16_decode(w_row[c], &sgn, &odd, &sh);
                if (st != MM_OK) {
                    free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                    return st;
                }
                if (sgn == 0) continue;
                nnz++;
                ntrits += recode_naf_u32((uint32_t)odd, sgn, sh, c, trit_buf + ntrits, &h_min, &h_max);
            }

            compiled_row *crow = &plan->rows[global_row];
            crow->nnz_count = nnz;
            crow->nnz_bits = (uint8_t)(col_bits + 2u);
            crow->item_start = plan->num_csd_planes;

            if (ntrits == 0u) {
                crow->e_min = 0u;
                crow->max_rel_shift = 0u;
                crow->item_count = 0u;
                rtl_t4_4slot_clocks += 1ULL;
                continue;
            }

            total_nnz += nnz;
            crow->e_min = h_min;
            crow->max_rel_shift = (uint16_t)(h_max - h_min);

            const temp_csd_trit *trit_view = trit_buf;
            if (h_max < 272u) {
                uint32_t plane_cnt[272];
                uint32_t plane_off[272];
                memset(plane_cnt + h_min, 0, (size_t)(h_max - h_min + 1u) * sizeof(uint32_t));
                for (uint32_t ti = 0u; ti < ntrits; ti++) {
                    plane_cnt[trit_buf[ti].plane]++;
                }
                uint32_t running = 0u;
                for (int32_t hp = (int32_t)h_max; hp >= (int32_t)h_min; hp--) {
                    plane_off[hp] = running;
                    running += plane_cnt[hp];
                }
                for (uint32_t ti = 0u; ti < ntrits; ti++) {
                    uint16_t pl = trit_buf[ti].plane;
                    sorted_trit[plane_off[pl]++] = trit_buf[ti];
                }
                trit_view = sorted_trit;
            } else {
                qsort(trit_buf, ntrits, sizeof(temp_csd_trit), cmp_temp_csd_trit);
            }

            uint32_t idx = 0u;
            uint32_t row_planes_added = 0u;
            while (idx < ntrits) {
                if (plan->num_csd_planes >= planes_cap) {
                    if (planes_cap > (UINT32_MAX / 2u)) {
                        free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                        return MM_ALLOCATION_FAILED;
                    }
                    uint32_t old_cap = planes_cap;
                    planes_cap *= 2u;
                    csd_plane *np = (csd_plane *)realloc(plan->csd_planes, (size_t)planes_cap * sizeof(csd_plane));
                    if (!np) {
                        free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                        return MM_ALLOCATION_FAILED;
                    }
                    plan->csd_planes = np;
                    if (num_sp > 1u) {
                        uint8_t *nc = (uint8_t *)realloc(
                            raw_sp_cnt, (size_t)planes_cap * (size_t)num_sp * 2u * sizeof(uint8_t)
                        );
                        if (!nc) {
                            free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                            return MM_ALLOCATION_FAILED;
                        }
                        memset(nc + (size_t)old_cap * (size_t)num_sp * 2u, 0,
                               (size_t)(planes_cap - old_cap) * (size_t)num_sp * 2u * sizeof(uint8_t));
                        raw_sp_cnt = nc;
                    }
                }

                uint32_t cur_plane_idx = plan->num_csd_planes;
                uint16_t cur_h = trit_view[idx].plane;
                uint32_t slot_start = plan->num_csd_slots;
                uint32_t slot_cnt = 0u;
                uint32_t plane_pos_cnt = 0u;

                if (num_sp == 1u) {
                    uint32_t pcnt = 0u, ncnt = 0u;
                    while (idx < ntrits && trit_view[idx].plane == cur_h) {
                        uint32_t blk = trit_view[idx].block4;
                        int8_t d[4] = {0, 0, 0, 0};
                        uint32_t active_in_blk = 0u;
                        while (idx < ntrits && trit_view[idx].plane == cur_h && trit_view[idx].block4 == blk) {
                            d[trit_view[idx].pos4] = trit_view[idx].trit;
                            active_in_blk++;
                            idx++;
                        }
                        uint32_t code = (uint32_t)(d[0] + 1)
                                      + 3u * (uint32_t)(d[1] + 1)
                                      + 9u * (uint32_t)(d[2] + 1)
                                      + 27u * (uint32_t)(d[3] + 1);
                        if (code != 40u) {
                            if (code > 40u) {
                                pos_tmp[pcnt++] = (uint16_t)(blk * MM_T4_POS_ENTRIES + (code - 41u));
                            } else {
                                neg_tmp[ncnt++] = (uint16_t)(blk * MM_T4_POS_ENTRIES + (39u - code));
                            }
                            if (active_in_blk > 1u) {
                                multi_col_slots++;
                                reused_trit_merges += (active_in_blk - 1u);
                            } else {
                                single_col_slots++;
                            }
                        }
                    }
                    uint32_t add_cnt = pcnt + ncnt;
                    while (plan->num_csd_slots + add_cnt > slots_cap) {
                        if (slots_cap > (UINT32_MAX / 2u)) {
                            free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                            return MM_ALLOCATION_FAILED;
                        }
                        slots_cap *= 2u;
                        uint16_t *ns16 = (uint16_t *)realloc(plan->csd_slots_u16, (size_t)slots_cap * sizeof(uint16_t));
                        if (!ns16) {
                            free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                            return MM_ALLOCATION_FAILED;
                        }
                        plan->csd_slots_u16 = ns16;
                    }
                    if (pcnt > 0u) {
                        memcpy(plan->csd_slots_u16 + plan->num_csd_slots, pos_tmp, (size_t)pcnt * sizeof(uint16_t));
                        plan->num_csd_slots += pcnt;
                    }
                    if (ncnt > 0u) {
                        memcpy(plan->csd_slots_u16 + plan->num_csd_slots, neg_tmp, (size_t)ncnt * sizeof(uint16_t));
                        plan->num_csd_slots += ncnt;
                    }
                    plane_pos_cnt = pcnt;
                    slot_cnt = add_cnt;
                } else {
                    while (idx < ntrits && trit_view[idx].plane == cur_h) {
                        uint32_t sp_id = trit_view[idx].block4 / chunk_blocks;
                        uint32_t sp_blk_end = (sp_id + 1u) * chunk_blocks;
                        uint32_t pcnt = 0u, ncnt = 0u;
                        while (idx < ntrits && trit_view[idx].plane == cur_h && trit_view[idx].block4 < sp_blk_end) {
                            uint32_t blk = trit_view[idx].block4;
                            int8_t d[4] = {0, 0, 0, 0};
                            uint32_t active_in_blk = 0u;
                            while (idx < ntrits && trit_view[idx].plane == cur_h && trit_view[idx].block4 == blk) {
                                d[trit_view[idx].pos4] = trit_view[idx].trit;
                                active_in_blk++;
                                idx++;
                            }
                            uint32_t code = (uint32_t)(d[0] + 1)
                                          + 3u * (uint32_t)(d[1] + 1)
                                          + 9u * (uint32_t)(d[2] + 1)
                                          + 27u * (uint32_t)(d[3] + 1);
                            if (code != 40u) {
                                uint32_t local_blk = blk - sp_id * chunk_blocks;
                                if (code > 40u) {
                                    pos_tmp[pcnt++] = (uint16_t)(local_blk * MM_T4_POS_ENTRIES + (code - 41u));
                                } else {
                                    neg_tmp[ncnt++] = (uint16_t)(local_blk * MM_T4_POS_ENTRIES + (39u - code));
                                }
                                if (active_in_blk > 1u) {
                                    multi_col_slots++;
                                    reused_trit_merges += (active_in_blk - 1u);
                                } else {
                                    single_col_slots++;
                                }
                            }
                        }
                        uint32_t add_cnt = pcnt + ncnt;
                        if (add_cnt > 0u) {
                            while (plan->num_csd_slots + add_cnt > slots_cap) {
                                if (slots_cap > (UINT32_MAX / 2u)) {
                                    free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                                    return MM_ALLOCATION_FAILED;
                                }
                                slots_cap *= 2u;
                                uint16_t *ns16 = (uint16_t *)realloc(
                                    plan->csd_slots_u16, (size_t)slots_cap * sizeof(uint16_t)
                                );
                                if (!ns16) {
                                    free(raw_sp_cnt); free(trit_buf); free(sorted_trit); free(pos_tmp); free(neg_tmp);
                                    return MM_ALLOCATION_FAILED;
                                }
                                plan->csd_slots_u16 = ns16;
                            }
                            if (pcnt > 0u) {
                                memcpy(plan->csd_slots_u16 + plan->num_csd_slots, pos_tmp, (size_t)pcnt * sizeof(uint16_t));
                                plan->num_csd_slots += pcnt;
                            }
                            if (ncnt > 0u) {
                                memcpy(plan->csd_slots_u16 + plan->num_csd_slots, neg_tmp, (size_t)ncnt * sizeof(uint16_t));
                                plan->num_csd_slots += ncnt;
                            }
                            size_t cbase = ((size_t)cur_plane_idx * (size_t)num_sp + sp_id) * 2u;
                            raw_sp_cnt[cbase + 0u] = (uint8_t)pcnt;
                            raw_sp_cnt[cbase + 1u] = (uint8_t)ncnt;
                            slot_cnt += add_cnt;
                        }
                    }
                }

                uint16_t next_h = (idx < ntrits) ? trit_view[idx].plane : h_min;
                uint16_t sh_next = (uint16_t)(cur_h - next_h);
                plan->csd_planes[cur_plane_idx].shift_to_next = sh_next;
                plan->csd_planes[cur_plane_idx].pos_count = (uint16_t)plane_pos_cnt;
                plan->csd_planes[cur_plane_idx].slot_start = slot_start;
                plan->csd_planes[cur_plane_idx].slot_count = slot_cnt;
                plan->num_csd_planes++;
                row_planes_added++;
                rtl_t4_4slot_clocks += (slot_cnt > 0u) ? ((uint64_t)(slot_cnt + 3u) >> 2) : 1ULL;
            }
            crow->item_count = row_planes_added;
        }
        plan->banks[b].plane_count = plan->num_csd_planes - plan->banks[b].plane_start;
    }
    free(trit_buf);
    free(sorted_trit);
    free(pos_tmp);
    free(neg_tmp);

    size_t sp_planes = (plan->num_csd_planes > 0u) ? (size_t)plan->num_csd_planes : 1u;
    size_t ss_slots  = (plan->num_csd_slots > 0u)  ? (size_t)plan->num_csd_slots  : 1u;
    csd_plane *rp = (csd_plane *)realloc(plan->csd_planes, sp_planes * sizeof(csd_plane));
    if (rp) plan->csd_planes = rp;

    if (num_sp == 1u) {
        uint16_t *rs16 = (uint16_t *)realloc(plan->csd_slots_u16, ss_slots * sizeof(uint16_t));
        if (rs16) plan->csd_slots_u16 = rs16;
    } else {
        uint32_t total_rt = 0u;
        for (uint32_t b = 0u; b < num_banks; b++) {
            uint32_t m_b = plan->banks[b].num_rows;
            uint32_t rt_cnt = (m_b > 0u) ? ((m_b + MM_T4_ROW_TILE - 1u) / MM_T4_ROW_TILE) : 0u;
            plan->banks[b].rt_start = total_rt;
            plan->banks[b].rt_count = rt_cnt;
            total_rt += rt_cnt;
        }
        plan->t4_num_row_tiles = total_rt;

        size_t alloc_rt = (total_rt > 0u) ? (size_t)total_rt : 1u;
        size_t rt_sp_pairs = alloc_rt * (size_t)num_sp;
        size_t total_sp_cnts = (size_t)plan->num_csd_planes * (size_t)num_sp * 2u;
        size_t alloc_sp_cnts = (total_sp_cnts > 0u) ? total_sp_cnts : 1u;

        plan->t4_rt_row_start   = (uint32_t *)malloc(alloc_rt * sizeof(uint32_t));
        plan->t4_rt_row_count   = (uint32_t *)malloc(alloc_rt * sizeof(uint32_t));
        plan->t4_rt_plane_start = (uint32_t *)malloc(alloc_rt * sizeof(uint32_t));
        plan->t4_rt_plane_count = (uint32_t *)malloc(alloc_rt * sizeof(uint32_t));
        plan->t4_sp_counts      = (uint8_t *)malloc(alloc_sp_cnts * sizeof(uint8_t));
        plan->t4_rt_sp_cnt_off  = (uint32_t *)malloc(rt_sp_pairs * sizeof(uint32_t));
        plan->t4_rt_sp_slot_off = (uint32_t *)malloc(rt_sp_pairs * sizeof(uint32_t));
        uint16_t *perm_slots    = (uint16_t *)malloc(ss_slots * sizeof(uint16_t));
        uint32_t *plane_cur_off = (uint32_t *)malloc(sp_planes * sizeof(uint32_t));
        if (!plan->t4_rt_row_start || !plan->t4_rt_row_count ||
            !plan->t4_rt_plane_start || !plan->t4_rt_plane_count ||
            !plan->t4_sp_counts || !plan->t4_rt_sp_cnt_off || !plan->t4_rt_sp_slot_off ||
            !perm_slots || !plane_cur_off) {
            free(raw_sp_cnt);
            free(perm_slots);
            free(plane_cur_off);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t pi = 0u; pi < plan->num_csd_planes; pi++) {
            plane_cur_off[pi] = plan->csd_planes[pi].slot_start;
        }
        uint32_t out_cnt_pos = 0u;
        uint32_t out_slot_pos = 0u;
        uint32_t max_rt_planes = 0u;
        for (uint32_t b = 0u; b < num_banks; b++) {
            uint32_t m_b = plan->banks[b].num_rows;
            uint32_t gr_base = plan->banks[b].row_start;
            uint32_t rt0 = plan->banks[b].rt_start;
            uint32_t rt_cnt = plan->banks[b].rt_count;
            for (uint32_t lrt = 0u; lrt < rt_cnt; lrt++) {
                uint32_t grt = rt0 + lrt;
                uint32_t r0 = lrt * MM_T4_ROW_TILE;
                uint32_t rcnt = ((m_b - r0) < MM_T4_ROW_TILE) ? (m_b - r0) : MM_T4_ROW_TILE;
                const compiled_row *first_row = &plan->rows[gr_base + r0];
                const compiled_row *last_row  = &plan->rows[gr_base + r0 + rcnt - 1u];
                uint32_t p0 = first_row->item_start;
                uint32_t p_end = last_row->item_start + last_row->item_count;
                uint32_t p_cnt = p_end - p0;

                plan->t4_rt_row_start[grt]   = r0;
                plan->t4_rt_row_count[grt]   = rcnt;
                plan->t4_rt_plane_start[grt] = p0;
                plan->t4_rt_plane_count[grt] = p_cnt;
                if (p_cnt > max_rt_planes) max_rt_planes = p_cnt;

                for (uint32_t sp_id = 0u; sp_id < num_sp; sp_id++) {
                    plan->t4_rt_sp_cnt_off[(size_t)grt * num_sp + sp_id]  = out_cnt_pos;
                    plan->t4_rt_sp_slot_off[(size_t)grt * num_sp + sp_id] = out_slot_pos;
                    for (uint32_t lpi = 0u; lpi < p_cnt; lpi++) {
                        uint32_t gpi = p0 + lpi;
                        size_t cbase = ((size_t)gpi * num_sp + sp_id) * 2u;
                        uint8_t pcnt = raw_sp_cnt[cbase + 0u];
                        uint8_t ncnt = raw_sp_cnt[cbase + 1u];
                        plan->t4_sp_counts[out_cnt_pos++] = pcnt;
                        plan->t4_sp_counts[out_cnt_pos++] = ncnt;
                        uint32_t tot_c = (uint32_t)pcnt + (uint32_t)ncnt;
                        if (tot_c > 0u) {
                            memcpy(perm_slots + out_slot_pos,
                                   plan->csd_slots_u16 + plane_cur_off[gpi],
                                   (size_t)tot_c * sizeof(uint16_t));
                            plane_cur_off[gpi] += tot_c;
                            out_slot_pos += tot_c;
                        }
                    }
                }
            }
        }
        plan->t4_max_rt_planes = max_rt_planes;
        free(plan->csd_slots_u16);
        plan->csd_slots_u16 = perm_slots;
        free(raw_sp_cnt);
        free(plane_cur_off);
    }

    uint64_t packed_bytes;
    uint64_t struct_bytes = (uint64_t)sizeof(mm_bf16_plan)
        + (uint64_t)num_banks * sizeof(compiled_bank)
        + (uint64_t)(total_rows > 0u ? total_rows : 1u) * sizeof(compiled_row)
        + (uint64_t)sp_planes * sizeof(csd_plane)
        + (uint64_t)ss_slots * sizeof(uint16_t);
    if (num_sp == 1u) {
        packed_bytes = 32ULL
            + 8ULL * num_banks
            + 6ULL * total_rows
            + 6ULL * plan->num_csd_planes
            + 2ULL * plan->num_csd_slots;
    } else {
        uint64_t sp_cnt_bytes = 2ULL * (uint64_t)plan->num_csd_planes * (uint64_t)num_sp;
        uint64_t rt_cnt64 = (plan->t4_num_row_tiles > 0u) ? (uint64_t)plan->t4_num_row_tiles : 1ULL;
        packed_bytes = 32ULL
            + 8ULL * num_banks
            + 16ULL * rt_cnt64
            + 8ULL * rt_cnt64 * num_sp
            + 6ULL * total_rows
            + 2ULL * plan->num_csd_planes
            + sp_cnt_bytes
            + 2ULL * plan->num_csd_slots;
        struct_bytes += ((sp_cnt_bytes > 0ULL) ? sp_cnt_bytes : 1ULL) * sizeof(uint8_t)
            + 4ULL * rt_cnt64 * sizeof(uint32_t)
            + 2ULL * rt_cnt64 * (uint64_t)num_sp * sizeof(uint32_t);
    }

    plan->info.method = MM_BF16_SHARED_TERNARY_HORNER_T4;
    plan->info.num_banks = num_banks;
    plan->info.total_rows = total_rows;
    plan->info.columns = columns;
    plan->info.raw_weight_bytes = 2ULL * total_rows * columns;
    plan->info.packed_plan_bytes = packed_bytes;
    plan->info.allocated_struct_footprint_bytes = struct_bytes;
    plan->info.shared_table_or_dag_nodes = (uint64_t)nb4 * 36ULL;
    plan->info.reused_term_merges = reused_trit_merges;
    plan->info.total_nonzero_weights = total_nnz;
    plan->info.total_occupied_bins_or_planes = plan->num_csd_planes;
    plan->info.multi_member_groups = multi_col_slots;
    plan->info.singleton_terms = single_col_slots;
    plan->info.rtl_gap_shift_cycles = 0ULL;
    plan->info.rtl_exact_tile_clocks_per_drive = rtl_t4_4slot_clocks;
    return MM_OK;
}

MM_API int mm_bf16_plan_create_c11(
    uint32_t method,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    mm_bf16_plan **out_plan
) {
    if (!out_plan) {
        return MM_BAD_ARGUMENT;
    }
    *out_plan = NULL;
    if (num_banks == 0u || num_banks > (1u << 24) || !bank_rows ||
        columns == 0u || columns > (1u << 24) || !bank_weights ||
        method > MM_BF16_EXACT_PER_CELL_FAST) {
        return MM_BAD_ARGUMENT;
    }

    uint64_t total_rows64 = 0ULL;
    for (uint32_t b = 0u; b < num_banks; b++) {
        if (bank_rows[b] > (1u << 24)) return MM_BAD_ARGUMENT;
        if (!bank_weights[b] && bank_rows[b] > 0u) return MM_BAD_ARGUMENT;
        total_rows64 += (uint64_t)bank_rows[b];
        if (total_rows64 > (1ULL << 24)) return MM_BAD_ARGUMENT;
    }
    if (total_rows64 == 0ULL || total_rows64 > (1ULL << 24) ||
        columns == 0u || columns > (1u << 24) ||
        (total_rows64 * (uint64_t)columns) > (uint64_t)(UINT32_MAX / 8u)) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t total_rows = (uint32_t)total_rows64;

    mm_bf16_plan *plan = (mm_bf16_plan *)calloc(1, sizeof(mm_bf16_plan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->method = method;
    plan->num_banks = num_banks;
    plan->total_rows = total_rows;
    plan->columns = columns;
    plan->banks = (compiled_bank *)calloc(num_banks, sizeof(compiled_bank));
    plan->rows  = (compiled_row *)calloc(total_rows > 0u ? total_rows : 1u, sizeof(compiled_row));
    if (!plan->banks || !plan->rows) {
        mm_bf16_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    int st = MM_OK;
    if (method == MM_BF16_EXACT_PER_CELL ||
        method == MM_BF16_UCNN_TAPSON_128BIN) {
        st = compile_cells_plan(plan, num_banks, bank_rows, columns, bank_weights);
    } else if (method == MM_BF16_EXACT_PER_CELL_FAST) {
        st = compile_fast_mul_plan(plan, num_banks, bank_rows, columns, bank_weights);
    } else if (method == MM_BF16_ODD_GROUP_DAG) {
        st = compile_odd_group_dag_plan(plan, num_banks, bank_rows, columns, bank_weights);
    } else {
        st = compile_shared_ternary_horner_t4_plan(plan, num_banks, bank_rows, columns, bank_weights);
    }

    if (st != MM_OK) {
        mm_bf16_plan_destroy_c11(plan);
        return st;
    }

    /* Precompute exact min/max row bit-headroom across non-empty rows for lazy narrow/wide table build */
    uint32_t pad_bits = (method == MM_BF16_SHARED_TERNARY_HORNER_T4) ? 2u : 8u;
    uint32_t min_extra = UINT32_MAX;
    uint32_t max_extra = 0u;
    int any_nonempty = 0;
    for (uint32_t r = 0u; r < total_rows; r++) {
        if (plan->rows[r].item_count > 0u) {
            uint32_t extra = (uint32_t)plan->rows[r].max_rel_shift + (uint32_t)plan->rows[r].nnz_bits + pad_bits;
            if (!any_nonempty || extra < min_extra) min_extra = extra;
            if (!any_nonempty || extra > max_extra) max_extra = extra;
            any_nonempty = 1;
        }
    }
    plan->has_nonempty_row = any_nonempty;
    plan->min_nonempty_row_extra = any_nonempty ? min_extra : 0u;
    plan->max_nonempty_row_extra = any_nonempty ? max_extra : 0u;

    *out_plan = plan;
    return MM_OK;
}

MM_API void mm_bf16_plan_destroy_c11(mm_bf16_plan *plan) {
    if (!plan) return;
    free(plan->banks);
    free(plan->rows);
    free(plan->cells);
    free(plan->fast_groups);
    free(plan->fast_terms);
    free(plan->bins);
    free(plan->groups);
    free(plan->refs);
    free(plan->dag);
    free(plan->csd_planes);
    free(plan->csd_slots_u16);
    free(plan->t4_rt_row_start);
    free(plan->t4_rt_row_count);
    free(plan->t4_rt_plane_start);
    free(plan->t4_rt_plane_count);
    free(plan->t4_sp_counts);
    free(plan->t4_rt_sp_cnt_off);
    free(plan->t4_rt_sp_slot_off);
    free(plan);
}

MM_API int mm_bf16_plan_get_info_c11(const mm_bf16_plan *plan, mm_bf16_plan_info *out_info) {
    if (!plan || !out_info) return MM_BAD_ARGUMENT;
    *out_info = plan->info;
    return MM_OK;
}

/* 36-addition branchless 40-entry canonical positive 4-column ternary table builder (narrow int64_t) */
static void build_t4_shared_table_i64(const int64_t *x_i64, uint32_t columns, uint32_t nb4, int64_t *t4_out) {
    for (uint32_t b = 0u; b < nb4; b++) {
        uint32_t base_col = b * 4u;
        int64_t x0 = (base_col + 0u < columns) ? x_i64[base_col + 0u] : 0;
        int64_t x1 = (base_col + 1u < columns) ? x_i64[base_col + 1u] : 0;
        int64_t x2 = (base_col + 2u < columns) ? x_i64[base_col + 2u] : 0;
        int64_t x3 = (base_col + 3u < columns) ? x_i64[base_col + 3u] : 0;
        int64_t s01 = x0 + x1;
        int64_t d01 = x0 - x1;
        int64_t p01[9];
        p01[0] = -s01; p01[1] = -x1; p01[2] = d01;  p01[3] = -x0;
        p01[4] = 0;    p01[5] = x0;  p01[6] = -d01; p01[7] = x1; p01[8] = s01;
        int64_t p23_hi[4];
        p23_hi[0] = x2;
        p23_hi[1] = x3 - x2;
        p23_hi[2] = x3;
        p23_hi[3] = x2 + x3;
        int64_t * __restrict dst = t4_out + (size_t)b * MM_T4_POS_ENTRIES;
        dst[0] = p01[5];
        dst[1] = p01[6];
        dst[2] = p01[7];
        dst[3] = p01[8];
        for (uint32_t h = 0u; h < 4u; h++) {
            int64_t v23 = p23_hi[h];
            int64_t * __restrict rdst = dst + 4u + h * 9u;
            rdst[0] = p01[0] + v23;
            rdst[1] = p01[1] + v23;
            rdst[2] = p01[2] + v23;
            rdst[3] = p01[3] + v23;
            rdst[4] = v23;
            rdst[5] = p01[5] + v23;
            rdst[6] = p01[6] + v23;
            rdst[7] = p01[7] + v23;
            rdst[8] = p01[8] + v23;
        }
    }
}

/* Identical 36-addition 40-entry positive recurrence for wide Full576 T4 table (built lazily) */
static void build_t4_shared_table_big576(const big576 *x_big, uint32_t columns, uint32_t nb4, big576 *t4_out) {
    big576 z;
    big576_zero(&z);
    for (uint32_t b = 0u; b < nb4; b++) {
        uint32_t base_col = b * 4u;
        big576 x0 = (base_col + 0u < columns) ? x_big[base_col + 0u] : z;
        big576 x1 = (base_col + 1u < columns) ? x_big[base_col + 1u] : z;
        big576 x2 = (base_col + 2u < columns) ? x_big[base_col + 2u] : z;
        big576 x3 = (base_col + 3u < columns) ? x_big[base_col + 3u] : z;
        big576 p01[9], p23_hi[4];

        p01[4] = z;
        p01[5] = x0;
        p01[3] = big576_neg_copy(&x0);
        p01[7] = x1;
        p01[1] = big576_neg_copy(&x1);
        big576_sum2(&p01[8], &x0, &x1,  1);
        p01[0] = big576_neg_copy(&p01[8]);
        big576_sum2(&p01[2], &x0, &x1, -1);
        p01[6] = big576_neg_copy(&p01[2]);

        p23_hi[0] = x2;
        big576_sum2(&p23_hi[1], &x3, &x2, -1);
        p23_hi[2] = x3;
        big576_sum2(&p23_hi[3], &x2, &x3,  1);

        big576 *dst = t4_out + (size_t)b * MM_T4_POS_ENTRIES;
        dst[0] = p01[5];
        dst[1] = p01[6];
        dst[2] = p01[7];
        dst[3] = p01[8];
        for (uint32_t h = 0u; h < 4u; h++) {
            const big576 *v23 = &p23_hi[h];
            big576 *rdst = dst + 4u + h * 9u;
            for (uint32_t c01 = 0u; c01 < 9u; c01++) {
                if (c01 == 4u) {
                    rdst[4] = *v23;
                } else {
                    big576_sum2(&rdst[c01], &p01[c01], v23, 1);
                }
            }
        }
    }
}

MM_API int mm_bf16_source_prepare_c11(
    const mm_bf16_plan *plan,
    const uint16_t *input_words,
    mm_bf16_source **out_source,
    mm_bf16_counters *counters
) {
    if (!plan || !input_words || !out_source) return MM_BAD_ARGUMENT;
    *out_source = NULL;

    uint32_t N = plan->columns;
    uint32_t D = plan->num_dag;

    mm_bf16_source *src = (mm_bf16_source *)calloc(1, sizeof(mm_bf16_source));
    if (!src) return MM_ALLOCATION_FAILED;
    src->columns = N;
    src->num_dag = D;
    src->x_signed_odd = (int16_t *)malloc((size_t)N * sizeof(int16_t));
    src->x_shift_u133 = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    if (!src->x_signed_odd || !src->x_shift_u133) {
        mm_bf16_source_destroy_c11(src);
        return MM_ALLOCATION_FAILED;
    }

    uint16_t s_min = 0xFFFFu;
    uint32_t s_max_top = 0u;
    uint64_t nz_count = 0u;

    for (uint32_t j = 0u; j < N; j++) {
        int32_t sgn; uint8_t odd; uint16_t sh;
        int st = bf16_decode(input_words[j], &sgn, &odd, &sh);
        if (st != MM_OK) {
            mm_bf16_source_destroy_c11(src);
            return st;
        }
        src->x_signed_odd[j] = (int16_t)(sgn * (int32_t)odd);
        src->x_shift_u133[j] = sh;
        if (sgn != 0) {
            nz_count++;
            if (sh < s_min) s_min = sh;
            uint32_t top = (uint32_t)sh + mm_bitlen64((uint64_t)odd);
            if (top > s_max_top) s_max_top = top;
        }
    }

    if (nz_count == 0u) {
        src->all_zero = 1;
        src->s_min = 0u;
        src->input_mag_bits = 0u;
        src->fast_source_valid = 1;
        if (counters) {
            counters->input_words_decoded += N;
            counters->input_nonzero_words += 0u;
        }
        *out_source = src;
        return MM_OK;
    }

    src->s_min = s_min;
    src->input_mag_bits = s_max_top - (uint32_t)s_min;
    src->fast_source_valid = (src->input_mag_bits <= 59u) ? 1 : 0;

    if (plan->method == MM_BF16_EXACT_PER_CELL || !plan->has_nonempty_row) {
        if (counters) {
            counters->input_words_decoded += N;
            counters->input_nonzero_words += nz_count;
        }
        *out_source = src;
        return MM_OK;
    }

    uint32_t nb4 = (N + 3u) / 4u;
    src->num_blocks4 = nb4;
    uint64_t pre_adds = 0u;
    uint64_t tbl_bytes = 0u;

    /* Lazy narrow vs wide construction: build ONLY lanes actually referenced by >= 1 row on this drive */
    int needs_narrow = src->fast_source_valid && ((src->input_mag_bits + plan->min_nonempty_row_extra) <= 126u);
    int needs_wide   = (!src->fast_source_valid) || ((src->input_mag_bits + plan->max_nonempty_row_extra) > 126u);

    if (needs_narrow) {
        src->x_i64 = (int64_t *)malloc((size_t)N * sizeof(int64_t));
        if (!src->x_i64) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
        for (uint32_t j = 0u; j < N; j++) {
            int16_t so = src->x_signed_odd[j];
            if (so == 0) {
                src->x_i64[j] = 0;
            } else {
                uint64_t odd = (uint64_t)((so < 0) ? -so : so);
                int64_t mag = (int64_t)(odd << (src->x_shift_u133[j] - s_min));
                src->x_i64[j] = (so < 0) ? -mag : mag;
            }
        }
        if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4) {
            src->t4_i64 = (int64_t *)malloc((size_t)nb4 * MM_T4_POS_ENTRIES * sizeof(int64_t));
            if (!src->t4_i64) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
            build_t4_shared_table_i64(src->x_i64, N, nb4, src->t4_i64);
            pre_adds += (uint64_t)nb4 * 36ULL;
            tbl_bytes += (uint64_t)nb4 * (uint64_t)MM_T4_POS_ENTRIES * sizeof(int64_t);
        } else if (plan->method == MM_BF16_ODD_GROUP_DAG && D > 0u) {
            src->dag_i64 = (int64_t *)malloc((size_t)D * sizeof(int64_t));
            if (!src->dag_i64) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
            for (uint32_t d = 0u; d < D; d++) {
                const dag_node *dn = &plan->dag[d];
                int64_t pval = (dn->parent_ref < N) ? src->x_i64[dn->parent_ref]
                                                    : src->dag_i64[dn->parent_ref - N];
                int64_t cval = src->x_i64[dn->col_idx];
                src->dag_i64[d] = (dn->col_sign > 0) ? (pval + cval) : (pval - cval);
            }
            pre_adds += D;
            tbl_bytes += (uint64_t)D * sizeof(int64_t);
        }
    }

    if (needs_wide && plan->method != MM_BF16_EXACT_PER_CELL_FAST) {
        src->x_big = (big576 *)malloc((size_t)N * sizeof(big576));
        if (!src->x_big) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
        for (uint32_t j = 0u; j < N; j++) {
            int16_t so = src->x_signed_odd[j];
            if (so == 0) {
                big576_zero(&src->x_big[j]);
            } else {
                big576 base;
                int32_t sgn = (so < 0) ? -1 : 1;
                uint64_t odd = (uint64_t)((so < 0) ? -so : so);
                big576_from_u64(&base, odd, sgn);
                big576_shl(&src->x_big[j], &base, (uint32_t)(src->x_shift_u133[j] - s_min));
            }
        }
        if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4) {
            src->t4_big = (big576 *)calloc((size_t)nb4 * MM_T4_POS_ENTRIES, sizeof(big576));
            if (!src->t4_big) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
            build_t4_shared_table_big576(src->x_big, N, nb4, src->t4_big);
            pre_adds += (uint64_t)nb4 * 36ULL;
            tbl_bytes += (uint64_t)nb4 * (uint64_t)MM_T4_POS_ENTRIES * sizeof(big576);
        } else if (plan->method == MM_BF16_ODD_GROUP_DAG && D > 0u) {
            src->dag_big = (big576 *)malloc((size_t)D * sizeof(big576));
            if (!src->dag_big) { mm_bf16_source_destroy_c11(src); return MM_ALLOCATION_FAILED; }
            for (uint32_t d = 0u; d < D; d++) {
                const dag_node *dn = &plan->dag[d];
                const big576 *pval = (dn->parent_ref < N) ? &src->x_big[dn->parent_ref]
                                                          : &src->dag_big[dn->parent_ref - N];
                src->dag_big[d] = *pval;
                big576_add_signed(&src->dag_big[d], &src->x_big[dn->col_idx], (int32_t)dn->col_sign);
            }
            pre_adds += D;
            tbl_bytes += (uint64_t)D * sizeof(big576);
        }
    }

    if (counters) {
        counters->input_words_decoded += N;
        counters->input_nonzero_words += nz_count;
        counters->shared_precompute_additions += pre_adds;
        if (tbl_bytes > counters->shared_table_allocated_bytes) {
            counters->shared_table_allocated_bytes = tbl_bytes;
        }
    }
    *out_source = src;
    return MM_OK;
}

MM_API void mm_bf16_source_destroy_c11(mm_bf16_source *source) {
    if (!source) return;
    free(source->x_signed_odd);
    free(source->x_shift_u133);
    free(source->x_i64);
    free(source->dag_i64);
    free(source->t4_i64);
    free(source->x_big);
    free(source->dag_big);
    free(source->t4_big);
    free(source);
}

MM_API int mm_bf16_execute_bank_c11(
    const mm_bf16_plan *plan,
    uint32_t bank_index,
    const mm_bf16_source *source,
    uint64_t *out_magnitudes,
    int32_t *out_signs,
    uint16_t *out_bf16,
    mm_bf16_counters *counters
) {
    if (!plan || !source || bank_index >= plan->num_banks || source->columns != plan->columns) {
        return MM_BAD_ARGUMENT;
    }

    const compiled_bank *bank = &plan->banks[bank_index];
    uint32_t M = bank->num_rows;
    uint32_t N = plan->columns;

    if (source->all_zero) {
        if (out_magnitudes) memset(out_magnitudes, 0, (size_t)M * MM_BF16_OUT_LIMBS * sizeof(uint64_t));
        if (out_signs)      memset(out_signs, 0, (size_t)M * sizeof(int32_t));
        if (out_bf16)       memset(out_bf16, 0, (size_t)M * sizeof(uint16_t));
        return MM_OK;
    }

    uint64_t c_grp_adds = 0u, c_tbl_reads = 0u, c_sng_reads = 0u;
    uint64_t c_align_sh = 0u, c_bin_acc = 0u, c_fold_adds = 0u;
    uint64_t c_gap_sh = 0u, c_fin_sh = 0u, c_muls = 0u;
    uint64_t c_f64 = 0u, c_f128 = 0u, c_f576 = 0u;
    uint64_t peak_acc_bytes = 0u;
    uint64_t arch_state_bytes = 0u;
    int count_ops = (counters != NULL) ? 1 : 0;

    big576 *bucket_big = NULL;
    if (plan->method == MM_BF16_UCNN_TAPSON_128BIN) {
        if (source->x_big != NULL) {
            bucket_big = (big576 *)malloc(128u * sizeof(big576));
            if (!bucket_big) return MM_ALLOCATION_FAILED;
        }
        arch_state_bytes = 128ULL * 72ULL; /* 9,216 B architectural 128-bin wide store */
    } else if (plan->method == MM_BF16_EXACT_PER_CELL || plan->method == MM_BF16_EXACT_PER_CELL_FAST) {
        arch_state_bytes = 72ULL; /* 9 x 64b single wide accumulator */
    } else if (plan->method == MM_BF16_ODD_GROUP_DAG) {
        arch_state_bytes = 4ULL * 72ULL; /* group_acc + bin_acc + running_prefix + running_fold */
    } else {
        arch_state_bytes = 2ULL * 72ULL; /* psum + acc (144 B in Full576, 32 B in Fast128, 16 B in Fast64) */
    }

    /* L2 row-tiled sub-panel plane accumulation when t4_num_subpanels > 1 */
    int64_t  *t4_sp_plane_i64  = NULL;
    int128_s *t4_sp_plane_i128 = NULL;
    big576   *t4_sp_plane_big  = NULL;
    uint8_t  *t4_sp_plane_wide = NULL;
    int       t4_bank_all_i64  = 0;
    uint32_t  t4_cur_rt        = UINT32_MAX;
    uint32_t  t4_cur_rt_p0     = 0u;
    if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4 &&
        plan->t4_num_subpanels > 1u &&
        plan->t4_max_rt_planes > 0u &&
        bank->plane_count > 0u) {
        uint32_t max_rtp = plan->t4_max_rt_planes;
        t4_bank_all_i64 = source->fast_source_valid &&
                          ((source->input_mag_bits + mm_ceil_log2_u32(N + 4u)) <= 62u) &&
                          ((source->input_mag_bits + plan->max_nonempty_row_extra) <= 126u);
        if (t4_bank_all_i64) {
            t4_sp_plane_i64 = (int64_t *)malloc((size_t)max_rtp * sizeof(int64_t));
            if (!t4_sp_plane_i64) { free(bucket_big); return MM_ALLOCATION_FAILED; }
        } else {
            t4_sp_plane_wide = (uint8_t *)malloc((size_t)max_rtp * sizeof(uint8_t));
            if (!t4_sp_plane_wide) { free(bucket_big); return MM_ALLOCATION_FAILED; }
            if (source->t4_i64) {
                t4_sp_plane_i128 = (int128_s *)malloc((size_t)max_rtp * sizeof(int128_s));
                if (!t4_sp_plane_i128) { free(t4_sp_plane_wide); free(bucket_big); return MM_ALLOCATION_FAILED; }
            }
            if (source->t4_big) {
                t4_sp_plane_big = (big576 *)malloc((size_t)max_rtp * sizeof(big576));
                if (!t4_sp_plane_big) {
                    free(t4_sp_plane_i128); free(t4_sp_plane_wide); free(bucket_big);
                    return MM_ALLOCATION_FAILED;
                }
            }
        }
    }

    int need_full_limbs = (out_magnitudes != NULL || out_signs != NULL) ? 1 : 0;
    big576 final_exact;
    big576_zero(&final_exact);

    for (uint32_t r = 0u; r < M; r++) {
        const compiled_row *crow = &plan->rows[bank->row_start + r];
        uint16_t row_bf16 = 0x0000u;
        int direct_rounded = 0;

        if (plan->method != MM_BF16_EXACT_PER_CELL && crow->item_count == 0u && !need_full_limbs) {
            if (out_bf16) out_bf16[r] = 0x0000u;
            continue;
        }
        if (need_full_limbs || plan->method == MM_BF16_EXACT_PER_CELL || crow->item_count == 0u) {
            big576_zero(&final_exact);
        }

        if (plan->method == MM_BF16_EXACT_PER_CELL) {
            c_f576++;
            if (peak_acc_bytes < 72u) peak_acc_bytes = 72u;
            uint64_t tc[MM_BF16_OUT_LIMBS];
            memset(tc, 0, sizeof(tc));
            const per_cell_term * __restrict cells = plan->cells + crow->item_start;
            uint32_t cnt = crow->item_count;
            const int16_t  * __restrict xo = source->x_signed_odd;
            const uint16_t * __restrict xs = source->x_shift_u133;

            for (uint32_t k = 0u; k < cnt; k++) {
                uint32_t col = cells[k].col;
                int32_t x_so = (int32_t)xo[col];
                if (x_so == 0) continue;
                c_sng_reads++;
                int32_t prod = (int32_t)cells[k].signed_odd * x_so;
                c_muls++;
                uint32_t sh = (uint32_t)cells[k].shift_u133 + (uint32_t)xs[col];
                if (sh > 0u) c_align_sh++;
                int32_t sgn = (prod < 0) ? -1 : 1;
                uint64_t mag = (uint64_t)((prod < 0) ? -prod : prod);
                tc576_add_shifted_signed(tc, mag, sgn, sh);
                c_bin_acc++;
            }
            tc576_to_big576(tc, &final_exact);

        } else if (plan->method == MM_BF16_EXACT_PER_CELL_FAST && crow->item_count > 0u) {
            uint32_t req_bits = source->input_mag_bits
                              + (uint32_t)crow->max_rel_shift
                              + (uint32_t)crow->nnz_bits + 8u;
            uint32_t total_scale_shift = (uint32_t)crow->e_min + (uint32_t)source->s_min;
            const fast_mul_exp_group * __restrict grps = plan->fast_groups + crow->item_start;
            uint32_t g_cnt = crow->item_count;

            if (source->fast_source_valid && req_bits <= 62u) {
                c_f64++;
                if (peak_acc_bytes < sizeof(int64_t)) peak_acc_bytes = sizeof(int64_t);
                int64_t acc = 0;
                const int64_t * __restrict xi = source->x_i64;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    const fast_mul_exp_group *grp = &grps[gi];
                    const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                    uint32_t tc_cnt = grp->term_count;
                    uint32_t base_col = (uint32_t)grp->col_hi << 16;
                    for (uint32_t k = 0u; k < tc_cnt; k++) {
                        acc += (int64_t)terms[k].signed_odd * xi[base_col | terms[k].local_col];
                    }
                    if (count_ops) {
                        c_sng_reads += tc_cnt;
                        c_muls += tc_cnt;
                        c_bin_acc += tc_cnt;
                    }
                    if (grp->shift_to_next > 0u) {
                        acc = (int64_t)((uint64_t)acc << grp->shift_to_next);
                        if (count_ops) c_align_sh++;
                    }
                }
                if (acc != 0 && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = (acc == 0)
                        ? 0x0000u
                        : round_scaled_u64_to_bf16(mm_abs_i64(acc), (acc < 0) ? -1 : 1, total_scale_shift);
                    direct_rounded = 1;
                } else {
                    big576_zero(&final_exact);
                    if (acc != 0) {
                        big576 base;
                        big576_from_u64(&base, mm_abs_i64(acc), (acc < 0) ? -1 : 1);
                        big576_shl(&final_exact, &base, total_scale_shift);
                    }
                }
            } else if (source->fast_source_valid && req_bits <= 126u) {
                c_f128++;
                if (peak_acc_bytes < sizeof(int128_s)) peak_acc_bytes = sizeof(int128_s);
                int128_s acc = i128_zero();
                const int64_t * __restrict xi = source->x_i64;
                int group_i64 = ((source->input_mag_bits + (uint32_t)crow->nnz_bits + 8u) <= 62u) ? 1 : 0;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    const fast_mul_exp_group *grp = &grps[gi];
                    const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                    uint32_t tc_cnt = grp->term_count;
                    uint32_t base_col = (uint32_t)grp->col_hi << 16;
                    if (group_i64) {
                        int64_t gsum = 0;
                        for (uint32_t k = 0u; k < tc_cnt; k++) {
                            gsum += (int64_t)terms[k].signed_odd * xi[base_col | terms[k].local_col];
                        }
                        acc = i128_add(acc, i128_from_i64(gsum));
                    } else {
                        for (uint32_t k = 0u; k < tc_cnt; k++) {
                            mm_i128 p128 = mm_i128_mul_i64(
                                xi[base_col | terms[k].local_col], (int64_t)terms[k].signed_odd
                            );
                            uint64_t prod_lo = 0ULL, prod_hi = 0ULL;
                            mm_i128_tc_limbs(p128, &prod_lo, &prod_hi);
                            int128_s tv;
                            tv.lo = prod_lo;
                            tv.hi = (int64_t)prod_hi;
                            acc = i128_add(acc, tv);
                        }
                    }
                    if (count_ops) {
                        c_sng_reads += tc_cnt;
                        c_muls += tc_cnt;
                        c_bin_acc += tc_cnt;
                    }
                    if (grp->shift_to_next > 0u) {
                        acc = i128_shl_lt128_branchless(acc, grp->shift_to_next);
                        if (count_ops) c_align_sh++;
                    }
                }
                if ((acc.lo != 0u || acc.hi != 0) && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = round_scaled_i128_to_bf16(acc, total_scale_shift);
                    direct_rounded = 1;
                } else {
                    big576_from_i128_shifted(&final_exact, acc, total_scale_shift);
                }
            } else {
                c_f576++;
                if (peak_acc_bytes < 72u) peak_acc_bytes = 72u;
                big576_zero(&final_exact);
                uint64_t tc[MM_BF16_OUT_LIMBS];
                memset(tc, 0, sizeof(tc));
                const int16_t  * __restrict xo = source->x_signed_odd;
                const uint16_t * __restrict xs = source->x_shift_u133;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    const fast_mul_exp_group *grp = &grps[gi];
                    const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                    uint32_t tc_cnt = grp->term_count;
                    uint32_t base_col = (uint32_t)grp->col_hi << 16;
                    uint32_t w_sh = (uint32_t)grp->shift_u133;
                    for (uint32_t k = 0u; k < tc_cnt; k++) {
                        uint32_t col = base_col | terms[k].local_col;
                        int32_t x_so = (int32_t)xo[col];
                        if (x_so == 0) continue;
                        c_sng_reads++;
                        int32_t prod = (int32_t)terms[k].signed_odd * x_so;
                        c_muls++;
                        uint32_t sh = w_sh + (uint32_t)xs[col];
                        if (sh > 0u) c_align_sh++;
                        int32_t sgn = (prod < 0) ? -1 : 1;
                        uint64_t mag = (uint64_t)((prod < 0) ? -prod : prod);
                        tc576_add_shifted_signed(tc, mag, sgn, sh);
                        c_bin_acc++;
                    }
                }
                tc576_to_big576(tc, &final_exact);
            }

        } else if (plan->method == MM_BF16_UCNN_TAPSON_128BIN && crow->item_count > 0u) {
            uint32_t req_bits = source->input_mag_bits
                              + (uint32_t)crow->max_rel_shift
                              + (uint32_t)crow->nnz_bits + 8u;
            uint32_t total_scale_shift = (uint32_t)crow->e_min + (uint32_t)source->s_min;
            const per_cell_term * __restrict cells = plan->cells + crow->item_start;
            uint32_t cnt = crow->item_count;

            if (source->fast_source_valid && req_bits <= 62u) {
                c_f64++;
                if (peak_acc_bytes < 128ULL * sizeof(int64_t)) peak_acc_bytes = 128ULL * sizeof(int64_t);
                int64_t buckets[128];
                memset(buckets, 0, sizeof(buckets));
                const int64_t * __restrict xi = source->x_i64;
                if (!count_ops) {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        uint64_t is_neg = (uint64_t)((uint16_t)cells[k].signed_odd >> 15);
                        uint64_t neg_mask = 0ULL - is_neg;
                        uint64_t ux = (uint64_t)xi[cells[k].col] << cells[k].rel_shift;
                        ux = (ux ^ neg_mask) - neg_mask;
                        buckets[cells[k].bin_idx] += (int64_t)ux;
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        int64_t xv = xi[cells[k].col];
                        c_sng_reads++;
                        if (cells[k].signed_odd < 0) xv = -xv;
                        if (cells[k].rel_shift > 0u) {
                            xv = (int64_t)((uint64_t)xv << cells[k].rel_shift);
                            c_align_sh++;
                        }
                        buckets[cells[k].bin_idx] += xv;
                        c_bin_acc++;
                    }
                }
                int64_t suffix = buckets[127];
                int64_t half_total = 0;
                for (int b = 127; b >= 1; b--) {
                    half_total += suffix;
                    suffix += buckets[b - 1];
                }
                c_fold_adds += 255u;
                c_gap_sh += 1u;
                int64_t row_unscaled = suffix + (int64_t)((uint64_t)half_total << 1);
                if (row_unscaled != 0 && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = (row_unscaled == 0)
                        ? 0x0000u
                        : round_scaled_u64_to_bf16(mm_abs_i64(row_unscaled), (row_unscaled < 0) ? -1 : 1, total_scale_shift);
                    direct_rounded = 1;
                } else if (row_unscaled != 0) {
                    big576 base;
                    big576_from_u64(&base, mm_abs_i64(row_unscaled), (row_unscaled < 0) ? -1 : 1);
                    big576_shl(&final_exact, &base, total_scale_shift);
                }
            } else if (source->fast_source_valid && req_bits <= 126u) {
                c_f128++;
                if (peak_acc_bytes < 128ULL * sizeof(int128_s)) peak_acc_bytes = 128ULL * sizeof(int128_s);
                int128_s buckets[128];
                memset(buckets, 0, sizeof(buckets));
                const int64_t * __restrict xi = source->x_i64;
                if (!count_ops) {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        uint64_t is_neg = (uint64_t)((uint16_t)cells[k].signed_odd >> 15);
                        uint64_t neg_mask = 0ULL - is_neg;
                        uint64_t ux = (uint64_t)xi[cells[k].col];
                        ux = (ux ^ neg_mask) - neg_mask;
                        int128_s tv;
                        tv.lo = ux;
                        tv.hi = (int64_t)(0ULL - (ux >> 63));
                        tv = i128_shl_lt128_branchless(tv, cells[k].rel_shift);
                        buckets[cells[k].bin_idx] = i128_add(buckets[cells[k].bin_idx], tv);
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        int64_t xv = xi[cells[k].col];
                        c_sng_reads++;
                        if (cells[k].signed_odd < 0) xv = -xv;
                        int128_s tv = i128_from_i64(xv);
                        if (cells[k].rel_shift > 0u) {
                            tv = i128_shl(tv, cells[k].rel_shift);
                            c_align_sh++;
                        }
                        buckets[cells[k].bin_idx] = i128_add(buckets[cells[k].bin_idx], tv);
                        c_bin_acc++;
                    }
                }
                int128_s suffix = buckets[127];
                int128_s half_total = i128_zero();
                for (int b = 127; b >= 1; b--) {
                    half_total = i128_add(half_total, suffix);
                    suffix = i128_add(suffix, buckets[b - 1]);
                }
                c_fold_adds += 255u;
                c_gap_sh += 1u;
                int128_s row_unscaled = i128_add(suffix, i128_shl(half_total, 1u));
                if ((row_unscaled.lo != 0u || row_unscaled.hi != 0) && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = round_scaled_i128_to_bf16(row_unscaled, total_scale_shift);
                    direct_rounded = 1;
                } else {
                    big576_from_i128_shifted(&final_exact, row_unscaled, total_scale_shift);
                }
            } else {
                c_f576++;
                big576_zero(&final_exact);
                if (peak_acc_bytes < 128ULL * 72ULL) peak_acc_bytes = 128ULL * 72ULL;
                memset(bucket_big, 0, 128u * sizeof(big576));
                for (uint32_t k = 0u; k < cnt; k++) {
                    const big576 *xv = &source->x_big[cells[k].col];
                    c_sng_reads++;
                    big576 shifted;
                    if (cells[k].rel_shift > 0u) {
                        big576_shl(&shifted, xv, cells[k].rel_shift);
                        c_align_sh++;
                    } else {
                        shifted = *xv;
                    }
                    big576_add_signed(&bucket_big[cells[k].bin_idx], &shifted, (cells[k].signed_odd < 0) ? -1 : 1);
                    c_bin_acc++;
                }
                big576 suffix = bucket_big[127];
                big576 half_total;
                big576_zero(&half_total);
                for (int b = 127; b >= 1; b--) {
                    big576_add_signed(&half_total, &suffix, 1);
                    big576_add_signed(&suffix, &bucket_big[b - 1], 1);
                }
                c_fold_adds += 255u;
                c_gap_sh += 1u;
                big576 twice_half;
                big576_shl(&twice_half, &half_total, 1u);
                big576_add_signed(&suffix, &twice_half, 1);
                big576_shl(&final_exact, &suffix, total_scale_shift);
                if (total_scale_shift > 0u && final_exact.sign != 0) c_fin_sh++;
            }

        } else if (plan->method == MM_BF16_ODD_GROUP_DAG && crow->item_count > 0u) {
            uint32_t req_bits = source->input_mag_bits
                              + (uint32_t)crow->max_rel_shift
                              + (uint32_t)crow->nnz_bits + 8u;
            uint32_t total_scale_shift = (uint32_t)crow->e_min + (uint32_t)source->s_min;

            if (source->fast_source_valid && req_bits <= 62u) {
                c_f64++;
                if (peak_acc_bytes < 32u) peak_acc_bytes = 32u;
                int64_t suffix = 0;
                int64_t half_total = 0;
                for (uint32_t bi = 0u; bi < crow->item_count; bi++) {
                    const row_bin *bin = &plan->bins[crow->item_start + bi];
                    int64_t current_bin = 0;
                    for (uint32_t gi = 0u; gi < bin->group_count; gi++) {
                        const shift_group *grp = &plan->groups[bin->group_start + gi];
                        const signed_ref *refs = &plan->refs[grp->ref_start];
                        int64_t gsum = 0;
                        for (uint32_t k = 0u; k < grp->ref_count; k++) {
                            uint32_t idx = refs[k].ref_idx;
                            int64_t v = (idx < N) ? source->x_i64[idx] : source->dag_i64[idx - N];
                            if (idx < N) c_sng_reads++; else c_tbl_reads++;
                            gsum += (refs[k].sign > 0) ? v : -v;
                        }
                        if (grp->ref_count > 1u) c_grp_adds += (grp->ref_count - 1u);
                        if (grp->rel_shift > 0u) {
                            gsum = (int64_t)((uint64_t)gsum << grp->rel_shift);
                            c_align_sh++;
                        }
                        current_bin += gsum;
                        if (gi > 0u) c_bin_acc++;
                    }
                    suffix += current_bin;
                    c_fold_adds++;
                    uint8_t d = bin->half_gap;
                    if (d == 1u) {
                        half_total += suffix;
                        c_fold_adds++;
                    } else if (d > 1u) {
                        for (uint32_t b = 0u; b < 7u; b++) {
                            if ((d >> b) & 1u) {
                                int64_t term = (b == 0u) ? suffix : (int64_t)((uint64_t)suffix << b);
                                if (b > 0u) c_gap_sh++;
                                half_total += term;
                                c_fold_adds++;
                            }
                        }
                    }
                }
                int64_t row_unscaled = suffix + (int64_t)((uint64_t)half_total << 1);
                if (half_total != 0) { c_gap_sh++; c_fold_adds++; }
                if (row_unscaled != 0 && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = (row_unscaled == 0)
                        ? 0x0000u
                        : round_scaled_u64_to_bf16(mm_abs_i64(row_unscaled), (row_unscaled < 0) ? -1 : 1, total_scale_shift);
                    direct_rounded = 1;
                } else if (row_unscaled != 0) {
                    big576 base;
                    big576_from_u64(&base, mm_abs_i64(row_unscaled), (row_unscaled < 0) ? -1 : 1);
                    big576_shl(&final_exact, &base, total_scale_shift);
                }
            } else if (source->fast_source_valid && req_bits <= 126u) {
                c_f128++;
                if (peak_acc_bytes < 64u) peak_acc_bytes = 64u;
                int128_s suffix = i128_zero();
                int128_s half_total = i128_zero();
                for (uint32_t bi = 0u; bi < crow->item_count; bi++) {
                    const row_bin *bin = &plan->bins[crow->item_start + bi];
                    int128_s current_bin = i128_zero();
                    for (uint32_t gi = 0u; gi < bin->group_count; gi++) {
                        const shift_group *grp = &plan->groups[bin->group_start + gi];
                        const signed_ref *refs = &plan->refs[grp->ref_start];
                        int128_s gsum = i128_zero();
                        for (uint32_t k = 0u; k < grp->ref_count; k++) {
                            uint32_t idx = refs[k].ref_idx;
                            int64_t v = (idx < N) ? source->x_i64[idx] : source->dag_i64[idx - N];
                            if (idx < N) c_sng_reads++; else c_tbl_reads++;
                            gsum = i128_add(gsum, i128_from_i64((refs[k].sign > 0) ? v : -v));
                        }
                        if (grp->ref_count > 1u) c_grp_adds += (grp->ref_count - 1u);
                        if (grp->rel_shift > 0u) {
                            gsum = i128_shl(gsum, grp->rel_shift);
                            c_align_sh++;
                        }
                        current_bin = i128_add(current_bin, gsum);
                        if (gi > 0u) c_bin_acc++;
                    }
                    suffix = i128_add(suffix, current_bin);
                    c_fold_adds++;
                    uint8_t d = bin->half_gap;
                    if (d == 1u) {
                        half_total = i128_add(half_total, suffix);
                        c_fold_adds++;
                    } else if (d > 1u) {
                        for (uint32_t b = 0u; b < 7u; b++) {
                            if ((d >> b) & 1u) {
                                int128_s term = (b == 0u) ? suffix : i128_shl(suffix, b);
                                if (b > 0u) c_gap_sh++;
                                half_total = i128_add(half_total, term);
                                c_fold_adds++;
                            }
                        }
                    }
                }
                int128_s row_unscaled = i128_add(suffix, i128_shl(half_total, 1u));
                if (half_total.lo != 0u || half_total.hi != 0) { c_gap_sh++; c_fold_adds++; }
                if ((row_unscaled.lo != 0u || row_unscaled.hi != 0) && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = round_scaled_i128_to_bf16(row_unscaled, total_scale_shift);
                    direct_rounded = 1;
                } else {
                    big576_from_i128_shifted(&final_exact, row_unscaled, total_scale_shift);
                }
            } else {
                c_f576++;
                big576_zero(&final_exact);
                if (peak_acc_bytes < 4ULL * 72ULL) peak_acc_bytes = 4ULL * 72ULL;
                big576 suffix, half_total;
                big576_zero(&suffix);
                big576_zero(&half_total);
                for (uint32_t bi = 0u; bi < crow->item_count; bi++) {
                    const row_bin *bin = &plan->bins[crow->item_start + bi];
                    big576 current_bin;
                    big576_zero(&current_bin);
                    for (uint32_t gi = 0u; gi < bin->group_count; gi++) {
                        const shift_group *grp = &plan->groups[bin->group_start + gi];
                        const signed_ref *refs = &plan->refs[grp->ref_start];
                        big576 gsum;
                        big576_zero(&gsum);
                        for (uint32_t k = 0u; k < grp->ref_count; k++) {
                            uint32_t idx = refs[k].ref_idx;
                            const big576 *v = (idx < N) ? &source->x_big[idx] : &source->dag_big[idx - N];
                            if (idx < N) c_sng_reads++; else c_tbl_reads++;
                            big576_add_signed(&gsum, v, (int32_t)refs[k].sign);
                        }
                        if (grp->ref_count > 1u) c_grp_adds += (grp->ref_count - 1u);
                        big576 shifted;
                        if (grp->rel_shift > 0u) {
                            big576_shl(&shifted, &gsum, grp->rel_shift);
                            c_align_sh++;
                        } else {
                            shifted = gsum;
                        }
                        big576_add_signed(&current_bin, &shifted, 1);
                        if (gi > 0u) c_bin_acc++;
                    }
                    big576_add_signed(&suffix, &current_bin, 1);
                    c_fold_adds++;
                    uint8_t d = bin->half_gap;
                    if (d == 1u) {
                        big576_add_signed(&half_total, &suffix, 1);
                        c_fold_adds++;
                    } else if (d > 1u) {
                        for (uint32_t b = 0u; b < 7u; b++) {
                            if ((d >> b) & 1u) {
                                big576 term;
                                if (b == 0u) term = suffix;
                                else { big576_shl(&term, &suffix, b); c_gap_sh++; }
                                big576_add_signed(&half_total, &term, 1);
                                c_fold_adds++;
                            }
                        }
                    }
                }
                big576 twice_half;
                big576_shl(&twice_half, &half_total, 1u);
                if (half_total.sign != 0) { c_gap_sh++; c_fold_adds++; }
                big576_add_signed(&suffix, &twice_half, 1);
                big576_shl(&final_exact, &suffix, total_scale_shift);
                if (total_scale_shift > 0u && final_exact.sign != 0) c_fin_sh++;
            }

        } else if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4 && crow->item_count > 0u) {
            int multi_sp = (plan->t4_num_subpanels > 1u) ? 1 : 0;
            if (multi_sp) {
                uint32_t lrt = r / MM_T4_ROW_TILE;
                if (lrt != t4_cur_rt) {
                    t4_cur_rt = lrt;
                    uint32_t grt = bank->rt_start + lrt;
                    uint32_t rt_p0 = plan->t4_rt_plane_start[grt];
                    uint32_t rt_pcnt = plan->t4_rt_plane_count[grt];
                    uint32_t S = plan->t4_num_subpanels;
                    uint32_t chunk_slots = plan->t4_chunk_blocks * MM_T4_POS_ENTRIES;
                    t4_cur_rt_p0 = rt_p0;
                    if (rt_pcnt > 0u) {
                        if (t4_bank_all_i64) {
                            memset(t4_sp_plane_i64, 0, (size_t)rt_pcnt * sizeof(int64_t));
                            for (uint32_t sp_id = 0u; sp_id < S; sp_id++) {
                                const int64_t  * __restrict t4_sp = source->t4_i64 + (size_t)sp_id * chunk_slots;
                                const uint8_t  * __restrict cnts  = plan->t4_sp_counts + plan->t4_rt_sp_cnt_off[(size_t)grt * S + sp_id];
                                const uint16_t * __restrict slots = plan->csd_slots_u16 + plan->t4_rt_sp_slot_off[(size_t)grt * S + sp_id];
                                uint32_t spos = 0u;
                                for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                    uint32_t pcnt = cnts[2u * lpi + 0u];
                                    uint32_t ncnt = cnts[2u * lpi + 1u];
                                    if ((pcnt | ncnt) == 0u) continue;
                                    int64_t psum = 0;
                                    const uint16_t * __restrict sl_pos = slots + spos;
                                    for (uint32_t k = 0u; k < pcnt; k++) psum += t4_sp[sl_pos[k]];
                                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                    for (uint32_t k = 0u; k < ncnt; k++) psum -= t4_sp[sl_neg[k]];
                                    t4_sp_plane_i64[lpi] += psum;
                                    spos += pcnt + ncnt;
                                }
                            }
                        } else {
                            memset(t4_sp_plane_wide, 0, (size_t)rt_pcnt * sizeof(uint8_t));
                            if (t4_sp_plane_i128) memset(t4_sp_plane_i128, 0, (size_t)rt_pcnt * sizeof(int128_s));
                            if (t4_sp_plane_big)  memset(t4_sp_plane_big,  0, (size_t)rt_pcnt * sizeof(big576));
                            uint32_t rt_r0 = plan->t4_rt_row_start[grt];
                            uint32_t rt_rcnt = plan->t4_rt_row_count[grt];
                            for (uint32_t rr = rt_r0; rr < rt_r0 + rt_rcnt; rr++) {
                                const compiled_row *rcrow = &plan->rows[bank->row_start + rr];
                                if (rcrow->item_count == 0u) continue;
                                uint32_t rreq = source->input_mag_bits
                                              + (uint32_t)rcrow->max_rel_shift
                                              + (uint32_t)rcrow->nnz_bits + 2u;
                                if (!(source->fast_source_valid && rreq <= 126u)) {
                                    uint32_t lpi0 = rcrow->item_start - rt_p0;
                                    for (uint32_t pi = 0u; pi < rcrow->item_count; pi++) {
                                        t4_sp_plane_wide[lpi0 + pi] = 1u;
                                    }
                                }
                            }
                            for (uint32_t sp_id = 0u; sp_id < S; sp_id++) {
                                const int64_t  *t4_i64_sp = source->t4_i64 ? (source->t4_i64 + (size_t)sp_id * chunk_slots) : NULL;
                                const big576   *t4_big_sp = source->t4_big ? (source->t4_big + (size_t)sp_id * chunk_slots) : NULL;
                                const uint8_t  *cnts  = plan->t4_sp_counts + plan->t4_rt_sp_cnt_off[(size_t)grt * S + sp_id];
                                const uint16_t *slots = plan->csd_slots_u16 + plan->t4_rt_sp_slot_off[(size_t)grt * S + sp_id];
                                uint32_t spos = 0u;
                                for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                    uint32_t pcnt = cnts[2u * lpi + 0u];
                                    uint32_t ncnt = cnts[2u * lpi + 1u];
                                    if ((pcnt | ncnt) == 0u) continue;
                                    const uint16_t *sl_pos = slots + spos;
                                    const uint16_t *sl_neg = sl_pos + pcnt;
                                    if (!t4_sp_plane_wide[lpi]) {
                                        int128_s psum = t4_sp_plane_i128[lpi];
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            psum = i128_add(psum, i128_from_i64(t4_i64_sp[sl_pos[k]]));
                                        }
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            psum = i128_add(psum, i128_neg(i128_from_i64(t4_i64_sp[sl_neg[k]])));
                                        }
                                        t4_sp_plane_i128[lpi] = psum;
                                    } else {
                                        big576 *pdst = &t4_sp_plane_big[lpi];
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            big576_add_signed(pdst, &t4_big_sp[sl_pos[k]], 1);
                                        }
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            big576_add_signed(pdst, &t4_big_sp[sl_neg[k]], -1);
                                        }
                                    }
                                    spos += pcnt + ncnt;
                                }
                            }
                        }
                    }
                }
            }

            uint32_t req_bits = source->input_mag_bits
                              + (uint32_t)crow->max_rel_shift
                              + (uint32_t)crow->nnz_bits + 2u;
            uint32_t total_scale_shift = (uint32_t)crow->e_min + (uint32_t)source->s_min;
            uint32_t lpi_base = multi_sp ? (crow->item_start - t4_cur_rt_p0) : 0u;

            if (source->fast_source_valid && req_bits <= 62u) {
                c_f64++;
                if (peak_acc_bytes < 16u) peak_acc_bytes = 16u;
                int64_t acc = 0;
                const int64_t * __restrict t4 = source->t4_i64;
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t cnt = pl->slot_count;
                    int64_t psum = 0;
                    if (!multi_sp) {
                        uint32_t pcnt = pl->pos_count;
                        uint32_t ncnt = cnt - pcnt;
                        const uint16_t * __restrict sl_pos = &plan->csd_slots_u16[pl->slot_start];
                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                        for (uint32_t k = 0u; k < pcnt; k++) psum += t4[sl_pos[k]];
                        for (uint32_t k = 0u; k < ncnt; k++) psum -= t4[sl_neg[k]];
                    } else if (t4_sp_plane_i64) {
                        psum = t4_sp_plane_i64[lpi_base + pi];
                    } else {
                        psum = (int64_t)t4_sp_plane_i128[lpi_base + pi].lo;
                    }
                    c_tbl_reads += cnt;
                    if (cnt > 1u) c_grp_adds += (cnt - 1u);
                    acc += psum;
                    if (pi > 0u) c_fold_adds++;
                    if (pl->shift_to_next > 0u) {
                        acc = (int64_t)((uint64_t)acc << pl->shift_to_next);
                        c_align_sh++;
                    }
                }
                if (acc != 0 && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = (acc == 0)
                        ? 0x0000u
                        : round_scaled_u64_to_bf16(mm_abs_i64(acc), (acc < 0) ? -1 : 1, total_scale_shift);
                    direct_rounded = 1;
                } else if (acc != 0) {
                    big576 base;
                    big576_from_u64(&base, mm_abs_i64(acc), (acc < 0) ? -1 : 1);
                    big576_shl(&final_exact, &base, total_scale_shift);
                }
            } else if (source->fast_source_valid && req_bits <= 126u) {
                c_f128++;
                if (peak_acc_bytes < 32u) peak_acc_bytes = 32u;
                int128_s acc = i128_zero();
                const int64_t * __restrict t4 = source->t4_i64;
                int fast_plane_i64 = ((source->input_mag_bits + mm_ceil_log2_u32(N + 4u)) <= 62u) ? 1 : 0;
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t cnt = pl->slot_count;
                    int128_s psum = i128_zero();
                    if (!multi_sp) {
                        uint32_t pcnt = pl->pos_count;
                        uint32_t ncnt = cnt - pcnt;
                        const uint16_t * __restrict sl_pos = &plan->csd_slots_u16[pl->slot_start];
                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                        if (fast_plane_i64) {
                            int64_t psum64 = 0;
                            for (uint32_t k = 0u; k < pcnt; k++) psum64 += t4[sl_pos[k]];
                            for (uint32_t k = 0u; k < ncnt; k++) psum64 -= t4[sl_neg[k]];
                            psum = i128_from_i64(psum64);
                        } else {
                            for (uint32_t k = 0u; k < pcnt; k++) {
                                psum = i128_add(psum, i128_from_i64(t4[sl_pos[k]]));
                            }
                            for (uint32_t k = 0u; k < ncnt; k++) {
                                psum = i128_add(psum, i128_neg(i128_from_i64(t4[sl_neg[k]])));
                            }
                        }
                    } else if (t4_sp_plane_i64) {
                        psum = i128_from_i64(t4_sp_plane_i64[lpi_base + pi]);
                    } else {
                        psum = t4_sp_plane_i128[lpi_base + pi];
                    }
                    c_tbl_reads += cnt;
                    if (cnt > 1u) c_grp_adds += (cnt - 1u);
                    acc = i128_add(acc, psum);
                    if (pi > 0u) c_fold_adds++;
                    if (pl->shift_to_next > 0u) {
                        acc = i128_shl(acc, pl->shift_to_next);
                        c_align_sh++;
                    }
                }
                if ((acc.lo != 0u || acc.hi != 0) && total_scale_shift > 0u) c_fin_sh++;
                if (!need_full_limbs) {
                    row_bf16 = round_scaled_i128_to_bf16(acc, total_scale_shift);
                    direct_rounded = 1;
                } else {
                    big576_from_i128_shifted(&final_exact, acc, total_scale_shift);
                }
            } else {
                c_f576++;
                big576_zero(&final_exact);
                if (peak_acc_bytes < 2ULL * 72ULL) peak_acc_bytes = 2ULL * 72ULL;
                big576 acc;
                big576_zero(&acc);
                const big576 *t4 = source->t4_big;
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t cnt = pl->slot_count;
                    big576 psum;
                    if (!multi_sp) {
                        uint32_t pcnt = pl->pos_count;
                        uint32_t ncnt = cnt - pcnt;
                        big576_zero(&psum);
                        const uint16_t *sl_pos = &plan->csd_slots_u16[pl->slot_start];
                        const uint16_t *sl_neg = sl_pos + pcnt;
                        for (uint32_t k = 0u; k < pcnt; k++) {
                            big576_add_signed(&psum, &t4[sl_pos[k]], 1);
                        }
                        for (uint32_t k = 0u; k < ncnt; k++) {
                            big576_add_signed(&psum, &t4[sl_neg[k]], -1);
                        }
                    } else {
                        psum = t4_sp_plane_big[lpi_base + pi];
                    }
                    c_tbl_reads += cnt;
                    if (cnt > 1u) c_grp_adds += (cnt - 1u);
                    big576_add_signed(&acc, &psum, 1);
                    if (pi > 0u) c_fold_adds++;
                    if (pl->shift_to_next > 0u) {
                        big576 shifted;
                        big576_shl(&shifted, &acc, pl->shift_to_next);
                        acc = shifted;
                        c_align_sh++;
                    }
                }
                big576_shl(&final_exact, &acc, total_scale_shift);
                if (total_scale_shift > 0u && final_exact.sign != 0) c_fin_sh++;
            }
        }

        if (direct_rounded) {
            if (out_bf16) {
                out_bf16[r] = row_bf16;
            }
        } else {
            if (out_magnitudes) {
                memcpy(out_magnitudes + (size_t)r * MM_BF16_OUT_LIMBS,
                       final_exact.limb, sizeof(final_exact.limb));
            }
            if (out_signs) {
                out_signs[r] = final_exact.sign;
            }
            if (out_bf16) {
                out_bf16[r] = round_exact_to_bf16(&final_exact);
            }
        }
    }

    free(t4_sp_plane_i64);
    free(t4_sp_plane_i128);
    free(t4_sp_plane_big);
    free(t4_sp_plane_wide);
    free(bucket_big);

    if (counters) {
        counters->group_or_plane_additions += c_grp_adds;
        counters->table_or_dag_reads += c_tbl_reads;
        counters->singleton_reads += c_sng_reads;
        counters->alignment_shifts += c_align_sh;
        counters->bin_or_horner_accumulations += c_bin_acc;
        counters->suffix_or_fold_additions += c_fold_adds;
        counters->gap_shifts += c_gap_sh;
        counters->final_scale_shifts += c_fin_sh;
        counters->general_data_multiplications += c_muls;
        counters->rows_fast64 += c_f64;
        counters->rows_fast128 += c_f128;
        counters->rows_full576 += c_f576;
        if (peak_acc_bytes > counters->peak_live_accumulator_bytes) {
            counters->peak_live_accumulator_bytes = peak_acc_bytes;
        }
        counters->architectural_worst_case_state_bytes = arch_state_bytes;
    }
    return MM_OK;
}

static void mm_bf16_source_free_fields(mm_bf16_source *source) {
    if (!source) return;
    free(source->x_signed_odd);
    free(source->x_shift_u133);
    free(source->x_i64);
    free(source->dag_i64);
    free(source->t4_i64);
    free(source->x_big);
    free(source->dag_big);
    free(source->t4_big);
    memset(source, 0, sizeof(*source));
}

static int mm_bf16_source_prepare_reuse(
    const mm_bf16_plan *plan,
    const uint16_t *input_words,
    mm_bf16_source *src,
    mm_bf16_counters *counters
) {
    uint32_t N = plan->columns;
    uint32_t D = plan->num_dag;
    src->columns = N;
    src->num_dag = D;
    if (!src->x_signed_odd) {
        src->x_signed_odd = (int16_t *)malloc((size_t)N * sizeof(int16_t));
        if (!src->x_signed_odd) return MM_ALLOCATION_FAILED;
    }
    if (!src->x_shift_u133) {
        src->x_shift_u133 = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
        if (!src->x_shift_u133) return MM_ALLOCATION_FAILED;
    }

    uint16_t s_min = 0xFFFFu;
    uint32_t s_max_top = 0u;
    uint64_t nz_count = 0u;

    for (uint32_t j = 0u; j < N; j++) {
        int32_t sgn; uint8_t odd; uint16_t sh;
        int st = bf16_decode(input_words[j], &sgn, &odd, &sh);
        if (st != MM_OK) return st;
        src->x_signed_odd[j] = (int16_t)(sgn * (int32_t)odd);
        src->x_shift_u133[j] = sh;
        if (sgn != 0) {
            nz_count++;
            if (sh < s_min) s_min = sh;
            uint32_t top = (uint32_t)sh + mm_bitlen64((uint64_t)odd);
            if (top > s_max_top) s_max_top = top;
        }
    }

    if (nz_count == 0u) {
        src->all_zero = 1;
        src->s_min = 0u;
        src->input_mag_bits = 0u;
        src->fast_source_valid = 1;
        if (counters) {
            counters->input_words_decoded += N;
            counters->input_nonzero_words += 0u;
        }
        return MM_OK;
    }

    src->all_zero = 0;
    src->s_min = s_min;
    src->input_mag_bits = s_max_top - (uint32_t)s_min;
    src->fast_source_valid = (src->input_mag_bits <= 59u) ? 1 : 0;

    if (plan->method == MM_BF16_EXACT_PER_CELL || !plan->has_nonempty_row) {
        if (counters) {
            counters->input_words_decoded += N;
            counters->input_nonzero_words += nz_count;
        }
        return MM_OK;
    }

    uint32_t nb4 = (N + 3u) / 4u;
    src->num_blocks4 = nb4;
    uint64_t pre_adds = 0u;
    uint64_t tbl_bytes = 0u;

    int needs_narrow = src->fast_source_valid && ((src->input_mag_bits + plan->min_nonempty_row_extra) <= 126u);
    int needs_wide   = (!src->fast_source_valid) || ((src->input_mag_bits + plan->max_nonempty_row_extra) > 126u);

    if (needs_narrow) {
        if (!src->x_i64) {
            src->x_i64 = (int64_t *)malloc((size_t)N * sizeof(int64_t));
            if (!src->x_i64) return MM_ALLOCATION_FAILED;
        }
        for (uint32_t j = 0u; j < N; j++) {
            int16_t so = src->x_signed_odd[j];
            if (so == 0) {
                src->x_i64[j] = 0;
            } else {
                uint64_t odd = (uint64_t)((so < 0) ? -so : so);
                int64_t mag = (int64_t)(odd << (src->x_shift_u133[j] - s_min));
                src->x_i64[j] = (so < 0) ? -mag : mag;
            }
        }
        if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4) {
            if (!src->t4_i64) {
                src->t4_i64 = (int64_t *)malloc((size_t)nb4 * MM_T4_POS_ENTRIES * sizeof(int64_t));
                if (!src->t4_i64) return MM_ALLOCATION_FAILED;
            }
            build_t4_shared_table_i64(src->x_i64, N, nb4, src->t4_i64);
            pre_adds += (uint64_t)nb4 * 36ULL;
            tbl_bytes += (uint64_t)nb4 * (uint64_t)MM_T4_POS_ENTRIES * sizeof(int64_t);
        } else if (plan->method == MM_BF16_ODD_GROUP_DAG && D > 0u) {
            if (!src->dag_i64) {
                src->dag_i64 = (int64_t *)malloc((size_t)D * sizeof(int64_t));
                if (!src->dag_i64) return MM_ALLOCATION_FAILED;
            }
            for (uint32_t d = 0u; d < D; d++) {
                const dag_node *dn = &plan->dag[d];
                int64_t pval = (dn->parent_ref < N) ? src->x_i64[dn->parent_ref]
                                                    : src->dag_i64[dn->parent_ref - N];
                int64_t cval = src->x_i64[dn->col_idx];
                src->dag_i64[d] = (dn->col_sign > 0) ? (pval + cval) : (pval - cval);
            }
            pre_adds += D;
            tbl_bytes += (uint64_t)D * sizeof(int64_t);
        }
    }

    if (needs_wide && plan->method != MM_BF16_EXACT_PER_CELL_FAST) {
        if (!src->x_big) {
            src->x_big = (big576 *)malloc((size_t)N * sizeof(big576));
            if (!src->x_big) return MM_ALLOCATION_FAILED;
        }
        for (uint32_t j = 0u; j < N; j++) {
            int16_t so = src->x_signed_odd[j];
            if (so == 0) {
                big576_zero(&src->x_big[j]);
            } else {
                big576 base;
                int32_t sgn = (so < 0) ? -1 : 1;
                uint64_t odd = (uint64_t)((so < 0) ? -so : so);
                big576_from_u64(&base, odd, sgn);
                big576_shl(&src->x_big[j], &base, (uint32_t)(src->x_shift_u133[j] - s_min));
            }
        }
        if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4) {
            if (!src->t4_big) {
                src->t4_big = (big576 *)calloc((size_t)nb4 * MM_T4_POS_ENTRIES, sizeof(big576));
                if (!src->t4_big) return MM_ALLOCATION_FAILED;
            }
            build_t4_shared_table_big576(src->x_big, N, nb4, src->t4_big);
            pre_adds += (uint64_t)nb4 * 36ULL;
            tbl_bytes += (uint64_t)nb4 * (uint64_t)MM_T4_POS_ENTRIES * sizeof(big576);
        } else if (plan->method == MM_BF16_ODD_GROUP_DAG && D > 0u) {
            if (!src->dag_big) {
                src->dag_big = (big576 *)malloc((size_t)D * sizeof(big576));
                if (!src->dag_big) return MM_ALLOCATION_FAILED;
            }
            for (uint32_t d = 0u; d < D; d++) {
                const dag_node *dn = &plan->dag[d];
                const big576 *pval = (dn->parent_ref < N) ? &src->x_big[dn->parent_ref]
                                                          : &src->dag_big[dn->parent_ref - N];
                src->dag_big[d] = *pval;
                big576_add_signed(&src->dag_big[d], &src->x_big[dn->col_idx], (int32_t)dn->col_sign);
            }
            pre_adds += D;
            tbl_bytes += (uint64_t)D * sizeof(big576);
        }
    } else if (src->x_big) {
        /* Release wide buffer when current drive fits narrow lanes so UCNN 128-bin avoids wide bucket alloc */
        free(src->x_big);
        src->x_big = NULL;
    }

    if (counters) {
        counters->input_words_decoded += N;
        counters->input_nonzero_words += nz_count;
        counters->shared_precompute_additions += pre_adds;
        if (tbl_bytes > counters->shared_table_allocated_bytes) {
            counters->shared_table_allocated_bytes = tbl_bytes;
        }
    }
    return MM_OK;
}

static int run_bf16_method_drives(
    uint32_t expected_method,
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    /* [DEPRECATED SCHEDULE REPLACED]: The prior single-drive outer loop allocated and freed
     * per-drive mm_bf16_source heap buffers 16 separate times per batch. Replaced with a single
     * batch-reused workspace across all five exact BF16 baselines (fair zero-churn treatment),
     * plus matched 8-drive panel streaming in both CertifiedFastMul and SharedTernaryHornerT4. */
    if (!plan || plan->method != expected_method || !drives_row_major || !bank_outputs || num_drives == 0u) {
        return MM_BAD_ARGUMENT;
    }
    uint32_t cols = plan->columns;
    /* Validate all input words upfront before writing outputs so MM_NONFINITE fails cleanly */
    size_t total_in = (size_t)num_drives * (size_t)cols;
    for (size_t idx = 0u; idx < total_in; idx++) {
        if (((drives_row_major[idx] >> 7) & 0xFFu) == 255u) {
            return MM_NONFINITE;
        }
    }

    mm_bf16_source ws;
    memset(&ws, 0, sizeof(ws));
    for (uint32_t d = 0u; d < num_drives; d++) {
        int st = mm_bf16_source_prepare_reuse(plan, drives_row_major + (size_t)d * cols, &ws, counters);
        if (st != MM_OK) {
            mm_bf16_source_free_fields(&ws);
            return st;
        }
        for (uint32_t b = 0u; b < plan->num_banks; b++) {
            uint32_t m_rows = plan->banks[b].num_rows;
            uint16_t *out_ptr = bank_outputs[b] + (size_t)d * m_rows;
            st = mm_bf16_execute_bank_c11(plan, b, &ws, NULL, NULL, out_ptr, counters);
            if (st != MM_OK) {
                mm_bf16_source_free_fields(&ws);
                return st;
            }
        }
    }
    mm_bf16_source_free_fields(&ws);
    return MM_OK;
}

MM_API int mm_bf16_execute_unbatched_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (!plan || plan->method > MM_BF16_EXACT_PER_CELL_FAST) {
        return MM_BAD_ARGUMENT;
    }
    return run_bf16_method_drives(plan->method, plan, num_drives, drives_row_major, bank_outputs, counters);
}

MM_API int bf16_exact_per_cell_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    return run_bf16_method_drives(MM_BF16_EXACT_PER_CELL, plan, num_drives, drives_row_major, bank_outputs, counters);
}

#define MM_T4_PANEL_DRIVES 8u

/* Like-for-like 8-drive panel-streamed CertifiedFastMul with compact 4 B/wt exponent-grouped plan */
MM_API int bf16_exact_per_cell_fast_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (!plan || plan->method != MM_BF16_EXACT_PER_CELL_FAST ||
        !drives_row_major || !bank_outputs || num_drives == 0u) {
        return MM_BAD_ARGUMENT;
    }
    if (num_drives == 1u || !plan->has_nonempty_row) {
        return run_bf16_method_drives(
            MM_BF16_EXACT_PER_CELL_FAST, plan, num_drives, drives_row_major, bank_outputs, counters
        );
    }

    uint32_t N = plan->columns;
    uint16_t *drv_s_min    = (uint16_t *)malloc((size_t)num_drives * sizeof(uint16_t));
    uint32_t *drv_mag_bits = (uint32_t *)malloc((size_t)num_drives * sizeof(uint32_t));
    if (!drv_s_min || !drv_mag_bits) {
        free(drv_s_min);
        free(drv_mag_bits);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t total_nz_words = 0u;
    int all_panel_eligible = 1;
    for (uint32_t d = 0u; d < num_drives; d++) {
        const uint16_t *in_row = drives_row_major + (size_t)d * N;
        uint16_t s_min = 0xFFFFu;
        uint32_t s_max_top = 0u;
        uint64_t nz_cnt = 0u;
        for (uint32_t j = 0u; j < N; j++) {
            int32_t sgn; uint8_t odd; uint16_t sh;
            int st = bf16_decode(in_row[j], &sgn, &odd, &sh);
            if (st != MM_OK) {
                free(drv_s_min);
                free(drv_mag_bits);
                return st;
            }
            if (sgn != 0) {
                nz_cnt++;
                if (sh < s_min) s_min = sh;
                uint32_t top = (uint32_t)sh + mm_bitlen64((uint64_t)odd);
                if (top > s_max_top) s_max_top = top;
            }
        }
        if (nz_cnt == 0u) {
            all_panel_eligible = 0;
            drv_s_min[d] = 0u;
            drv_mag_bits[d] = 0u;
        } else {
            uint32_t mb = s_max_top - (uint32_t)s_min;
            drv_s_min[d] = s_min;
            drv_mag_bits[d] = mb;
            total_nz_words += nz_cnt;
            if (mb > 59u || (mb + plan->max_nonempty_row_extra) > 126u) {
                all_panel_eligible = 0;
            }
        }
    }

    if (!all_panel_eligible) {
        free(drv_s_min);
        free(drv_mag_bits);
        return run_bf16_method_drives(
            MM_BF16_EXACT_PER_CELL_FAST, plan, num_drives, drives_row_major, bank_outputs, counters
        );
    }

    uint32_t max_pw = (num_drives < MM_T4_PANEL_DRIVES) ? num_drives : MM_T4_PANEL_DRIVES;
    int64_t *x_panel = (int64_t *)malloc((size_t)N * (size_t)max_pw * sizeof(int64_t));
    if (!x_panel) {
        free(drv_s_min);
        free(drv_mag_bits);
        return MM_ALLOCATION_FAILED;
    }

    int count_ops = (counters != NULL) ? 1 : 0;
    uint64_t c_sng_reads = 0u, c_muls = 0u, c_bin_acc = 0u;
    uint64_t c_align_sh = 0u, c_fin_sh = 0u, c_f64 = 0u, c_f128 = 0u;
    uint64_t peak_acc_bytes = 0u;

    for (uint32_t d0 = 0u; d0 < num_drives; d0 += MM_T4_PANEL_DRIVES) {
        uint32_t pw = ((num_drives - d0) < MM_T4_PANEL_DRIVES) ? (num_drives - d0) : MM_T4_PANEL_DRIVES;
        uint32_t panel_max_mag = 0u;

        for (uint32_t p = 0u; p < pw; p++) {
            uint32_t d = d0 + p;
            uint16_t s_min = drv_s_min[d];
            if (drv_mag_bits[d] > panel_max_mag) panel_max_mag = drv_mag_bits[d];
            const uint16_t *in_row = drives_row_major + (size_t)d * N;
            for (uint32_t j = 0u; j < N; j++) {
                uint16_t w = in_row[j];
                uint32_t e = (w >> 7) & 0xFFu;
                uint32_t f = w & 0x7Fu;
                uint32_t mant = (e == 0u) ? f : (128u + f);
                if (mant == 0u) {
                    x_panel[(size_t)j * pw + p] = 0;
                } else {
                    uint32_t tz = mm_ctz32_nonzero(mant);
                    uint64_t odd = (uint64_t)(mant >> tz);
                    uint32_t sh = ((e == 0u) ? 0u : (e - 1u)) + tz;
                    int64_t mag = (int64_t)(odd << (sh - (uint32_t)s_min));
                    x_panel[(size_t)j * pw + p] = (w & 0x8000u) ? -mag : mag;
                }
            }
        }

        for (uint32_t b = 0u; b < plan->num_banks; b++) {
            const compiled_bank *bank = &plan->banks[b];
            uint32_t M = bank->num_rows;
            uint16_t *bank_out = bank_outputs[b];

            for (uint32_t r = 0u; r < M; r++) {
                const compiled_row *crow = &plan->rows[bank->row_start + r];
                if (crow->item_count == 0u) {
                    for (uint32_t p = 0u; p < pw; p++) {
                        bank_out[(size_t)(d0 + p) * M + r] = 0x0000u;
                    }
                    continue;
                }

                uint32_t row_extra = (uint32_t)crow->max_rel_shift + (uint32_t)crow->nnz_bits + 8u;
                uint32_t panel_req = panel_max_mag + row_extra;
                const fast_mul_exp_group * __restrict grps = plan->fast_groups + crow->item_start;
                uint32_t g_cnt = crow->item_count;

                if (count_ops) {
                    uint64_t r_ash = 0u;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        if (grps[gi].shift_to_next > 0u) r_ash++;
                    }
                    uint64_t nnz_pw = (uint64_t)crow->nnz_count * (uint64_t)pw;
                    c_sng_reads += nnz_pw;
                    c_muls      += nnz_pw;
                    c_bin_acc   += nnz_pw;
                    c_align_sh  += r_ash * pw;
                    for (uint32_t p = 0u; p < pw; p++) {
                        uint32_t req_p = drv_mag_bits[d0 + p] + row_extra;
                        if (req_p <= 62u) {
                            c_f64++;
                            if (peak_acc_bytes < 8u) peak_acc_bytes = 8u;
                        } else {
                            c_f128++;
                            if (peak_acc_bytes < 16u) peak_acc_bytes = 16u;
                        }
                    }
                }

                if (pw == 8u && panel_req <= 62u) {
                    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    int64_t a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        const fast_mul_exp_group *grp = &grps[gi];
                        const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                        uint32_t tc_cnt = grp->term_count;
                        uint32_t base_col = (uint32_t)grp->col_hi << 16;
                        for (uint32_t k = 0u; k < tc_cnt; k++) {
                            int64_t w = (int64_t)terms[k].signed_odd;
                            const int64_t * __restrict xv = x_panel + ((size_t)(base_col | terms[k].local_col) << 3);
                            a0 += w * xv[0]; a1 += w * xv[1]; a2 += w * xv[2]; a3 += w * xv[3];
                            a4 += w * xv[4]; a5 += w * xv[5]; a6 += w * xv[6]; a7 += w * xv[7];
                        }
                        uint32_t sh = grp->shift_to_next;
                        if (sh > 0u) {
                            a0 = (int64_t)((uint64_t)a0 << sh);
                            a1 = (int64_t)((uint64_t)a1 << sh);
                            a2 = (int64_t)((uint64_t)a2 << sh);
                            a3 = (int64_t)((uint64_t)a3 << sh);
                            a4 = (int64_t)((uint64_t)a4 << sh);
                            a5 = (int64_t)((uint64_t)a5 << sh);
                            a6 = (int64_t)((uint64_t)a6 << sh);
                            a7 = (int64_t)((uint64_t)a7 << sh);
                        }
                    }
                    int64_t av[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
                    for (uint32_t p = 0u; p < 8u; p++) {
                        uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                        int64_t v = av[p];
                        if (count_ops && v != 0 && sc > 0u) c_fin_sh++;
                        bank_out[(size_t)(d0 + p) * M + r] = (v == 0)
                            ? 0x0000u
                            : round_scaled_u64_to_bf16(mm_abs_i64(v), (v < 0) ? -1 : 1, sc);
                    }
                } else if (pw == 8u) {
                    int128_s acc[8];
                    for (uint32_t p = 0u; p < 8u; p++) acc[p] = i128_zero();
                    int group_i64 = ((panel_max_mag + (uint32_t)crow->nnz_bits + 8u) <= 62u) ? 1 : 0;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        const fast_mul_exp_group *grp = &grps[gi];
                        const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                        uint32_t tc_cnt = grp->term_count;
                        uint32_t base_col = (uint32_t)grp->col_hi << 16;
                        if (group_i64) {
                            int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                            int64_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                            for (uint32_t k = 0u; k < tc_cnt; k++) {
                                int64_t w = (int64_t)terms[k].signed_odd;
                                const int64_t * __restrict xv = x_panel + ((size_t)(base_col | terms[k].local_col) << 3);
                                s0 += w * xv[0]; s1 += w * xv[1]; s2 += w * xv[2]; s3 += w * xv[3];
                                s4 += w * xv[4]; s5 += w * xv[5]; s6 += w * xv[6]; s7 += w * xv[7];
                            }
                            int64_t sv[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
                            for (uint32_t p = 0u; p < 8u; p++) {
                                acc[p] = i128_add(acc[p], i128_from_i64(sv[p]));
                            }
                        } else {
                            for (uint32_t k = 0u; k < tc_cnt; k++) {
                                int64_t w = (int64_t)terms[k].signed_odd;
                                const int64_t * __restrict xv = x_panel + ((size_t)(base_col | terms[k].local_col) << 3);
                                for (uint32_t p = 0u; p < 8u; p++) {
                                    mm_i128 p128 = mm_i128_mul_i64(xv[p], w);
                                    uint64_t lo = 0ULL, hi = 0ULL;
                                    mm_i128_tc_limbs(p128, &lo, &hi);
                                    int128_s tv;
                                    tv.lo = lo;
                                    tv.hi = (int64_t)hi;
                                    acc[p] = i128_add(acc[p], tv);
                                }
                            }
                        }
                        uint32_t sh = grp->shift_to_next;
                        if (sh > 0u) {
                            for (uint32_t p = 0u; p < 8u; p++) {
                                acc[p] = i128_shl_lt128_branchless(acc[p], sh);
                            }
                        }
                    }
                    for (uint32_t p = 0u; p < 8u; p++) {
                        uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                        if (count_ops && (acc[p].lo != 0u || acc[p].hi != 0) && sc > 0u) c_fin_sh++;
                        bank_out[(size_t)(d0 + p) * M + r] = round_scaled_i128_to_bf16(acc[p], sc);
                    }
                } else {
                    int128_s acc[MM_T4_PANEL_DRIVES];
                    for (uint32_t p = 0u; p < pw; p++) acc[p] = i128_zero();
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        const fast_mul_exp_group *grp = &grps[gi];
                        const fast_mul_term * __restrict terms = plan->fast_terms + grp->term_start;
                        uint32_t tc_cnt = grp->term_count;
                        uint32_t base_col = (uint32_t)grp->col_hi << 16;
                        for (uint32_t k = 0u; k < tc_cnt; k++) {
                            int64_t w = (int64_t)terms[k].signed_odd;
                            const int64_t * __restrict xv = x_panel + (size_t)(base_col | terms[k].local_col) * pw;
                            for (uint32_t p = 0u; p < pw; p++) {
                                mm_i128 p128 = mm_i128_mul_i64(xv[p], w);
                                uint64_t lo = 0ULL, hi = 0ULL;
                                mm_i128_tc_limbs(p128, &lo, &hi);
                                int128_s tv;
                                tv.lo = lo;
                                tv.hi = (int64_t)hi;
                                acc[p] = i128_add(acc[p], tv);
                            }
                        }
                        uint32_t sh = grp->shift_to_next;
                        if (sh > 0u) {
                            for (uint32_t p = 0u; p < pw; p++) {
                                acc[p] = i128_shl(acc[p], sh);
                            }
                        }
                    }
                    for (uint32_t p = 0u; p < pw; p++) {
                        uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                        if (count_ops && (acc[p].lo != 0u || acc[p].hi != 0) && sc > 0u) c_fin_sh++;
                        bank_out[(size_t)(d0 + p) * M + r] = round_scaled_i128_to_bf16(acc[p], sc);
                    }
                }
            }
        }
    }

    if (counters) {
        counters->input_words_decoded += (uint64_t)N * (uint64_t)num_drives;
        counters->input_nonzero_words += total_nz_words;
        counters->singleton_reads += c_sng_reads;
        counters->alignment_shifts += c_align_sh;
        counters->bin_or_horner_accumulations += c_bin_acc;
        counters->final_scale_shifts += c_fin_sh;
        counters->general_data_multiplications += c_muls;
        counters->rows_fast64 += c_f64;
        counters->rows_fast128 += c_f128;
        if (peak_acc_bytes > counters->peak_live_accumulator_bytes) {
            counters->peak_live_accumulator_bytes = peak_acc_bytes;
        }
        counters->architectural_worst_case_state_bytes = 72ULL;
    }

    free(x_panel);
    free(drv_s_min);
    free(drv_mag_bits);
    return MM_OK;
}

MM_API int bf16_ucnn_tapson_128bin_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    return run_bf16_method_drives(MM_BF16_UCNN_TAPSON_128BIN, plan, num_drives, drives_row_major, bank_outputs, counters);
}

MM_API int bf16_odd_group_dag_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    return run_bf16_method_drives(MM_BF16_ODD_GROUP_DAG, plan, num_drives, drives_row_major, bank_outputs, counters);
}

/* Contiguous drive-vectorized 40-entry positive T4 sub-panel builder (x_interleaved: [columns][pw]) */
static void build_t4_pos40_subpanel_i64(
    const int64_t * __restrict x_interleaved,
    uint32_t columns,
    uint32_t start_blk,
    uint32_t num_blks,
    uint32_t pw,
    int64_t * __restrict t4_panel
) {
    if (pw == 8u) {
        static const int64_t z8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t lb = 0u; lb < num_blks; lb++) {
            uint32_t base_col = (start_blk + lb) * 4u;
            const int64_t * __restrict x0 = (base_col + 0u < columns) ? (x_interleaved + ((size_t)(base_col + 0u) << 3)) : z8;
            const int64_t * __restrict x1 = (base_col + 1u < columns) ? (x_interleaved + ((size_t)(base_col + 1u) << 3)) : z8;
            const int64_t * __restrict x2 = (base_col + 2u < columns) ? (x_interleaved + ((size_t)(base_col + 2u) << 3)) : z8;
            const int64_t * __restrict x3 = (base_col + 3u < columns) ? (x_interleaved + ((size_t)(base_col + 3u) << 3)) : z8;
            int64_t p01[9][8];
            int64_t p23_hi[4][8];
            for (uint32_t p = 0u; p < 8u; p++) {
                int64_t v0 = x0[p], v1 = x1[p];
                int64_t s01 = v0 + v1;
                int64_t d01 = v0 - v1;
                p01[0][p] = -s01; p01[1][p] = -v1;  p01[2][p] = d01;
                p01[3][p] = -v0;  p01[4][p] = 0;    p01[5][p] = v0;
                p01[6][p] = -d01; p01[7][p] = v1;   p01[8][p] = s01;

                int64_t v2 = x2[p], v3 = x3[p];
                p23_hi[0][p] = v2;
                p23_hi[1][p] = v3 - v2;
                p23_hi[2][p] = v3;
                p23_hi[3][p] = v2 + v3;
            }
            int64_t * __restrict dst = t4_panel + ((size_t)(lb * MM_T4_POS_ENTRIES) << 3);
            for (uint32_t p = 0u; p < 8u; p++) {
                dst[0u * 8u + p] = p01[5][p];
                dst[1u * 8u + p] = p01[6][p];
                dst[2u * 8u + p] = p01[7][p];
                dst[3u * 8u + p] = p01[8][p];
            }
            for (uint32_t h = 0u; h < 4u; h++) {
                int64_t * __restrict rdst = dst + ((size_t)(4u + h * 9u) << 3);
                for (uint32_t p = 0u; p < 8u; p++) {
                    int64_t v23 = p23_hi[h][p];
                    rdst[0u * 8u + p] = p01[0][p] + v23;
                    rdst[1u * 8u + p] = p01[1][p] + v23;
                    rdst[2u * 8u + p] = p01[2][p] + v23;
                    rdst[3u * 8u + p] = p01[3][p] + v23;
                    rdst[4u * 8u + p] = v23;
                    rdst[5u * 8u + p] = p01[5][p] + v23;
                    rdst[6u * 8u + p] = p01[6][p] + v23;
                    rdst[7u * 8u + p] = p01[7][p] + v23;
                    rdst[8u * 8u + p] = p01[8][p] + v23;
                }
            }
        }
    } else {
        for (uint32_t lb = 0u; lb < num_blks; lb++) {
            uint32_t base_col = (start_blk + lb) * 4u;
            int64_t * __restrict dst = t4_panel + (size_t)(lb * MM_T4_POS_ENTRIES) * pw;
            for (uint32_t p = 0u; p < pw; p++) {
                int64_t x0 = (base_col + 0u < columns) ? x_interleaved[(size_t)(base_col + 0u) * pw + p] : 0;
                int64_t x1 = (base_col + 1u < columns) ? x_interleaved[(size_t)(base_col + 1u) * pw + p] : 0;
                int64_t x2 = (base_col + 2u < columns) ? x_interleaved[(size_t)(base_col + 2u) * pw + p] : 0;
                int64_t x3 = (base_col + 3u < columns) ? x_interleaved[(size_t)(base_col + 3u) * pw + p] : 0;
                int64_t s01 = x0 + x1;
                int64_t d01 = x0 - x1;
                int64_t p01[9];
                p01[0] = -s01; p01[1] = -x1; p01[2] = d01;  p01[3] = -x0;
                p01[4] = 0;    p01[5] = x0;  p01[6] = -d01; p01[7] = x1; p01[8] = s01;
                int64_t p23_hi[4] = {x2, x3 - x2, x3, x2 + x3};
                dst[0u * pw + p] = p01[5];
                dst[1u * pw + p] = p01[6];
                dst[2u * pw + p] = p01[7];
                dst[3u * pw + p] = p01[8];
                for (uint32_t h = 0u; h < 4u; h++) {
                    int64_t v23 = p23_hi[h];
                    size_t roff = (size_t)(4u + h * 9u) * pw + p;
                    dst[roff + 0u * pw] = p01[0] + v23;
                    dst[roff + 1u * pw] = p01[1] + v23;
                    dst[roff + 2u * pw] = p01[2] + v23;
                    dst[roff + 3u * pw] = p01[3] + v23;
                    dst[roff + 4u * pw] = v23;
                    dst[roff + 5u * pw] = p01[5] + v23;
                    dst[roff + 6u * pw] = p01[6] + v23;
                    dst[roff + 7u * pw] = p01[7] + v23;
                    dst[roff + 8u * pw] = p01[8] + v23;
                }
            }
        }
    }
}

static int64_t *mm_align64_i64(void *raw_ptr) {
    uintptr_t addr = (uintptr_t)raw_ptr;
    uintptr_t aligned = (addr + (uintptr_t)63u) & ~(uintptr_t)63u;
    return (int64_t *)aligned;
}

static void eval_t4_horner_rows_panel(
    const mm_bf16_plan *plan,
    uint32_t bank_idx,
    uint32_t r0,
    uint32_t rcnt,
    uint32_t rt_p0,
    uint32_t d0,
    uint32_t pw,
    uint32_t panel_max_mag,
    const uint16_t *drv_s_min,
    const uint32_t *drv_mag_bits,
    const int64_t * __restrict t4_panel,
    const int64_t * __restrict plane_acc,
    uint16_t * __restrict bank_out,
    int count_ops,
    uint64_t *io_grp_adds,
    uint64_t *io_tbl_reads,
    uint64_t *io_fold_adds,
    uint64_t *io_align_sh,
    uint64_t *io_fin_sh,
    uint64_t *io_f64,
    uint64_t *io_f128,
    uint64_t *io_peak_acc
) {
    const compiled_bank *bank = &plan->banks[bank_idx];
    uint32_t M = bank->num_rows;
    uint32_t num_sp = plan->t4_num_subpanels;

    for (uint32_t r = r0; r < r0 + rcnt; r++) {
        const compiled_row *crow = &plan->rows[bank->row_start + r];
        if (crow->item_count == 0u) {
            for (uint32_t p = 0u; p < pw; p++) {
                bank_out[(size_t)(d0 + p) * M + r] = 0x0000u;
            }
            continue;
        }

        uint32_t row_extra = (uint32_t)crow->max_rel_shift + (uint32_t)crow->nnz_bits + 2u;
        uint32_t panel_req = panel_max_mag + row_extra;

        if (count_ops) {
            uint64_t r_reads = 0u, r_gadds = 0u, r_ash = 0u;
            for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                r_reads += pl->slot_count;
                if (pl->slot_count > 1u) r_gadds += (pl->slot_count - 1u);
                if (pl->shift_to_next > 0u) r_ash++;
            }
            *io_tbl_reads += r_reads * pw;
            *io_grp_adds  += r_gadds * pw;
            if (crow->item_count > 1u) *io_fold_adds += (uint64_t)(crow->item_count - 1u) * pw;
            *io_align_sh  += r_ash * pw;
            for (uint32_t p = 0u; p < pw; p++) {
                uint32_t req_p = drv_mag_bits[d0 + p] + row_extra;
                if (req_p <= 62u) {
                    (*io_f64)++;
                    if (*io_peak_acc < 16u) *io_peak_acc = 16u;
                } else {
                    (*io_f128)++;
                    if (*io_peak_acc < 32u) *io_peak_acc = 32u;
                }
            }
        }

        if (pw == 8u && panel_req <= 62u) {
#if MM_HAS_SSE2_I64
            __m128i a01 = _mm_setzero_si128();
            __m128i a23 = _mm_setzero_si128();
            __m128i a45 = _mm_setzero_si128();
            __m128i a67 = _mm_setzero_si128();
            if (num_sp == 1u) {
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t pcnt = pl->pos_count;
                    uint32_t ncnt = pl->slot_count - pcnt;
                    const uint16_t * __restrict sl_pos = plan->csd_slots_u16 + pl->slot_start;
                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                    __m128i s01 = _mm_setzero_si128();
                    __m128i s23 = _mm_setzero_si128();
                    __m128i s45 = _mm_setzero_si128();
                    __m128i s67 = _mm_setzero_si128();
                    for (uint32_t k = 0u; k < pcnt; k++) {
                        const __m128i *tv = (const __m128i *)(t4_panel + ((size_t)sl_pos[k] << 3));
                        s01 = _mm_add_epi64(s01, _mm_load_si128(tv + 0));
                        s23 = _mm_add_epi64(s23, _mm_load_si128(tv + 1));
                        s45 = _mm_add_epi64(s45, _mm_load_si128(tv + 2));
                        s67 = _mm_add_epi64(s67, _mm_load_si128(tv + 3));
                    }
                    for (uint32_t k = 0u; k < ncnt; k++) {
                        const __m128i *tv = (const __m128i *)(t4_panel + ((size_t)sl_neg[k] << 3));
                        s01 = _mm_sub_epi64(s01, _mm_load_si128(tv + 0));
                        s23 = _mm_sub_epi64(s23, _mm_load_si128(tv + 1));
                        s45 = _mm_sub_epi64(s45, _mm_load_si128(tv + 2));
                        s67 = _mm_sub_epi64(s67, _mm_load_si128(tv + 3));
                    }
                    a01 = _mm_add_epi64(a01, s01);
                    a23 = _mm_add_epi64(a23, s23);
                    a45 = _mm_add_epi64(a45, s45);
                    a67 = _mm_add_epi64(a67, s67);
                    uint32_t sh = pl->shift_to_next;
                    if (sh > 0u) {
                        __m128i vsh = _mm_cvtsi32_si128((int)sh);
                        a01 = _mm_sll_epi64(a01, vsh);
                        a23 = _mm_sll_epi64(a23, vsh);
                        a45 = _mm_sll_epi64(a45, vsh);
                        a67 = _mm_sll_epi64(a67, vsh);
                    }
                }
            } else {
                const int64_t * __restrict pa_row = plane_acc + ((size_t)(crow->item_start - rt_p0) << 3);
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    const __m128i *pv = (const __m128i *)(pa_row + ((size_t)pi << 3));
                    a01 = _mm_add_epi64(a01, _mm_load_si128(pv + 0));
                    a23 = _mm_add_epi64(a23, _mm_load_si128(pv + 1));
                    a45 = _mm_add_epi64(a45, _mm_load_si128(pv + 2));
                    a67 = _mm_add_epi64(a67, _mm_load_si128(pv + 3));
                    uint32_t sh = pl->shift_to_next;
                    if (sh > 0u) {
                        __m128i vsh = _mm_cvtsi32_si128((int)sh);
                        a01 = _mm_sll_epi64(a01, vsh);
                        a23 = _mm_sll_epi64(a23, vsh);
                        a45 = _mm_sll_epi64(a45, vsh);
                        a67 = _mm_sll_epi64(a67, vsh);
                    }
                }
            }
            int64_t av[8];
            _mm_storeu_si128((__m128i *)(av + 0), a01);
            _mm_storeu_si128((__m128i *)(av + 2), a23);
            _mm_storeu_si128((__m128i *)(av + 4), a45);
            _mm_storeu_si128((__m128i *)(av + 6), a67);
#else
            int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            if (num_sp == 1u) {
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t pcnt = pl->pos_count;
                    uint32_t ncnt = pl->slot_count - pcnt;
                    const uint16_t * __restrict sl_pos = plan->csd_slots_u16 + pl->slot_start;
                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    int64_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                    for (uint32_t k = 0u; k < pcnt; k++) {
                        const int64_t * __restrict tv = t4_panel + ((size_t)sl_pos[k] << 3);
                        s0 += tv[0]; s1 += tv[1]; s2 += tv[2]; s3 += tv[3];
                        s4 += tv[4]; s5 += tv[5]; s6 += tv[6]; s7 += tv[7];
                    }
                    for (uint32_t k = 0u; k < ncnt; k++) {
                        const int64_t * __restrict tv = t4_panel + ((size_t)sl_neg[k] << 3);
                        s0 -= tv[0]; s1 -= tv[1]; s2 -= tv[2]; s3 -= tv[3];
                        s4 -= tv[4]; s5 -= tv[5]; s6 -= tv[6]; s7 -= tv[7];
                    }
                    a0 += s0; a1 += s1; a2 += s2; a3 += s3;
                    a4 += s4; a5 += s5; a6 += s6; a7 += s7;
                    uint32_t sh = pl->shift_to_next;
                    if (sh > 0u) {
                        a0 = (int64_t)((uint64_t)a0 << sh);
                        a1 = (int64_t)((uint64_t)a1 << sh);
                        a2 = (int64_t)((uint64_t)a2 << sh);
                        a3 = (int64_t)((uint64_t)a3 << sh);
                        a4 = (int64_t)((uint64_t)a4 << sh);
                        a5 = (int64_t)((uint64_t)a5 << sh);
                        a6 = (int64_t)((uint64_t)a6 << sh);
                        a7 = (int64_t)((uint64_t)a7 << sh);
                    }
                }
            } else {
                const int64_t * __restrict pa_row = plane_acc + ((size_t)(crow->item_start - rt_p0) << 3);
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    const int64_t * __restrict pv = pa_row + ((size_t)pi << 3);
                    a0 += pv[0]; a1 += pv[1]; a2 += pv[2]; a3 += pv[3];
                    a4 += pv[4]; a5 += pv[5]; a6 += pv[6]; a7 += pv[7];
                    uint32_t sh = pl->shift_to_next;
                    if (sh > 0u) {
                        a0 = (int64_t)((uint64_t)a0 << sh);
                        a1 = (int64_t)((uint64_t)a1 << sh);
                        a2 = (int64_t)((uint64_t)a2 << sh);
                        a3 = (int64_t)((uint64_t)a3 << sh);
                        a4 = (int64_t)((uint64_t)a4 << sh);
                        a5 = (int64_t)((uint64_t)a5 << sh);
                        a6 = (int64_t)((uint64_t)a6 << sh);
                        a7 = (int64_t)((uint64_t)a7 << sh);
                    }
                }
            }
            int64_t av[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
#endif
            for (uint32_t p = 0u; p < 8u; p++) {
                uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                int64_t v = av[p];
                if (count_ops && v != 0 && sc > 0u) (*io_fin_sh)++;
                bank_out[(size_t)(d0 + p) * M + r] = (v == 0)
                    ? 0x0000u
                    : round_scaled_u64_to_bf16(mm_abs_i64(v), (v < 0) ? -1 : 1, sc);
            }
        } else if (pw == 8u) {
            int128_s acc[8];
            for (uint32_t p = 0u; p < 8u; p++) acc[p] = i128_zero();
            if (num_sp == 1u) {
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    uint32_t pcnt = pl->pos_count;
                    uint32_t ncnt = pl->slot_count - pcnt;
                    const uint16_t * __restrict sl_pos = plan->csd_slots_u16 + pl->slot_start;
                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
#if MM_HAS_SSE2_I64
                    __m128i s01 = _mm_setzero_si128();
                    __m128i s23 = _mm_setzero_si128();
                    __m128i s45 = _mm_setzero_si128();
                    __m128i s67 = _mm_setzero_si128();
                    for (uint32_t k = 0u; k < pcnt; k++) {
                        const __m128i *tv = (const __m128i *)(t4_panel + ((size_t)sl_pos[k] << 3));
                        s01 = _mm_add_epi64(s01, _mm_load_si128(tv + 0));
                        s23 = _mm_add_epi64(s23, _mm_load_si128(tv + 1));
                        s45 = _mm_add_epi64(s45, _mm_load_si128(tv + 2));
                        s67 = _mm_add_epi64(s67, _mm_load_si128(tv + 3));
                    }
                    for (uint32_t k = 0u; k < ncnt; k++) {
                        const __m128i *tv = (const __m128i *)(t4_panel + ((size_t)sl_neg[k] << 3));
                        s01 = _mm_sub_epi64(s01, _mm_load_si128(tv + 0));
                        s23 = _mm_sub_epi64(s23, _mm_load_si128(tv + 1));
                        s45 = _mm_sub_epi64(s45, _mm_load_si128(tv + 2));
                        s67 = _mm_sub_epi64(s67, _mm_load_si128(tv + 3));
                    }
                    int64_t sv[8];
                    _mm_storeu_si128((__m128i *)(sv + 0), s01);
                    _mm_storeu_si128((__m128i *)(sv + 2), s23);
                    _mm_storeu_si128((__m128i *)(sv + 4), s45);
                    _mm_storeu_si128((__m128i *)(sv + 6), s67);
#else
                    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    int64_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                    for (uint32_t k = 0u; k < pcnt; k++) {
                        const int64_t * __restrict tv = t4_panel + ((size_t)sl_pos[k] << 3);
                        s0 += tv[0]; s1 += tv[1]; s2 += tv[2]; s3 += tv[3];
                        s4 += tv[4]; s5 += tv[5]; s6 += tv[6]; s7 += tv[7];
                    }
                    for (uint32_t k = 0u; k < ncnt; k++) {
                        const int64_t * __restrict tv = t4_panel + ((size_t)sl_neg[k] << 3);
                        s0 -= tv[0]; s1 -= tv[1]; s2 -= tv[2]; s3 -= tv[3];
                        s4 -= tv[4]; s5 -= tv[5]; s6 -= tv[6]; s7 -= tv[7];
                    }
                    int64_t sv[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
#endif
                    uint32_t sh = pl->shift_to_next;
                    for (uint32_t p = 0u; p < 8u; p++) {
                        acc[p] = i128_add(acc[p], i128_from_i64(sv[p]));
                        if (sh > 0u) acc[p] = i128_shl_lt128_branchless(acc[p], sh);
                    }
                }
            } else {
                const int64_t * __restrict pa_row = plane_acc + ((size_t)(crow->item_start - rt_p0) << 3);
                for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                    const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                    const int64_t * __restrict sv = pa_row + ((size_t)pi << 3);
                    uint32_t sh = pl->shift_to_next;
                    for (uint32_t p = 0u; p < 8u; p++) {
                        acc[p] = i128_add(acc[p], i128_from_i64(sv[p]));
                        if (sh > 0u) acc[p] = i128_shl_lt128_branchless(acc[p], sh);
                    }
                }
            }
            for (uint32_t p = 0u; p < 8u; p++) {
                uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                if (count_ops && (acc[p].lo != 0u || acc[p].hi != 0) && sc > 0u) (*io_fin_sh)++;
                bank_out[(size_t)(d0 + p) * M + r] = round_scaled_i128_to_bf16(acc[p], sc);
            }
        } else {
            int128_s acc[MM_T4_PANEL_DRIVES];
            for (uint32_t p = 0u; p < pw; p++) acc[p] = i128_zero();
            for (uint32_t pi = 0u; pi < crow->item_count; pi++) {
                const csd_plane *pl = &plan->csd_planes[crow->item_start + pi];
                int64_t sv[MM_T4_PANEL_DRIVES];
                if (num_sp == 1u) {
                    uint32_t pcnt = pl->pos_count;
                    uint32_t ncnt = pl->slot_count - pcnt;
                    for (uint32_t p = 0u; p < pw; p++) sv[p] = 0;
                    const uint16_t * __restrict sl_pos = plan->csd_slots_u16 + pl->slot_start;
                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                    for (uint32_t k = 0u; k < pcnt; k++) {
                        const int64_t * __restrict tv = t4_panel + (size_t)sl_pos[k] * pw;
                        for (uint32_t p = 0u; p < pw; p++) sv[p] += tv[p];
                    }
                    for (uint32_t k = 0u; k < ncnt; k++) {
                        const int64_t * __restrict tv = t4_panel + (size_t)sl_neg[k] * pw;
                        for (uint32_t p = 0u; p < pw; p++) sv[p] -= tv[p];
                    }
                } else {
                    const int64_t * __restrict pv = plane_acc + (size_t)((crow->item_start - rt_p0) + pi) * pw;
                    for (uint32_t p = 0u; p < pw; p++) sv[p] = pv[p];
                }
                uint32_t sh = pl->shift_to_next;
                for (uint32_t p = 0u; p < pw; p++) {
                    acc[p] = i128_add(acc[p], i128_from_i64(sv[p]));
                    if (sh > 0u) acc[p] = i128_shl(acc[p], sh);
                }
            }
            for (uint32_t p = 0u; p < pw; p++) {
                uint32_t sc = (uint32_t)crow->e_min + (uint32_t)drv_s_min[d0 + p];
                if (count_ops && (acc[p].lo != 0u || acc[p].hi != 0) && sc > 0u) (*io_fin_sh)++;
                bank_out[(size_t)(d0 + p) * M + r] = round_scaled_i128_to_bf16(acc[p], sc);
            }
        }
    }
}

MM_API int bf16_shared_ternary_horner_t4_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    /* L2-resident 8-drive panel streaming with 40-entry canonical positive T4 table,
     * branchless split +/- uint16_t slot sweeps, 64-byte cache-line alignment, and
     * 128-row L2-tiled sub-panel accumulation (~150 KB plane_acc + 320 KB active sub-panel). */
    if (!plan || plan->method != MM_BF16_SHARED_TERNARY_HORNER_T4 ||
        !drives_row_major || !bank_outputs || num_drives == 0u) {
        return MM_BAD_ARGUMENT;
    }
    if (num_drives == 1u || !plan->has_nonempty_row) {
        return run_bf16_method_drives(
            MM_BF16_SHARED_TERNARY_HORNER_T4, plan, num_drives, drives_row_major, bank_outputs, counters
        );
    }

    uint32_t N = plan->columns;
    uint32_t nb4 = (N + 3u) / 4u;
    uint32_t chunk_blocks = plan->t4_chunk_blocks;
    uint32_t num_sp = plan->t4_num_subpanels;
    uint32_t plane_headroom_bits = mm_ceil_log2_u32(N + 4u);

    uint16_t *drv_s_min    = (uint16_t *)malloc((size_t)num_drives * sizeof(uint16_t));
    uint32_t *drv_mag_bits = (uint32_t *)malloc((size_t)num_drives * sizeof(uint32_t));
    if (!drv_s_min || !drv_mag_bits) {
        free(drv_s_min);
        free(drv_mag_bits);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t total_nz_words = 0u;
    int all_panel_eligible = 1;
    for (uint32_t d = 0u; d < num_drives; d++) {
        const uint16_t *in_row = drives_row_major + (size_t)d * N;
        uint16_t s_min = 0xFFFFu;
        uint32_t s_max_top = 0u;
        uint64_t nz_cnt = 0u;
        for (uint32_t j = 0u; j < N; j++) {
            int32_t sgn; uint8_t odd; uint16_t sh;
            int st = bf16_decode(in_row[j], &sgn, &odd, &sh);
            if (st != MM_OK) {
                free(drv_s_min);
                free(drv_mag_bits);
                return st;
            }
            if (sgn != 0) {
                nz_cnt++;
                if (sh < s_min) s_min = sh;
                uint32_t top = (uint32_t)sh + mm_bitlen64((uint64_t)odd);
                if (top > s_max_top) s_max_top = top;
            }
        }
        if (nz_cnt == 0u) {
            all_panel_eligible = 0;
            drv_s_min[d] = 0u;
            drv_mag_bits[d] = 0u;
        } else {
            uint32_t mb = s_max_top - (uint32_t)s_min;
            drv_s_min[d] = s_min;
            drv_mag_bits[d] = mb;
            total_nz_words += nz_cnt;
            if (mb > 59u ||
                (mb + plane_headroom_bits) > 62u ||
                (mb + plan->max_nonempty_row_extra) > 126u) {
                all_panel_eligible = 0;
            }
        }
    }

    if (!all_panel_eligible) {
        free(drv_s_min);
        free(drv_mag_bits);
        return run_bf16_method_drives(
            MM_BF16_SHARED_TERNARY_HORNER_T4, plan, num_drives, drives_row_major, bank_outputs, counters
        );
    }

    uint32_t max_pw = (num_drives < MM_T4_PANEL_DRIVES) ? num_drives : MM_T4_PANEL_DRIVES;
    int prebuild_all_sp = (num_sp == 1u || nb4 <= 2048u) ? 1 : 0;
    size_t chunk_slots = (size_t)chunk_blocks * MM_T4_POS_ENTRIES;
    size_t t4_blocks_alloc = prebuild_all_sp ? ((size_t)num_sp * (size_t)chunk_blocks) : (size_t)chunk_blocks;

    void *raw_x_panel  = malloc((size_t)N * (size_t)max_pw * sizeof(int64_t) + 64u);
    void *raw_t4_panel = malloc(t4_blocks_alloc * MM_T4_POS_ENTRIES * (size_t)max_pw * sizeof(int64_t) + 64u);
    void *raw_plane_acc = NULL;
    if (num_sp > 1u && plan->t4_max_rt_planes > 0u) {
        raw_plane_acc = malloc((size_t)plan->t4_max_rt_planes * (size_t)max_pw * sizeof(int64_t) + 64u);
    }
    if (!raw_x_panel || !raw_t4_panel || (num_sp > 1u && plan->t4_max_rt_planes > 0u && !raw_plane_acc)) {
        free(raw_plane_acc);
        free(raw_x_panel);
        free(raw_t4_panel);
        free(drv_s_min);
        free(drv_mag_bits);
        return MM_ALLOCATION_FAILED;
    }
    int64_t *x_panel   = mm_align64_i64(raw_x_panel);
    int64_t *t4_panel  = mm_align64_i64(raw_t4_panel);
    int64_t *plane_acc = raw_plane_acc ? mm_align64_i64(raw_plane_acc) : NULL;

    int count_ops = (counters != NULL) ? 1 : 0;
    uint64_t c_grp_adds = 0u, c_tbl_reads = 0u, c_fold_adds = 0u;
    uint64_t c_align_sh = 0u, c_fin_sh = 0u, c_f64 = 0u, c_f128 = 0u;
    uint64_t peak_acc_bytes = 0u;

    for (uint32_t d0 = 0u; d0 < num_drives; d0 += MM_T4_PANEL_DRIVES) {
        uint32_t pw = ((num_drives - d0) < MM_T4_PANEL_DRIVES) ? (num_drives - d0) : MM_T4_PANEL_DRIVES;
        uint32_t panel_max_mag = 0u;

        for (uint32_t p = 0u; p < pw; p++) {
            uint32_t d = d0 + p;
            uint16_t s_min = drv_s_min[d];
            if (drv_mag_bits[d] > panel_max_mag) panel_max_mag = drv_mag_bits[d];
            const uint16_t *in_row = drives_row_major + (size_t)d * N;
            for (uint32_t j = 0u; j < N; j++) {
                uint16_t w = in_row[j];
                uint32_t e = (w >> 7) & 0xFFu;
                uint32_t f = w & 0x7Fu;
                uint32_t mant = (e == 0u) ? f : (128u + f);
                if (mant == 0u) {
                    x_panel[(size_t)j * pw + p] = 0;
                } else {
                    uint32_t tz = mm_ctz32_nonzero(mant);
                    uint64_t odd = (uint64_t)(mant >> tz);
                    uint32_t sh = ((e == 0u) ? 0u : (e - 1u)) + tz;
                    int64_t mag = (int64_t)(odd << (sh - (uint32_t)s_min));
                    x_panel[(size_t)j * pw + p] = (w & 0x8000u) ? -mag : mag;
                }
            }
        }

        if (num_sp == 1u) {
            build_t4_pos40_subpanel_i64(x_panel, N, 0u, nb4, pw, t4_panel);
            for (uint32_t b = 0u; b < plan->num_banks; b++) {
                uint32_t M = plan->banks[b].num_rows;
                if (M == 0u) continue;
                eval_t4_horner_rows_panel(
                    plan, b, 0u, M, 0u, d0, pw, panel_max_mag,
                    drv_s_min, drv_mag_bits, t4_panel, NULL, bank_outputs[b],
                    count_ops, &c_grp_adds, &c_tbl_reads, &c_fold_adds,
                    &c_align_sh, &c_fin_sh, &c_f64, &c_f128, &peak_acc_bytes
                );
            }
        } else {
            if (prebuild_all_sp) {
                for (uint32_t sp_id = 0u; sp_id < num_sp; sp_id++) {
                    uint32_t blk0 = sp_id * chunk_blocks;
                    uint32_t cur_nb = ((nb4 - blk0) < chunk_blocks) ? (nb4 - blk0) : chunk_blocks;
                    build_t4_pos40_subpanel_i64(
                        x_panel, N, blk0, cur_nb, pw, t4_panel + (size_t)sp_id * chunk_slots * pw
                    );
                }
            }

            for (uint32_t b = 0u; b < plan->num_banks; b++) {
                const compiled_bank *bank = &plan->banks[b];
                if (bank->num_rows == 0u) continue;
                uint32_t rt0 = bank->rt_start;
                uint32_t rt_cnt = bank->rt_count;

                for (uint32_t lrt = 0u; lrt < rt_cnt; lrt++) {
                    uint32_t grt = rt0 + lrt;
                    uint32_t r0 = plan->t4_rt_row_start[grt];
                    uint32_t rcnt = plan->t4_rt_row_count[grt];
                    uint32_t rt_p0 = plan->t4_rt_plane_start[grt];
                    uint32_t rt_pcnt = plan->t4_rt_plane_count[grt];

                    if (rt_pcnt > 0u) {
                        for (uint32_t sp_id = 0u; sp_id < num_sp; sp_id++) {
                            const int64_t * __restrict t4_sp;
                            if (prebuild_all_sp) {
                                t4_sp = t4_panel + (size_t)sp_id * chunk_slots * pw;
                            } else {
                                uint32_t blk0 = sp_id * chunk_blocks;
                                uint32_t cur_nb = ((nb4 - blk0) < chunk_blocks) ? (nb4 - blk0) : chunk_blocks;
                                build_t4_pos40_subpanel_i64(x_panel, N, blk0, cur_nb, pw, t4_panel);
                                t4_sp = t4_panel;
                            }
                            const uint8_t  * __restrict cnts  = plan->t4_sp_counts + plan->t4_rt_sp_cnt_off[(size_t)grt * num_sp + sp_id];
                            const uint16_t * __restrict slots = plan->csd_slots_u16 + plan->t4_rt_sp_slot_off[(size_t)grt * num_sp + sp_id];
                            uint32_t spos = 0u;

                            if (pw == 8u) {
#if MM_HAS_SSE2_I64
                                if (sp_id == 0u) {
                                    for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                        uint32_t pcnt = cnts[2u * lpi + 0u];
                                        uint32_t ncnt = cnts[2u * lpi + 1u];
                                        __m128i *pa = (__m128i *)(plane_acc + ((size_t)lpi << 3));
                                        __m128i s01 = _mm_setzero_si128();
                                        __m128i s23 = _mm_setzero_si128();
                                        __m128i s45 = _mm_setzero_si128();
                                        __m128i s67 = _mm_setzero_si128();
                                        const uint16_t * __restrict sl_pos = slots + spos;
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            const __m128i *tv = (const __m128i *)(t4_sp + ((size_t)sl_pos[k] << 3));
                                            s01 = _mm_add_epi64(s01, _mm_load_si128(tv + 0));
                                            s23 = _mm_add_epi64(s23, _mm_load_si128(tv + 1));
                                            s45 = _mm_add_epi64(s45, _mm_load_si128(tv + 2));
                                            s67 = _mm_add_epi64(s67, _mm_load_si128(tv + 3));
                                        }
                                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            const __m128i *tv = (const __m128i *)(t4_sp + ((size_t)sl_neg[k] << 3));
                                            s01 = _mm_sub_epi64(s01, _mm_load_si128(tv + 0));
                                            s23 = _mm_sub_epi64(s23, _mm_load_si128(tv + 1));
                                            s45 = _mm_sub_epi64(s45, _mm_load_si128(tv + 2));
                                            s67 = _mm_sub_epi64(s67, _mm_load_si128(tv + 3));
                                        }
                                        _mm_store_si128(pa + 0, s01);
                                        _mm_store_si128(pa + 1, s23);
                                        _mm_store_si128(pa + 2, s45);
                                        _mm_store_si128(pa + 3, s67);
                                        spos += pcnt + ncnt;
                                    }
                                } else {
                                    for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                        uint32_t pcnt = cnts[2u * lpi + 0u];
                                        uint32_t ncnt = cnts[2u * lpi + 1u];
                                        if ((pcnt | ncnt) == 0u) continue;
                                        __m128i *pa = (__m128i *)(plane_acc + ((size_t)lpi << 3));
                                        __m128i s01 = _mm_load_si128(pa + 0);
                                        __m128i s23 = _mm_load_si128(pa + 1);
                                        __m128i s45 = _mm_load_si128(pa + 2);
                                        __m128i s67 = _mm_load_si128(pa + 3);
                                        const uint16_t * __restrict sl_pos = slots + spos;
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            const __m128i *tv = (const __m128i *)(t4_sp + ((size_t)sl_pos[k] << 3));
                                            s01 = _mm_add_epi64(s01, _mm_load_si128(tv + 0));
                                            s23 = _mm_add_epi64(s23, _mm_load_si128(tv + 1));
                                            s45 = _mm_add_epi64(s45, _mm_load_si128(tv + 2));
                                            s67 = _mm_add_epi64(s67, _mm_load_si128(tv + 3));
                                        }
                                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            const __m128i *tv = (const __m128i *)(t4_sp + ((size_t)sl_neg[k] << 3));
                                            s01 = _mm_sub_epi64(s01, _mm_load_si128(tv + 0));
                                            s23 = _mm_sub_epi64(s23, _mm_load_si128(tv + 1));
                                            s45 = _mm_sub_epi64(s45, _mm_load_si128(tv + 2));
                                            s67 = _mm_sub_epi64(s67, _mm_load_si128(tv + 3));
                                        }
                                        _mm_store_si128(pa + 0, s01);
                                        _mm_store_si128(pa + 1, s23);
                                        _mm_store_si128(pa + 2, s45);
                                        _mm_store_si128(pa + 3, s67);
                                        spos += pcnt + ncnt;
                                    }
                                }
#else
                                if (sp_id == 0u) {
                                    for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                        uint32_t pcnt = cnts[2u * lpi + 0u];
                                        uint32_t ncnt = cnts[2u * lpi + 1u];
                                        int64_t * __restrict pa = plane_acc + ((size_t)lpi << 3);
                                        int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                                        int64_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                                        const uint16_t * __restrict sl_pos = slots + spos;
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            const int64_t * __restrict tv = t4_sp + ((size_t)sl_pos[k] << 3);
                                            s0 += tv[0]; s1 += tv[1]; s2 += tv[2]; s3 += tv[3];
                                            s4 += tv[4]; s5 += tv[5]; s6 += tv[6]; s7 += tv[7];
                                        }
                                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            const int64_t * __restrict tv = t4_sp + ((size_t)sl_neg[k] << 3);
                                            s0 -= tv[0]; s1 -= tv[1]; s2 -= tv[2]; s3 -= tv[3];
                                            s4 -= tv[4]; s5 -= tv[5]; s6 -= tv[6]; s7 -= tv[7];
                                        }
                                        pa[0] = s0; pa[1] = s1; pa[2] = s2; pa[3] = s3;
                                        pa[4] = s4; pa[5] = s5; pa[6] = s6; pa[7] = s7;
                                        spos += pcnt + ncnt;
                                    }
                                } else {
                                    for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                        uint32_t pcnt = cnts[2u * lpi + 0u];
                                        uint32_t ncnt = cnts[2u * lpi + 1u];
                                        if ((pcnt | ncnt) == 0u) continue;
                                        int64_t * __restrict pa = plane_acc + ((size_t)lpi << 3);
                                        int64_t s0 = pa[0], s1 = pa[1], s2 = pa[2], s3 = pa[3];
                                        int64_t s4 = pa[4], s5 = pa[5], s6 = pa[6], s7 = pa[7];
                                        const uint16_t * __restrict sl_pos = slots + spos;
                                        for (uint32_t k = 0u; k < pcnt; k++) {
                                            const int64_t * __restrict tv = t4_sp + ((size_t)sl_pos[k] << 3);
                                            s0 += tv[0]; s1 += tv[1]; s2 += tv[2]; s3 += tv[3];
                                            s4 += tv[4]; s5 += tv[5]; s6 += tv[6]; s7 += tv[7];
                                        }
                                        const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                        for (uint32_t k = 0u; k < ncnt; k++) {
                                            const int64_t * __restrict tv = t4_sp + ((size_t)sl_neg[k] << 3);
                                            s0 -= tv[0]; s1 -= tv[1]; s2 -= tv[2]; s3 -= tv[3];
                                            s4 -= tv[4]; s5 -= tv[5]; s6 -= tv[6]; s7 -= tv[7];
                                        }
                                        pa[0] = s0; pa[1] = s1; pa[2] = s2; pa[3] = s3;
                                        pa[4] = s4; pa[5] = s5; pa[6] = s6; pa[7] = s7;
                                        spos += pcnt + ncnt;
                                    }
                                }
#endif
                            } else {
                                if (sp_id == 0u) {
                                    memset(plane_acc, 0, (size_t)rt_pcnt * (size_t)pw * sizeof(int64_t));
                                }
                                for (uint32_t lpi = 0u; lpi < rt_pcnt; lpi++) {
                                    uint32_t pcnt = cnts[2u * lpi + 0u];
                                    uint32_t ncnt = cnts[2u * lpi + 1u];
                                    if ((pcnt | ncnt) == 0u) continue;
                                    int64_t * __restrict pa = plane_acc + (size_t)lpi * pw;
                                    const uint16_t * __restrict sl_pos = slots + spos;
                                    for (uint32_t k = 0u; k < pcnt; k++) {
                                        const int64_t * __restrict tv = t4_sp + (size_t)sl_pos[k] * pw;
                                        for (uint32_t p = 0u; p < pw; p++) pa[p] += tv[p];
                                    }
                                    const uint16_t * __restrict sl_neg = sl_pos + pcnt;
                                    for (uint32_t k = 0u; k < ncnt; k++) {
                                        const int64_t * __restrict tv = t4_sp + (size_t)sl_neg[k] * pw;
                                        for (uint32_t p = 0u; p < pw; p++) pa[p] -= tv[p];
                                    }
                                    spos += pcnt + ncnt;
                                }
                            }
                        }
                    }

                    eval_t4_horner_rows_panel(
                        plan, b, r0, rcnt, rt_p0, d0, pw, panel_max_mag,
                        drv_s_min, drv_mag_bits, NULL, plane_acc, bank_outputs[b],
                        count_ops, &c_grp_adds, &c_tbl_reads, &c_fold_adds,
                        &c_align_sh, &c_fin_sh, &c_f64, &c_f128, &peak_acc_bytes
                    );
                }
            }
        }
    }

    if (counters) {
        uint64_t tbl_bytes = (uint64_t)chunk_blocks * (uint64_t)MM_T4_POS_ENTRIES * (uint64_t)max_pw * sizeof(int64_t);
        if (prebuild_all_sp) {
            tbl_bytes = (uint64_t)nb4 * (uint64_t)MM_T4_POS_ENTRIES * (uint64_t)max_pw * sizeof(int64_t);
        }
        counters->input_words_decoded += (uint64_t)N * (uint64_t)num_drives;
        counters->input_nonzero_words += total_nz_words;
        counters->shared_precompute_additions += (uint64_t)nb4 * 36ULL * (uint64_t)num_drives;
        if (tbl_bytes > counters->shared_table_allocated_bytes) {
            counters->shared_table_allocated_bytes = tbl_bytes;
        }
        counters->group_or_plane_additions += c_grp_adds;
        counters->table_or_dag_reads += c_tbl_reads;
        counters->alignment_shifts += c_align_sh;
        counters->suffix_or_fold_additions += c_fold_adds;
        counters->final_scale_shifts += c_fin_sh;
        counters->rows_fast64 += c_f64;
        counters->rows_fast128 += c_f128;
        if (peak_acc_bytes > counters->peak_live_accumulator_bytes) {
            counters->peak_live_accumulator_bytes = peak_acc_bytes;
        }
        counters->architectural_worst_case_state_bytes = 2ULL * 72ULL;
    }

    free(raw_plane_acc);
    free(raw_x_panel);
    free(raw_t4_panel);
    free(drv_s_min);
    free(drv_mag_bits);
    return MM_OK;
}


/* Recovery experiment: isolate exceptional drives instead of abandoning panel
 * reuse for every drive. Existing APIs remain unchanged. Non-NULL counters
 * deliberately select the unchanged reference execution and its exact counters;
 * this new experiment's timed path is the NULL-counter path. */
static int mm_bf16_partition_reference(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4) {
        return bf16_shared_ternary_horner_t4_c11(plan, num_drives, drives_row_major, bank_outputs, counters);
    }
    return bf16_exact_per_cell_fast_c11(plan, num_drives, drives_row_major, bank_outputs, counters);
}

static int mm_bf16_partition_drives(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (!plan || !drives_row_major || !bank_outputs || num_drives == 0u ||
        (plan->method != MM_BF16_SHARED_TERNARY_HORNER_T4 &&
         plan->method != MM_BF16_EXACT_PER_CELL_FAST)) return MM_BAD_ARGUMENT;
    if (counters || num_drives == 1u || !plan->has_nonempty_row) {
        return mm_bf16_partition_reference(plan, num_drives, drives_row_major, bank_outputs, counters);
    }
    for (uint32_t b = 0u; b < plan->num_banks; b++) {
        if (plan->banks[b].num_rows > 0u && !bank_outputs[b]) return MM_BAD_ARGUMENT;
    }

    uint32_t N = plan->columns;
    uint32_t plane_headroom_bits = mm_ceil_log2_u32(N + 4u);
    uint8_t *kind = (uint8_t *)malloc((size_t)num_drives);
    uint32_t *eligible_index = (uint32_t *)malloc((size_t)num_drives * sizeof(uint32_t));
    if (!kind || !eligible_index) {
        free(kind); free(eligible_index);
        return MM_ALLOCATION_FAILED;
    }
    uint32_t eligible_count = 0u;
    uint32_t zero_count = 0u;
    /* Decode every input before executing any output, preserving rejection of
     * nonfinite inputs. These are exactly the existing per-drive certificates. */
    for (uint32_t d = 0u; d < num_drives; d++) {
        uint16_t s_min = 0xFFFFu;
        uint32_t s_max_top = 0u;
        uint32_t nz_count = 0u;
        const uint16_t *in_row = drives_row_major + (size_t)d * N;
        for (uint32_t j = 0u; j < N; j++) {
            int32_t sgn; uint8_t odd; uint16_t sh;
            int st = bf16_decode(in_row[j], &sgn, &odd, &sh);
            if (st != MM_OK) {
                free(kind); free(eligible_index);
                return st;
            }
            if (sgn != 0) {
                nz_count++;
                if (sh < s_min) s_min = sh;
                uint32_t top = (uint32_t)sh + mm_bitlen64((uint64_t)odd);
                if (top > s_max_top) s_max_top = top;
            }
        }
        if (nz_count == 0u) {
            kind[d] = 0u;
            zero_count++;
        } else {
            uint32_t mb = s_max_top - (uint32_t)s_min;
            int fits = mb <= 59u && mb + plan->max_nonempty_row_extra <= 126u;
            if (plan->method == MM_BF16_SHARED_TERNARY_HORNER_T4 &&
                mb + plane_headroom_bits > 62u) fits = 0;
            kind[d] = fits ? 1u : 2u;
            if (fits) eligible_index[eligible_count++] = d;
        }
    }
    if (eligible_count == num_drives || (eligible_count == 0u && zero_count < num_drives)) {
        free(kind); free(eligible_index);
        return mm_bf16_partition_reference(plan, num_drives, drives_row_major, bank_outputs, NULL);
    }

    uint16_t *packed_drives = NULL;
    uint16_t *packed_storage = NULL;
    uint16_t **packed_outputs = (uint16_t **)malloc((size_t)plan->num_banks * sizeof(uint16_t *));
    uint16_t **single_outputs = (uint16_t **)malloc((size_t)plan->num_banks * sizeof(uint16_t *));
    if (!packed_outputs || !single_outputs) {
        free(kind); free(eligible_index); free(packed_outputs); free(single_outputs);
        return MM_ALLOCATION_FAILED;
    }
    if (eligible_count > 0u) {
        if ((size_t)N > SIZE_MAX / sizeof(uint16_t) / (size_t)eligible_count ||
            (size_t)plan->total_rows > SIZE_MAX / sizeof(uint16_t) / (size_t)eligible_count) {
            free(kind); free(eligible_index); free(packed_outputs); free(single_outputs);
            return MM_ALLOCATION_FAILED;
        }
        packed_drives = (uint16_t *)malloc((size_t)eligible_count * N * sizeof(uint16_t));
        packed_storage = (uint16_t *)malloc((size_t)eligible_count * plan->total_rows * sizeof(uint16_t));
        if (!packed_drives || !packed_storage) {
            free(kind); free(eligible_index); free(packed_outputs); free(single_outputs);
            free(packed_drives); free(packed_storage);
            return MM_ALLOCATION_FAILED;
        }
        for (uint32_t i = 0u; i < eligible_count; i++) {
            memcpy(packed_drives + (size_t)i * N,
                   drives_row_major + (size_t)eligible_index[i] * N,
                   (size_t)N * sizeof(uint16_t));
        }
        size_t offset = 0u;
        for (uint32_t b = 0u; b < plan->num_banks; b++) {
            packed_outputs[b] = packed_storage + offset;
            offset += (size_t)eligible_count * plan->banks[b].num_rows;
        }
        int st = mm_bf16_partition_reference(plan, eligible_count, packed_drives, packed_outputs, NULL);
        if (st != MM_OK) {
            free(kind); free(eligible_index); free(packed_outputs); free(single_outputs);
            free(packed_drives); free(packed_storage);
            return st;
        }
    }

    int status = MM_OK;
    for (uint32_t d = 0u; d < num_drives; d++) {
        if (kind[d] == 1u) continue;
        for (uint32_t b = 0u; b < plan->num_banks; b++) {
            uint32_t M = plan->banks[b].num_rows;
            single_outputs[b] = M > 0u ? bank_outputs[b] + (size_t)d * M : bank_outputs[b];
            if (kind[d] == 0u && M > 0u) memset(single_outputs[b], 0, (size_t)M * sizeof(uint16_t));
        }
        if (kind[d] == 2u) {
            status = mm_bf16_partition_reference(plan, 1u, drives_row_major + (size_t)d * N, single_outputs, NULL);
            if (status != MM_OK) break;
        }
    }
    if (status == MM_OK) {
        for (uint32_t b = 0u; b < plan->num_banks; b++) {
            uint32_t M = plan->banks[b].num_rows;
            if (M == 0u) continue;
            for (uint32_t i = 0u; i < eligible_count; i++) {
                memcpy(bank_outputs[b] + (size_t)eligible_index[i] * M,
                       packed_outputs[b] + (size_t)i * M, (size_t)M * sizeof(uint16_t));
            }
        }
    }
    free(kind); free(eligible_index); free(packed_outputs); free(single_outputs);
    free(packed_drives); free(packed_storage);
    return status;
}

MM_API int bf16_shared_ternary_horner_t4_partitioned_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (!plan || plan->method != MM_BF16_SHARED_TERNARY_HORNER_T4) return MM_BAD_ARGUMENT;
    return mm_bf16_partition_drives(plan, num_drives, drives_row_major, bank_outputs, counters);
}

MM_API int bf16_exact_per_cell_fast_partitioned_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (!plan || plan->method != MM_BF16_EXACT_PER_CELL_FAST) return MM_BAD_ARGUMENT;
    return mm_bf16_partition_drives(plan, num_drives, drives_row_major, bank_outputs, counters);
}

/* ---------- Method 5: Sequential Floating-Point FMA Baselines ---------- */

/* ---------- Method 5: Sequential Floating-Point FMA Baselines ---------- */

static float bf16_bits_to_fp32(uint16_t w) {
    uint32_t u = ((uint32_t)w) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u); /* Quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

/* Convert normal/Inf/NaN binary64 bit pattern directly to BF16 round-to-nearest-even */
static uint16_t double_bits_to_bf16_rne(uint64_t u) {
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000ULL);
    int32_t exp_d = (int32_t)((u >> 52) & 0x7FFULL);
    uint64_t frac52 = u & 0xFFFFFFFFFFFFFULL;

    if (exp_d == 0x7FF) {
        if (frac52 != 0ULL) return (uint16_t)(sign | 0x7FC0u); /* Quiet NaN */
        return (uint16_t)(sign | 0x7F80u);                     /* +/-Inf */
    }
    if (exp_d == 0) {
        return sign; /* +/-0 or < 2^-1022 */
    }

    int32_t exp2 = exp_d - 1023;
    uint64_t mant53 = (1ULL << 52) | frac52;

    if (exp2 > 127) {
        return (uint16_t)(sign | 0x7F80u);
    }
    if (exp2 >= -126) {
        uint32_t sig8 = (uint32_t)(mant53 >> 45);
        uint64_t rem45 = mant53 & ((1ULL << 45) - 1ULL);
        uint64_t half45 = 1ULL << 44;
        if (rem45 > half45 || (rem45 == half45 && (sig8 & 1u) != 0u)) {
            sig8++;
        }
        int32_t biased_e = exp2 + 127;
        if (sig8 >= 256u) {
            sig8 >>= 1;
            biased_e++;
            if (biased_e >= 255) return (uint16_t)(sign | 0x7F80u);
        }
        return (uint16_t)(sign | ((uint16_t)biased_e << 7) | (uint16_t)(sig8 & 0x7Fu));
    }

    /* BF16 subnormal range (exp2 < -126) */
    int32_t rsh = 45 + (-126 - exp2); /* >= 46 */
    if (rsh > 53) {
        return sign;
    }
    uint32_t frac = (rsh == 53) ? 0u : (uint32_t)(mant53 >> rsh);
    uint64_t half = 1ULL << (rsh - 1);
    uint64_t mask = (rsh == 53) ? ((1ULL << 53) - 1ULL) : ((1ULL << rsh) - 1ULL);
    uint64_t rem = mant53 & mask;
    if (rem > half || (rem == half && (frac & 1u) != 0u)) {
        frac++;
    }
    if (frac >= 128u) {
        return (uint16_t)(sign | (1u << 7));
    }
    return (uint16_t)(sign | (uint16_t)frac);
}

/* Exact single-rounded fused BF16 FMA: round_bf16_rne(w * x + acc) with zero double-rounding.
 * Product p = (double)w * (double)x is 16-bit exact in IEEE-754 binary64; TwoSum + Boldo-Melquiond
 * round-to-odd guarantees bit-exact single rounding across all finite BF16 triples (including
 * extreme exponent gaps > 53 bits where plain binary64 addition would otherwise double-round). */
static uint16_t bf16_single_round_fma_step(double wd, double xd, uint16_t acc_bf16) {
    double ad = (double)bf16_bits_to_fp32(acc_bf16);
    if (!isfinite(wd) || !isfinite(xd) || !isfinite(ad)) {
        double special = wd * xd + ad;
        uint64_t su;
        memcpy(&su, &special, sizeof(su));
        return double_bits_to_bf16_rne(su);
    }
    double p = wd * xd;
    double s = p + ad;
    uint64_t u;
    memcpy(&u, &s, sizeof(u));
    if (s == 0.0) {
        return (uint16_t)((u >> 48) & 0x8000ULL);
    }
    double err = (fabs(p) >= fabs(ad)) ? ((p - s) + ad) : ((ad - s) + p);
    if (err != 0.0 && (u & 1ULL) == 0ULL) {
        int same_sign = ((s > 0.0 && err > 0.0) || (s < 0.0 && err < 0.0));
        u = same_sign ? (u + 1ULL) : (u - 1ULL);
    }
    return double_bits_to_bf16_rne(u);
}

MM_API int seq_bf16_fma_single_round(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (num_banks == 0u || !bank_rows || columns == 0u || !bank_weights ||
        num_drives == 0u || !drives_row_major || !bank_outputs) {
        return MM_BAD_ARGUMENT;
    }

    double *x_d = (double *)malloc((size_t)columns * sizeof(double));
    if (!x_d) return MM_ALLOCATION_FAILED;

    uint64_t total_rows = 0u;
    for (uint32_t b = 0u; b < num_banks; b++) total_rows += bank_rows[b];

    for (uint32_t d = 0u; d < num_drives; d++) {
        const uint16_t *x_bf16 = drives_row_major + (size_t)d * columns;
        for (uint32_t c = 0u; c < columns; c++) {
            x_d[c] = (double)bf16_bits_to_fp32(x_bf16[c]);
        }
        for (uint32_t b = 0u; b < num_banks; b++) {
            uint32_t rows = bank_rows[b];
            const uint16_t *w_mat = bank_weights[b];
            uint16_t *out_vec = bank_outputs[b] + (size_t)d * rows;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint16_t * __restrict w_row = w_mat + (size_t)r * columns;
                uint16_t acc_bf16 = 0x0000u;
                for (uint32_t c = 0u; c < columns; c++) {
                    double wd = (double)bf16_bits_to_fp32(w_row[c]);
                    acc_bf16 = bf16_single_round_fma_step(wd, x_d[c], acc_bf16);
                }
                out_vec[r] = acc_bf16;
            }
        }
    }

    free(x_d);

    if (counters) {
        uint64_t fmas = total_rows * (uint64_t)columns * (uint64_t)num_drives;
        counters->input_words_decoded += (uint64_t)columns * (uint64_t)num_drives;
        counters->general_data_multiplications += fmas;
        counters->bin_or_horner_accumulations += fmas;
        counters->peak_live_accumulator_bytes = 2u;
        counters->architectural_worst_case_state_bytes = 2u;
    }
    return MM_OK;
}

MM_API int bf16_sequential_float_fma_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    return seq_bf16_fma_single_round(
        num_banks, bank_rows, columns, bank_weights, num_drives, drives_row_major, bank_outputs, counters
    );
}

MM_API int bf16_sequential_fp32_fma_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
) {
    if (num_banks == 0u || !bank_rows || columns == 0u || !bank_weights ||
        num_drives == 0u || !drives_row_major || !bank_outputs) {
        return MM_BAD_ARGUMENT;
    }

    float *x_f = (float *)malloc((size_t)columns * sizeof(float));
    if (!x_f) return MM_ALLOCATION_FAILED;

    uint64_t total_rows = 0u;
    for (uint32_t b = 0u; b < num_banks; b++) total_rows += bank_rows[b];

    for (uint32_t d = 0u; d < num_drives; d++) {
        const uint16_t *x_bf16 = drives_row_major + (size_t)d * columns;
        for (uint32_t c = 0u; c < columns; c++) {
            x_f[c] = bf16_bits_to_fp32(x_bf16[c]);
        }
        for (uint32_t b = 0u; b < num_banks; b++) {
            uint32_t rows = bank_rows[b];
            const uint16_t *w_mat = bank_weights[b];
            uint16_t *out_vec = bank_outputs[b] + (size_t)d * rows;
            for (uint32_t r = 0u; r < rows; r++) {
                const uint16_t * __restrict w_row = w_mat + (size_t)r * columns;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < columns; c++) {
                    float wf = bf16_bits_to_fp32(w_row[c]);
                    acc = fmaf(wf, x_f[c], acc);
                }
                out_vec[r] = fp32_to_bf16_rne(acc);
            }
        }
    }

    free(x_f);

    if (counters) {
        uint64_t fmas = total_rows * (uint64_t)columns * (uint64_t)num_drives;
        counters->input_words_decoded += (uint64_t)columns * (uint64_t)num_drives;
        counters->general_data_multiplications += fmas;
        counters->bin_or_horner_accumulations += fmas;
        counters->peak_live_accumulator_bytes = 4u;
        counters->architectural_worst_case_state_bytes = 4u;
    }
    return MM_OK;
}

/* =========================================================================
 * Recovered T5 CPU implementation: compact plans and contiguous column panels
 *
 * This section is appended to matrix_minimal.c.  The historical T5 API above
 * remains unchanged.  Table recurrences, grouped signed sums and unsigned-bit
 * Horner shifts perform no general multiplication of matrix values.
 * ========================================================================= */

#ifndef MM_T5_CPU_USE_I16_TABLE
#define MM_T5_CPU_USE_I16_TABLE 1
#endif

#ifndef MM_T5_CPU_SUBPANEL_BLOCKS
#define MM_T5_CPU_SUBPANEL_BLOCKS 64
#endif
#if MM_T5_CPU_SUBPANEL_BLOCKS < 0 || MM_T5_CPU_SUBPANEL_BLOCKS > 255
#error MM_T5_CPU_SUBPANEL_BLOCKS must be between 0 and 255
#endif

#if defined(_MSC_VER)
#define MM_T5_CPU_ALIGN64 __declspec(align(64))
#define MM_T5_CPU_RESTRICT __restrict
#else
#define MM_T5_CPU_ALIGN64 _Alignas(64)
#define MM_T5_CPU_RESTRICT restrict
#endif

typedef struct t5_cpu_plane_desc {
    uint32_t entry_start;
    uint32_t entry_count;
    uint32_t positive_count;
    uint8_t plane;
} t5_cpu_plane_desc;

struct CsdHornerT5CpuPlan {
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t n_inner;
    uint32_t num_blocks5;
    uint32_t max_a_bits;
    uint32_t num_planes;
    uint32_t num_entries;
    uint32_t planes_cap;
    uint32_t entries_cap;
    uint32_t offset_bytes;
    uint32_t subpanel_blocks;
    uint32_t num_subpanels;
    int64_t denominator;
    uint64_t naf_nonzero_trits;
    uint64_t table_adds_per_column;
    uint64_t between_adds_per_column;
    uint64_t shifts_per_column;
    uint64_t negations_per_column;
    uint64_t compiler_scratch_bytes;
    t5_bank_desc *banks;
    t5_row_desc *rows;
    t5_cpu_plane_desc *planes;
    uint32_t *offsets32;
    uint64_t *offsets64;
    uint16_t *offsets16;
    uint8_t *subpanel_positive;
    uint8_t *subpanel_negative;
    uint32_t *subpanel_entry_start;
    uint32_t *plane_first_subpanel;
};

static uint64_t t5_cpu_offset(const CsdHornerT5CpuPlan *plan, uint32_t index) {
    return plan->offsets32 ? (uint64_t)plan->offsets32[index] : plan->offsets64[index];
}

static int t5_cpu_allocation_fits(uint64_t count, uint64_t element_bytes) {
    return element_bytes != 0u && count <= (uint64_t)SIZE_MAX / element_bytes;
}

static int t5_cpu_grow_offsets(CsdHornerT5CpuPlan *plan, uint32_t need) {
    if (need <= plan->entries_cap) return MM_OK;
    uint32_t cap = plan->entries_cap ? plan->entries_cap : 256u;
    while (cap < need) {
        if (cap > UINT32_MAX / 2u) { cap = need; break; }
        cap *= 2u;
    }
    if ((uint64_t)cap > (uint64_t)SIZE_MAX / plan->offset_bytes) return MM_ALLOCATION_FAILED;
    size_t bytes = (size_t)cap * plan->offset_bytes;
    if (plan->offset_bytes == 4u) {
        uint32_t *next = (uint32_t *)realloc(plan->offsets32, bytes);
        if (!next) return MM_ALLOCATION_FAILED;
        plan->offsets32 = next;
    } else {
        uint64_t *next = (uint64_t *)realloc(plan->offsets64, bytes);
        if (!next) return MM_ALLOCATION_FAILED;
        plan->offsets64 = next;
    }
    plan->entries_cap = cap;
    return MM_OK;
}

static int t5_cpu_grow_planes(CsdHornerT5CpuPlan *plan, uint32_t need) {
    if (need <= plan->planes_cap) return MM_OK;
    uint32_t cap = plan->planes_cap ? plan->planes_cap : 256u;
    while (cap < need) {
        if (cap > UINT32_MAX / 2u) { cap = need; break; }
        cap *= 2u;
    }
    if (!t5_cpu_allocation_fits(cap, sizeof(t5_cpu_plane_desc))) return MM_ALLOCATION_FAILED;
    t5_cpu_plane_desc *next = (t5_cpu_plane_desc *)realloc(
        plan->planes, (size_t)cap * sizeof(t5_cpu_plane_desc));
    if (!next) return MM_ALLOCATION_FAILED;
    plan->planes = next;
    plan->planes_cap = cap;
    return MM_OK;
}

/* The optional second packing stage runs once during admission.  It keeps the
 * validated v2 plan if temporary allocation is unavailable.  The successful
 * representation streams one K-subpanel, all global planes, then the next
 * subpanel; table addresses are local uint16 offsets.  A global plane is seeded
 * only at its first occupied subpanel, preserving exactly entries-planes adds.
 */
static void t5_cpu_pack_subpanels(CsdHornerT5CpuPlan *plan) {
#if MM_T5_CPU_SUBPANEL_BLOCKS == 0
    (void)plan;
#else
    const uint32_t blocks = MM_T5_CPU_SUBPANEL_BLOCKS;
    if (plan->num_blocks5 <= blocks || !plan->num_planes || !plan->num_entries ||
        plan->offset_bytes != 4u) return;
    uint32_t count = (plan->num_blocks5 - 1u) / blocks + 1u;
    uint64_t cells64 = (uint64_t)count * plan->num_planes;
    if (!t5_cpu_allocation_fits(cells64, 2u * sizeof(uint32_t)) ||
        !t5_cpu_allocation_fits(plan->num_planes, sizeof(uint32_t)) ||
        !t5_cpu_allocation_fits((uint64_t)count + 1u, sizeof(uint32_t)) ||
        !t5_cpu_allocation_fits(plan->num_entries, sizeof(uint16_t))) return;
    size_t cells = (size_t)cells64;
    uint8_t *positive = (uint8_t *)calloc(cells, sizeof(uint8_t));
    uint8_t *negative = (uint8_t *)calloc(cells, sizeof(uint8_t));
    uint32_t *first = (uint32_t *)malloc((size_t)plan->num_planes * sizeof(uint32_t));
    uint32_t *starts = (uint32_t *)malloc(((size_t)count + 1u) * sizeof(uint32_t));
    uint32_t *cursor = (uint32_t *)malloc(cells * 2u * sizeof(uint32_t));
    uint16_t *packed = (uint16_t *)malloc((size_t)plan->num_entries * sizeof(uint16_t));
    if (!positive || !negative || !first || !starts || !cursor || !packed) {
        free(positive); free(negative); free(first); free(starts); free(cursor); free(packed);
        return;
    }
    memset(first, 0xff, (size_t)plan->num_planes * sizeof(uint32_t));
    for (uint32_t gp = 0u; gp < plan->num_planes; gp++) {
        const t5_cpu_plane_desc *pd = &plan->planes[gp];
        uint32_t positive_end = pd->entry_start + pd->positive_count;
        uint32_t end = pd->entry_start + pd->entry_count;
        for (uint32_t ei = pd->entry_start; ei < end; ei++) {
            uint32_t block = plan->offsets32[ei] / 122u;
            uint32_t sp = block / blocks;
            size_t cell = (size_t)sp * plan->num_planes + gp;
            if (ei < positive_end) positive[cell]++;
            else negative[cell]++;
        }
    }
    uint32_t total = 0u;
    uint64_t first_negations = 0u;
    for (uint32_t sp = 0u; sp < count; sp++) {
        starts[sp] = total;
        for (uint32_t gp = 0u; gp < plan->num_planes; gp++) {
            size_t cell = (size_t)sp * plan->num_planes + gp;
            uint32_t pc = positive[cell], nc = negative[cell];
            cursor[cell] = total;
            cursor[cells + cell] = total + pc;
            total += pc + nc;
            if ((pc || nc) && first[gp] == UINT32_MAX) {
                first[gp] = sp;
                if (!pc) first_negations++;
            }
        }
    }
    starts[count] = total;
    for (uint32_t gp = 0u; gp < plan->num_planes; gp++) {
        const t5_cpu_plane_desc *pd = &plan->planes[gp];
        uint32_t positive_end = pd->entry_start + pd->positive_count;
        uint32_t end = pd->entry_start + pd->entry_count;
        for (uint32_t ei = pd->entry_start; ei < end; ei++) {
            uint32_t offset = plan->offsets32[ei];
            uint32_t block = offset / 122u;
            uint32_t code = offset % 122u;
            uint32_t sp = block / blocks;
            uint32_t local = block - sp * blocks;
            size_t cell = (size_t)sp * plan->num_planes + gp;
            size_t selected = ei < positive_end ? cell : cells + cell;
            packed[cursor[selected]++] = (uint16_t)(local * 122u + code);
        }
    }
    uint64_t scratch = (uint64_t)plan->entries_cap * sizeof(uint32_t)
        + (uint64_t)cells * 2u * sizeof(uint32_t);
    if (scratch > plan->compiler_scratch_bytes) plan->compiler_scratch_bytes = scratch;
    free(cursor);
    free(plan->offsets32);
    plan->offsets32 = NULL;
    plan->offsets16 = packed;
    plan->subpanel_positive = positive;
    plan->subpanel_negative = negative;
    plan->subpanel_entry_start = starts;
    plan->plane_first_subpanel = first;
    plan->subpanel_blocks = blocks;
    plan->num_subpanels = count;
    plan->offset_bytes = 2u;
    plan->entries_cap = plan->num_entries;
    plan->negations_per_column = first_negations;
#endif
}

MM_API void csd_horner_t5_cpu_plan_destroy_c11(CsdHornerT5CpuPlan *plan) {
    if (!plan) return;
    free(plan->banks);
    free(plan->rows);
    free(plan->planes);
    free(plan->offsets32);
    free(plan->offsets64);
    free(plan->offsets16);
    free(plan->subpanel_positive);
    free(plan->subpanel_negative);
    free(plan->subpanel_entry_start);
    free(plan->plane_first_subpanel);
    free(plan);
}

MM_API int csd_horner_t5_cpu_plan_create_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5CpuPlan **out_plan
) {
    if (!out_plan || !bank_rows || !bank_a_mats || num_banks == 0u ||
        n_inner == 0u || denominator <= 0) return MM_BAD_ARGUMENT;
    *out_plan = NULL;
    uint64_t total_rows = 0u;
    for (uint32_t b = 0u; b < num_banks; b++) {
        if (bank_rows[b] && !bank_a_mats[b]) return MM_BAD_ARGUMENT;
        if ((uint64_t)bank_rows[b] * n_inner > (uint64_t)SIZE_MAX / sizeof(int64_t)) return MM_BAD_ARGUMENT;
        total_rows += bank_rows[b];
        if (total_rows > (1ULL << 24)) return MM_BAD_ARGUMENT;
    }
    if (!total_rows) return MM_BAD_ARGUMENT;
    uint32_t nb5 = (n_inner - 1u) / 5u + 1u;
    if (!t5_cpu_allocation_fits(nb5, 66u * sizeof(int16_t))) return MM_ALLOCATION_FAILED;
    if (!t5_cpu_allocation_fits(num_banks, sizeof(t5_bank_desc)) ||
        !t5_cpu_allocation_fits(total_rows, sizeof(t5_row_desc))) return MM_ALLOCATION_FAILED;
    CsdHornerT5CpuPlan *plan = (CsdHornerT5CpuPlan *)calloc(1u, sizeof(*plan));
    if (!plan) return MM_ALLOCATION_FAILED;
    plan->num_banks = num_banks;
    plan->total_rows = (uint32_t)total_rows;
    plan->n_inner = n_inner;
    plan->num_blocks5 = nb5;
    plan->denominator = denominator;
    plan->compiler_scratch_bytes = (uint64_t)nb5 * 66u * sizeof(int16_t);
    plan->offset_bytes = ((uint64_t)nb5 * 122u <= (uint64_t)UINT32_MAX + 1u) ? 4u : 8u;
    plan->banks = (t5_bank_desc *)calloc(num_banks, sizeof(t5_bank_desc));
    plan->rows = (t5_row_desc *)calloc((size_t)total_rows, sizeof(t5_row_desc));
    int16_t *grid = (int16_t *)calloc((size_t)nb5 * 66u, sizeof(int16_t));
    if (!plan->banks || !plan->rows || !grid) {
        free(grid);
        csd_horner_t5_cpu_plan_destroy_c11(plan);
        return MM_ALLOCATION_FAILED;
    }

    uint64_t max_a = 0u;
    uint32_t global_row = 0u;
    uint8_t naf_plane[66];
    int8_t naf_sign[66];
    int st = MM_OK;
    for (uint32_t b = 0u; b < num_banks; b++) {
        plan->banks[b].row_start = global_row;
        plan->banks[b].num_rows = bank_rows[b];
        for (uint32_t r = 0u; r < bank_rows[b]; r++, global_row++) {
            const int64_t *ar = bank_a_mats[b] + (size_t)r * n_inner;
            uint64_t active_lo = 0u, active_hi = 0u;
            for (uint32_t k = 0u; k < n_inner; k++) {
                int64_t value = ar[k];
                if (!value) continue;
                uint64_t av = mm_abs_i64(value);
                if (av > max_a) max_a = av;
                uint32_t block = k / 5u;
                uint32_t place = k % 5u;
                int16_t trit_place = (int16_t)MM_T5_POW3[place];
                uint32_t nt = int64_to_naf_planes(value, naf_plane, naf_sign);
                plan->naf_nonzero_trits += nt;
                for (uint32_t t = 0u; t < nt; t++) {
                    uint32_t plane = naf_plane[t];
                    size_t index = (size_t)plane * nb5 + block;
                    grid[index] = (int16_t)(grid[index] + (naf_sign[t] > 0 ? trit_place : -trit_place));
                    if (plane < 64u) active_lo |= 1ULL << plane;
                    else active_hi |= 1ULL << (plane - 64u);
                }
            }
            t5_row_desc *row = &plan->rows[global_row];
            row->plane_start = plan->num_planes;
            uint32_t previous_plane = 0u;
            for (int32_t p = 65; p >= 0; p--) {
                uint32_t plane = (uint32_t)p;
                uint64_t occupied = plane < 64u ? ((active_lo >> plane) & 1u)
                    : ((active_hi >> (plane - 64u)) & 1u);
                if (!occupied) continue;
                int16_t *codes = grid + (size_t)plane * nb5;
                uint32_t begin = plan->num_entries;
                uint32_t positive = 0u, negative = 0u;
                for (uint32_t block = 0u; block < nb5; block++) {
                    if (codes[block] > 0) positive++;
                    else if (codes[block] < 0) negative++;
                }
                uint32_t count = positive + negative;
                if (!count) continue;
                if (count > UINT32_MAX - begin) { st = MM_ALLOCATION_FAILED; goto compile_failed; }
                st = t5_cpu_grow_offsets(plan, begin + count);
                if (st != MM_OK) goto compile_failed;
                uint32_t positive_cursor = begin;
                uint32_t negative_cursor = begin + positive;
                if (plan->offset_bytes == 4u) {
                    for (uint32_t block = 0u; block < nb5; block++) {
                        int16_t code = codes[block];
                        if (code > 0) plan->offsets32[positive_cursor++] = block * 122u + (uint16_t)code;
                        else if (code < 0) plan->offsets32[negative_cursor++] = block * 122u + (uint16_t)(-code);
                        codes[block] = 0;
                    }
                } else {
                    for (uint32_t block = 0u; block < nb5; block++) {
                        int16_t code = codes[block];
                        if (code > 0) plan->offsets64[positive_cursor++] = (uint64_t)block * 122u + (uint16_t)code;
                        else if (code < 0) plan->offsets64[negative_cursor++] = (uint64_t)block * 122u + (uint16_t)(-code);
                        codes[block] = 0;
                    }
                }
                plan->num_entries = begin + count;
                if (plan->num_planes == UINT32_MAX) { st = MM_ALLOCATION_FAILED; goto compile_failed; }
                st = t5_cpu_grow_planes(plan, plan->num_planes + 1u);
                if (st != MM_OK) goto compile_failed;
                t5_cpu_plane_desc *desc = &plan->planes[plan->num_planes++];
                desc->entry_start = begin;
                desc->entry_count = count;
                desc->positive_count = positive;
                desc->plane = (uint8_t)plane;
                if (!positive) plan->negations_per_column++;
                if (row->plane_count) {
                    plan->between_adds_per_column++;
                    plan->shifts_per_column++;
                }
                row->plane_count++;
                previous_plane = plane;
            }
            if (row->plane_count && previous_plane) plan->shifts_per_column++;
        }
    }
    free(grid);
    plan->max_a_bits = mm_bitlen64(max_a);
    for (uint32_t block = 0u; block < nb5; block++) {
        uint32_t start = block * 5u;
        uint32_t length = n_inner - start < 5u ? n_inner - start : 5u;
        plan->table_adds_per_column += (MM_T5_POW3[length] - 1u) / 2u - length;
    }
    if (plan->num_entries && plan->num_entries < plan->entries_cap) {
        size_t bytes = (size_t)plan->num_entries * plan->offset_bytes;
        if (plan->offset_bytes == 4u) {
            uint32_t *next = (uint32_t *)realloc(plan->offsets32, bytes);
            if (next) { plan->offsets32 = next; plan->entries_cap = plan->num_entries; }
        } else {
            uint64_t *next = (uint64_t *)realloc(plan->offsets64, bytes);
            if (next) { plan->offsets64 = next; plan->entries_cap = plan->num_entries; }
        }
    }
    if (plan->num_planes && plan->num_planes < plan->planes_cap) {
        t5_cpu_plane_desc *next = (t5_cpu_plane_desc *)realloc(
            plan->planes, (size_t)plan->num_planes * sizeof(t5_cpu_plane_desc));
        if (next) { plan->planes = next; plan->planes_cap = plan->num_planes; }
    }
    t5_cpu_pack_subpanels(plan);
    *out_plan = plan;
    return MM_OK;

compile_failed:
    free(grid);
    csd_horner_t5_cpu_plan_destroy_c11(plan);
    return st;
}

MM_API int csd_horner_t5_cpu_plan_info_c11(
    const CsdHornerT5CpuPlan *plan,
    mm_csd_t5_cpu_plan_info *info
) {
    if (!plan || !info) return MM_BAD_ARGUMENT;
    memset(info, 0, sizeof(*info));
    info->num_banks = plan->num_banks;
    info->total_rows = plan->total_rows;
    info->n_inner = plan->n_inner;
    info->num_blocks5 = plan->num_blocks5;
    info->num_planes = plan->num_planes;
    info->max_a_bits = plan->max_a_bits;
    info->offset_bytes = plan->offset_bytes;
    info->stored_block_codes = plan->num_entries;
    info->naf_nonzero_trits = plan->naf_nonzero_trits;
    info->requested_plan_bytes = sizeof(*plan)
        + (uint64_t)plan->num_banks * sizeof(t5_bank_desc)
        + (uint64_t)plan->total_rows * sizeof(t5_row_desc)
        + (uint64_t)plan->planes_cap * sizeof(t5_cpu_plane_desc)
        + (uint64_t)plan->entries_cap * plan->offset_bytes;
    if (plan->num_subpanels) {
        info->requested_plan_bytes += (uint64_t)plan->num_subpanels * plan->num_planes * 2u
            + ((uint64_t)plan->num_subpanels + 1u) * sizeof(uint32_t)
            + (uint64_t)plan->num_planes * sizeof(uint32_t);
    }
    info->compiler_scratch_bytes = plan->compiler_scratch_bytes;
    return MM_OK;
}

/* Narrow lanes use the same recurrence with different table/accumulator types.
 * At position j, h=3^j, all smaller positive codes 1..(h-1)/2 already exist.
 * T[h-u] = b[j]-T[u], T[h+u] = b[j]+T[u] fills the next positive range.
 * Full five-column blocks therefore need exactly 116 additions/subtractions.
 */
#define MM_T5_CPU_NARROW_WORKER(NAME, TABLE_T, ACC_T, UACC_T) \
static int NAME(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                const int64_t *MM_T5_CPU_RESTRICT b_mat, \
                int64_t *const *bank_out_mats, uint32_t panel, \
                TABLE_T *MM_T5_CPU_RESTRICT table, uint32_t column_begin) { \
    MM_T5_CPU_ALIGN64 ACC_T plane_acc[32]; \
    MM_T5_CPU_ALIGN64 ACC_T total[32]; \
    uint32_t column = column_begin; \
    while (column < p_cols) { \
        uint32_t lanes = p_cols - column < panel ? p_cols - column : panel; \
        for (uint32_t block = 0u; block < plan->num_blocks5; block++) { \
            uint32_t start = block * 5u; \
            uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u; \
            TABLE_T *bt = table + (size_t)block * 122u * panel; \
            for (uint32_t pos = 0u; pos < length; pos++) { \
                uint32_t h = MM_T5_POW3[pos]; \
                uint32_t smaller = (h - 1u) / 2u; \
                const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column; \
                TABLE_T *seed = bt + (size_t)h * panel; \
                for (uint32_t t = 0u; t < lanes; t++) seed[t] = (TABLE_T)input[t]; \
                for (uint32_t u = 1u; u <= smaller; u++) { \
                    const TABLE_T *prev = bt + (size_t)u * panel; \
                    TABLE_T *minus = bt + (size_t)(h - u) * panel; \
                    TABLE_T *plus = bt + (size_t)(h + u) * panel; \
                    for (uint32_t t = 0u; t < lanes; t++) { \
                        minus[t] = (TABLE_T)((ACC_T)seed[t] - (ACC_T)prev[t]); \
                        plus[t] = (TABLE_T)((ACC_T)seed[t] + (ACC_T)prev[t]); \
                    } \
                } \
            } \
        } \
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) { \
            uint32_t row_start = plan->banks[bank].row_start; \
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) { \
                const t5_row_desc *row = &plan->rows[row_start + r]; \
                uint32_t previous = 0u; \
                for (uint32_t t = 0u; t < lanes; t++) total[t] = 0; \
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) { \
                    const t5_cpu_plane_desc *pd = &plan->planes[row->plane_start + pi]; \
                    uint32_t begin = pd->entry_start; \
                    uint32_t positive_end = begin + pd->positive_count; \
                    uint32_t end = begin + pd->entry_count; \
                    const TABLE_T *first = table + (size_t)t5_cpu_offset(plan, begin) * panel; \
                    uint32_t positive_begin, negative_begin; \
                    if (pd->positive_count) { \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = (ACC_T)first[t]; \
                        positive_begin = begin + 1u; \
                        negative_begin = positive_end; \
                    } else { \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = -(ACC_T)first[t]; \
                        positive_begin = begin; \
                        negative_begin = begin + 1u; \
                    } \
                    for (uint32_t ei = positive_begin; ei < positive_end; ei++) { \
                        const TABLE_T *values = table + (size_t)t5_cpu_offset(plan, ei) * panel; \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] += (ACC_T)values[t]; \
                    } \
                    for (uint32_t ei = negative_begin; ei < end; ei++) { \
                        const TABLE_T *values = table + (size_t)t5_cpu_offset(plan, ei) * panel; \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] -= (ACC_T)values[t]; \
                    } \
                    if (pi == 0u) { \
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = plane_acc[t]; \
                    } else { \
                        uint32_t shift = previous - pd->plane; \
                        for (uint32_t t = 0u; t < lanes; t++) \
                            total[t] = (ACC_T)((UACC_T)total[t] << shift) + plane_acc[t]; \
                    } \
                    previous = pd->plane; \
                } \
                if (row->plane_count && previous) { \
                    for (uint32_t t = 0u; t < lanes; t++) total[t] = (ACC_T)((UACC_T)total[t] << previous); \
                } \
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column; \
                if (plan->denominator == 1) { \
                    for (uint32_t t = 0u; t < lanes; t++) output[t] = (int64_t)total[t]; \
                } else { \
                    for (uint32_t t = 0u; t < lanes; t++) output[t] = (int64_t)total[t] / plan->denominator; \
                } \
            } \
        } \
        column += lanes; \
    } \
    return MM_OK; \
}

MM_T5_CPU_NARROW_WORKER(t5_cpu_i16_i32, int16_t, int32_t, uint32_t)
MM_T5_CPU_NARROW_WORKER(t5_cpu_i32_i32, int32_t, int32_t, uint32_t)
MM_T5_CPU_NARROW_WORKER(t5_cpu_i64_i64, int64_t, int64_t, uint64_t)

#undef MM_T5_CPU_NARROW_WORKER

#define MM_T5_CPU_CHUNK_WORKER(NAME, TABLE_T, ACC_T, UACC_T) \
static int NAME(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                const int64_t *MM_T5_CPU_RESTRICT b_mat, \
                int64_t *const *bank_out_mats, uint32_t panel, \
                TABLE_T *MM_T5_CPU_RESTRICT table, \
                ACC_T *MM_T5_CPU_RESTRICT partials, uint32_t column_begin) { \
    MM_T5_CPU_ALIGN64 ACC_T plane_acc[32]; \
    MM_T5_CPU_ALIGN64 ACC_T total[32]; \
    uint32_t column = column_begin; \
    while (column < p_cols) { \
        uint32_t lanes = p_cols - column < panel ? p_cols - column : panel; \
        for (uint32_t sp = 0u; sp < plan->num_subpanels; sp++) { \
            uint32_t first_block = sp * plan->subpanel_blocks; \
            uint32_t blocks = plan->num_blocks5 - first_block; \
            if (blocks > plan->subpanel_blocks) blocks = plan->subpanel_blocks; \
            for (uint32_t block = 0u; block < blocks; block++) { \
                uint32_t start = (first_block + block) * 5u; \
                uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u; \
                TABLE_T *bt = table + (size_t)block * 122u * panel; \
                for (uint32_t pos = 0u; pos < length; pos++) { \
                    uint32_t h = MM_T5_POW3[pos]; \
                    uint32_t smaller = (h - 1u) / 2u; \
                    const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column; \
                    TABLE_T *seed = bt + (size_t)h * panel; \
                    for (uint32_t t = 0u; t < lanes; t++) seed[t] = (TABLE_T)input[t]; \
                    for (uint32_t u = 1u; u <= smaller; u++) { \
                        const TABLE_T *prev = bt + (size_t)u * panel; \
                        TABLE_T *minus = bt + (size_t)(h - u) * panel; \
                        TABLE_T *plus = bt + (size_t)(h + u) * panel; \
                        for (uint32_t t = 0u; t < lanes; t++) { \
                            minus[t] = (TABLE_T)((ACC_T)seed[t] - (ACC_T)prev[t]); \
                            plus[t] = (TABLE_T)((ACC_T)seed[t] + (ACC_T)prev[t]); \
                        } \
                    } \
                } \
            } \
            uint32_t cursor = plan->subpanel_entry_start[sp]; \
            const uint8_t *positive = plan->subpanel_positive + (size_t)sp * plan->num_planes; \
            const uint8_t *negative = plan->subpanel_negative + (size_t)sp * plan->num_planes; \
            for (uint32_t gp = 0u; gp < plan->num_planes; gp++) { \
                uint32_t pc = positive[gp], nc = negative[gp]; \
                if (!(pc || nc)) continue; \
                uint32_t begin = cursor, positive_end = begin + pc, end = positive_end + nc; \
                cursor = end; \
                ACC_T *saved = partials + (size_t)gp * panel; \
                uint32_t positive_begin = begin, negative_begin = positive_end; \
                if (plan->plane_first_subpanel[gp] == sp) { \
                    const TABLE_T *first = table + (size_t)plan->offsets16[begin] * panel; \
                    if (pc) { \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = (ACC_T)first[t]; \
                        positive_begin++; \
                    } else { \
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = -(ACC_T)first[t]; \
                        negative_begin++; \
                    } \
                } else { \
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = saved[t]; \
                } \
                for (uint32_t ei = positive_begin; ei < positive_end; ei++) { \
                    const TABLE_T *values = table + (size_t)plan->offsets16[ei] * panel; \
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] += (ACC_T)values[t]; \
                } \
                for (uint32_t ei = negative_begin; ei < end; ei++) { \
                    const TABLE_T *values = table + (size_t)plan->offsets16[ei] * panel; \
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] -= (ACC_T)values[t]; \
                } \
                for (uint32_t t = 0u; t < lanes; t++) saved[t] = plane_acc[t]; \
            } \
        } \
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) { \
            uint32_t row_start = plan->banks[bank].row_start; \
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) { \
                const t5_row_desc *row = &plan->rows[row_start + r]; \
                uint32_t previous = 0u; \
                for (uint32_t t = 0u; t < lanes; t++) total[t] = 0; \
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) { \
                    uint32_t gp = row->plane_start + pi; \
                    const ACC_T *saved = partials + (size_t)gp * panel; \
                    const t5_cpu_plane_desc *pd = &plan->planes[gp]; \
                    if (pi == 0u) { \
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = saved[t]; \
                    } else { \
                        uint32_t shift = previous - pd->plane; \
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = (ACC_T)((UACC_T)total[t] << shift) + saved[t]; \
                    } \
                    previous = pd->plane; \
                } \
                if (row->plane_count && previous) { \
                    for (uint32_t t = 0u; t < lanes; t++) total[t] = (ACC_T)((UACC_T)total[t] << previous); \
                } \
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column; \
                if (plan->denominator == 1) { \
                    for (uint32_t t = 0u; t < lanes; t++) output[t] = (int64_t)total[t]; \
                } else { \
                    for (uint32_t t = 0u; t < lanes; t++) output[t] = (int64_t)total[t] / plan->denominator; \
                } \
            } \
        } \
        column += lanes; \
    } \
    return MM_OK; \
}

MM_T5_CPU_CHUNK_WORKER(t5_cpu_chunk_i16_i32, int16_t, int32_t, uint32_t)
MM_T5_CPU_CHUNK_WORKER(t5_cpu_chunk_i32_i32, int32_t, int32_t, uint32_t)
MM_T5_CPU_CHUNK_WORKER(t5_cpu_chunk_i64_i64, int64_t, int64_t, uint64_t)
#undef MM_T5_CPU_CHUNK_WORKER

/* Full panels use explicit independent scalar accumulators.  These constant
 * lane groups let a C11 compiler keep packed accumulators in registers through
 * the entry loops.  The generic worker above handles the one partial panel and
 * uncommon panel widths without computing or counting padded output columns.
 */
#define MM_T5_CPU_LANES_1(M) M(0)
#define MM_T5_CPU_LANES_2(M) MM_T5_CPU_LANES_1(M) M(1)
#define MM_T5_CPU_LANES_4(M) MM_T5_CPU_LANES_2(M) M(2) M(3)
#define MM_T5_CPU_LANES_8(M) MM_T5_CPU_LANES_4(M) M(4) M(5) M(6) M(7)
#define MM_T5_CPU_LANES_16(M) MM_T5_CPU_LANES_8(M) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)
#define MM_T5_CPU_LANES_32(M) MM_T5_CPU_LANES_16(M) M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23) M(24) M(25) M(26) M(27) M(28) M(29) M(30) M(31)
#define MM_T5_CPU_DECLARE_ACC(I) mm_t5_acc_type acc##I; mm_t5_acc_type total##I = 0;
#define MM_T5_CPU_FIRST_POS(I) acc##I = (mm_t5_acc_type)first[I];
#define MM_T5_CPU_FIRST_NEG(I) acc##I = -(mm_t5_acc_type)first[I];
#define MM_T5_CPU_ADD(I) acc##I += (mm_t5_acc_type)values[I];
#define MM_T5_CPU_SUB(I) acc##I -= (mm_t5_acc_type)values[I];
#define MM_T5_CPU_FIRST_PLANE(I) total##I = acc##I;
#define MM_T5_CPU_NEXT_PLANE(I) total##I = (mm_t5_acc_type)((mm_t5_uacc_type)total##I << shift) + acc##I;
#define MM_T5_CPU_LAST_SHIFT(I) total##I = (mm_t5_acc_type)((mm_t5_uacc_type)total##I << previous);
#define MM_T5_CPU_STORE(I) output[I] = (int64_t)total##I;
#define MM_T5_CPU_DIV_STORE(I) output[I] = (int64_t)total##I / plan->denominator;
#define MM_T5_CPU_DECLARE_PLANE(I) mm_t5_acc_type acc##I;
#define MM_T5_CPU_DECLARE_TOTAL(I) mm_t5_acc_type total##I = 0;
#define MM_T5_CPU_FROM_SAVED(I) acc##I = saved[I];
#define MM_T5_CPU_SAVE_PARTIAL(I) saved[I] = acc##I;
#define MM_T5_CPU_FIRST_SAVED(I) total##I = saved[I];
#define MM_T5_CPU_NEXT_SAVED(I) total##I = (mm_t5_acc_type)((mm_t5_uacc_type)total##I << shift) + saved[I];

#define MM_T5_CPU_FULL_WORKER(NAME, TABLE_T, ACC_T, UACC_T, WIDTH, LANES) \
static int NAME(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                const int64_t *MM_T5_CPU_RESTRICT b_mat, \
                int64_t *const *bank_out_mats, \
                TABLE_T *MM_T5_CPU_RESTRICT table, uint32_t column_begin, uint32_t full_columns) { \
    typedef ACC_T mm_t5_acc_type; \
    typedef UACC_T mm_t5_uacc_type; \
    const uint32_t *MM_T5_CPU_RESTRICT offsets = plan->offsets32; \
    for (uint32_t column = column_begin; column < full_columns; column += WIDTH) { \
        for (uint32_t block = 0u; block < plan->num_blocks5; block++) { \
            uint32_t start = block * 5u; \
            uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u; \
            TABLE_T *bt = table + (size_t)block * 122u * WIDTH; \
            for (uint32_t pos = 0u; pos < length; pos++) { \
                uint32_t h = MM_T5_POW3[pos]; \
                uint32_t smaller = (h - 1u) / 2u; \
                const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column; \
                TABLE_T *seed = bt + (size_t)h * WIDTH; \
                for (uint32_t t = 0u; t < WIDTH; t++) seed[t] = (TABLE_T)input[t]; \
                for (uint32_t u = 1u; u <= smaller; u++) { \
                    const TABLE_T *prev = bt + (size_t)u * WIDTH; \
                    TABLE_T *minus = bt + (size_t)(h - u) * WIDTH; \
                    TABLE_T *plus = bt + (size_t)(h + u) * WIDTH; \
                    for (uint32_t t = 0u; t < WIDTH; t++) { \
                        minus[t] = (TABLE_T)((ACC_T)seed[t] - (ACC_T)prev[t]); \
                        plus[t] = (TABLE_T)((ACC_T)seed[t] + (ACC_T)prev[t]); \
                    } \
                } \
            } \
        } \
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) { \
            uint32_t row_start = plan->banks[bank].row_start; \
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) { \
                const t5_row_desc *row = &plan->rows[row_start + r]; \
                uint32_t previous = 0u; \
                LANES(MM_T5_CPU_DECLARE_ACC) \
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) { \
                    const t5_cpu_plane_desc *pd = &plan->planes[row->plane_start + pi]; \
                    uint32_t begin = pd->entry_start; \
                    uint32_t positive_end = begin + pd->positive_count; \
                    uint32_t end = begin + pd->entry_count; \
                    const TABLE_T *first = table + (size_t)offsets[begin] * WIDTH; \
                    uint32_t positive_begin, negative_begin; \
                    if (pd->positive_count) { \
                        LANES(MM_T5_CPU_FIRST_POS) \
                        positive_begin = begin + 1u; \
                        negative_begin = positive_end; \
                    } else { \
                        LANES(MM_T5_CPU_FIRST_NEG) \
                        positive_begin = begin; \
                        negative_begin = begin + 1u; \
                    } \
                    for (uint32_t ei = positive_begin; ei < positive_end; ei++) { \
                        const TABLE_T *values = table + (size_t)offsets[ei] * WIDTH; \
                        LANES(MM_T5_CPU_ADD) \
                    } \
                    for (uint32_t ei = negative_begin; ei < end; ei++) { \
                        const TABLE_T *values = table + (size_t)offsets[ei] * WIDTH; \
                        LANES(MM_T5_CPU_SUB) \
                    } \
                    if (pi == 0u) { \
                        LANES(MM_T5_CPU_FIRST_PLANE) \
                    } else { \
                        uint32_t shift = previous - pd->plane; \
                        LANES(MM_T5_CPU_NEXT_PLANE) \
                    } \
                    previous = pd->plane; \
                } \
                if (row->plane_count && previous) { LANES(MM_T5_CPU_LAST_SHIFT) } \
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column; \
                if (plan->denominator == 1) { LANES(MM_T5_CPU_STORE) } \
                else { LANES(MM_T5_CPU_DIV_STORE) } \
            } \
        } \
    } \
    return MM_OK; \
}

MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full1, int16_t, int32_t, uint32_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full2, int16_t, int32_t, uint32_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full4, int16_t, int32_t, uint32_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full8, int16_t, int32_t, uint32_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full16, int16_t, int32_t, uint32_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_FULL_WORKER(t5_cpu_i16_i32_full32, int16_t, int32_t, uint32_t, 32u, MM_T5_CPU_LANES_32)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full1, int32_t, int32_t, uint32_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full2, int32_t, int32_t, uint32_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full4, int32_t, int32_t, uint32_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full8, int32_t, int32_t, uint32_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full16, int32_t, int32_t, uint32_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_FULL_WORKER(t5_cpu_i32_i32_full32, int32_t, int32_t, uint32_t, 32u, MM_T5_CPU_LANES_32)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full1, int64_t, int64_t, uint64_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full2, int64_t, int64_t, uint64_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full4, int64_t, int64_t, uint64_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full8, int64_t, int64_t, uint64_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full16, int64_t, int64_t, uint64_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_FULL_WORKER(t5_cpu_i64_i64_full32, int64_t, int64_t, uint64_t, 32u, MM_T5_CPU_LANES_32)

#undef MM_T5_CPU_FULL_WORKER

#define MM_T5_CPU_CHUNK_FULL_WORKER(NAME, TABLE_T, ACC_T, UACC_T, WIDTH, LANES) \
static int NAME(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                const int64_t *MM_T5_CPU_RESTRICT b_mat, int64_t *const *bank_out_mats, \
                TABLE_T *MM_T5_CPU_RESTRICT table, ACC_T *MM_T5_CPU_RESTRICT partials, \
                uint32_t column_begin, uint32_t full_columns) { \
    typedef ACC_T mm_t5_acc_type; \
    typedef UACC_T mm_t5_uacc_type; \
    const uint16_t *MM_T5_CPU_RESTRICT offsets = plan->offsets16; \
    for (uint32_t column = column_begin; column < full_columns; column += WIDTH) { \
        for (uint32_t sp = 0u; sp < plan->num_subpanels; sp++) { \
            uint32_t first_block = sp * plan->subpanel_blocks; \
            uint32_t blocks = plan->num_blocks5 - first_block; \
            if (blocks > plan->subpanel_blocks) blocks = plan->subpanel_blocks; \
            for (uint32_t block = 0u; block < blocks; block++) { \
                uint32_t start = (first_block + block) * 5u; \
                uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u; \
                TABLE_T *bt = table + (size_t)block * 122u * WIDTH; \
                for (uint32_t pos = 0u; pos < length; pos++) { \
                    uint32_t h = MM_T5_POW3[pos]; \
                    uint32_t smaller = (h - 1u) / 2u; \
                    const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column; \
                    TABLE_T *seed = bt + (size_t)h * WIDTH; \
                    for (uint32_t t = 0u; t < WIDTH; t++) seed[t] = (TABLE_T)input[t]; \
                    for (uint32_t u = 1u; u <= smaller; u++) { \
                        const TABLE_T *prev = bt + (size_t)u * WIDTH; \
                        TABLE_T *minus = bt + (size_t)(h - u) * WIDTH; \
                        TABLE_T *plus = bt + (size_t)(h + u) * WIDTH; \
                        for (uint32_t t = 0u; t < WIDTH; t++) { \
                            minus[t] = (TABLE_T)((ACC_T)seed[t] - (ACC_T)prev[t]); \
                            plus[t] = (TABLE_T)((ACC_T)seed[t] + (ACC_T)prev[t]); \
                        } \
                    } \
                } \
            } \
            uint32_t cursor = plan->subpanel_entry_start[sp]; \
            const uint8_t *positive = plan->subpanel_positive + (size_t)sp * plan->num_planes; \
            const uint8_t *negative = plan->subpanel_negative + (size_t)sp * plan->num_planes; \
            for (uint32_t gp = 0u; gp < plan->num_planes; gp++) { \
                uint32_t pc = positive[gp], nc = negative[gp]; \
                if (!(pc || nc)) continue; \
                uint32_t begin = cursor, positive_end = begin + pc, end = positive_end + nc; \
                cursor = end; \
                ACC_T *saved = partials + (size_t)gp * WIDTH; \
                uint32_t positive_begin = begin, negative_begin = positive_end; \
                LANES(MM_T5_CPU_DECLARE_PLANE) \
                if (plan->plane_first_subpanel[gp] == sp) { \
                    const TABLE_T *first = table + (size_t)offsets[begin] * WIDTH; \
                    if (pc) { \
                        LANES(MM_T5_CPU_FIRST_POS) \
                        positive_begin++; \
                    } else { \
                        LANES(MM_T5_CPU_FIRST_NEG) \
                        negative_begin++; \
                    } \
                } else { LANES(MM_T5_CPU_FROM_SAVED) } \
                for (uint32_t ei = positive_begin; ei < positive_end; ei++) { \
                    const TABLE_T *values = table + (size_t)offsets[ei] * WIDTH; \
                    LANES(MM_T5_CPU_ADD) \
                } \
                for (uint32_t ei = negative_begin; ei < end; ei++) { \
                    const TABLE_T *values = table + (size_t)offsets[ei] * WIDTH; \
                    LANES(MM_T5_CPU_SUB) \
                } \
                LANES(MM_T5_CPU_SAVE_PARTIAL) \
            } \
        } \
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) { \
            uint32_t row_start = plan->banks[bank].row_start; \
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) { \
                const t5_row_desc *row = &plan->rows[row_start + r]; \
                uint32_t previous = 0u; \
                LANES(MM_T5_CPU_DECLARE_TOTAL) \
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) { \
                    uint32_t gp = row->plane_start + pi; \
                    const ACC_T *saved = partials + (size_t)gp * WIDTH; \
                    const t5_cpu_plane_desc *pd = &plan->planes[gp]; \
                    if (pi == 0u) { LANES(MM_T5_CPU_FIRST_SAVED) } \
                    else { \
                        uint32_t shift = previous - pd->plane; \
                        LANES(MM_T5_CPU_NEXT_SAVED) \
                    } \
                    previous = pd->plane; \
                } \
                if (row->plane_count && previous) { LANES(MM_T5_CPU_LAST_SHIFT) } \
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column; \
                if (plan->denominator == 1) { LANES(MM_T5_CPU_STORE) } \
                else { LANES(MM_T5_CPU_DIV_STORE) } \
            } \
        } \
    } \
    return MM_OK; \
}

MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full1, int16_t, int32_t, uint32_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full2, int16_t, int32_t, uint32_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full4, int16_t, int32_t, uint32_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full8, int16_t, int32_t, uint32_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full16, int16_t, int32_t, uint32_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i16_i32_full32, int16_t, int32_t, uint32_t, 32u, MM_T5_CPU_LANES_32)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full1, int32_t, int32_t, uint32_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full2, int32_t, int32_t, uint32_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full4, int32_t, int32_t, uint32_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full8, int32_t, int32_t, uint32_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full16, int32_t, int32_t, uint32_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i32_i32_full32, int32_t, int32_t, uint32_t, 32u, MM_T5_CPU_LANES_32)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full1, int64_t, int64_t, uint64_t, 1u, MM_T5_CPU_LANES_1)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full2, int64_t, int64_t, uint64_t, 2u, MM_T5_CPU_LANES_2)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full4, int64_t, int64_t, uint64_t, 4u, MM_T5_CPU_LANES_4)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full8, int64_t, int64_t, uint64_t, 8u, MM_T5_CPU_LANES_8)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full16, int64_t, int64_t, uint64_t, 16u, MM_T5_CPU_LANES_16)
MM_T5_CPU_CHUNK_FULL_WORKER(t5_cpu_chunk_i64_i64_full32, int64_t, int64_t, uint64_t, 32u, MM_T5_CPU_LANES_32)
#undef MM_T5_CPU_CHUNK_FULL_WORKER
#undef MM_T5_CPU_DECLARE_ACC
#undef MM_T5_CPU_FIRST_POS
#undef MM_T5_CPU_FIRST_NEG
#undef MM_T5_CPU_ADD
#undef MM_T5_CPU_SUB
#undef MM_T5_CPU_FIRST_PLANE
#undef MM_T5_CPU_NEXT_PLANE
#undef MM_T5_CPU_LAST_SHIFT
#undef MM_T5_CPU_STORE
#undef MM_T5_CPU_DIV_STORE
#undef MM_T5_CPU_DECLARE_PLANE
#undef MM_T5_CPU_DECLARE_TOTAL
#undef MM_T5_CPU_FROM_SAVED
#undef MM_T5_CPU_SAVE_PARTIAL
#undef MM_T5_CPU_FIRST_SAVED
#undef MM_T5_CPU_NEXT_SAVED
#undef MM_T5_CPU_LANES_1
#undef MM_T5_CPU_LANES_2
#undef MM_T5_CPU_LANES_4
#undef MM_T5_CPU_LANES_8
#undef MM_T5_CPU_LANES_16
#undef MM_T5_CPU_LANES_32

#define MM_T5_CPU_PANEL_DISPATCH(NAME, TABLE_T) \
static int NAME##_dispatch(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                           const int64_t *b_mat, int64_t *const *out, \
                           uint32_t panel, TABLE_T *table) { \
    if (!plan->offsets32 || (panel & (panel - 1u))) return NAME(plan, p_cols, b_mat, out, panel, table, 0u); \
    uint32_t column = 0u; \
    while (column < p_cols) { \
        uint32_t width = panel; \
        while (width > p_cols - column) width >>= 1u; \
        uint32_t complete = column + ((p_cols - column) / width) * width; \
        int st; \
        switch (width) { \
            case 1u: st = NAME##_full1(plan, p_cols, b_mat, out, table, column, complete); break; \
            case 2u: st = NAME##_full2(plan, p_cols, b_mat, out, table, column, complete); break; \
            case 4u: st = NAME##_full4(plan, p_cols, b_mat, out, table, column, complete); break; \
            case 8u: st = NAME##_full8(plan, p_cols, b_mat, out, table, column, complete); break; \
            case 16u: st = NAME##_full16(plan, p_cols, b_mat, out, table, column, complete); break; \
            default: st = NAME##_full32(plan, p_cols, b_mat, out, table, column, complete); break; \
        } \
        if (st != MM_OK) return st; \
        column = complete; \
    } \
    return MM_OK; \
}

MM_T5_CPU_PANEL_DISPATCH(t5_cpu_i16_i32, int16_t)
MM_T5_CPU_PANEL_DISPATCH(t5_cpu_i32_i32, int32_t)
MM_T5_CPU_PANEL_DISPATCH(t5_cpu_i64_i64, int64_t)
#undef MM_T5_CPU_PANEL_DISPATCH

#define MM_T5_CPU_CHUNK_DISPATCH(NAME, TABLE_T, ACC_T) \
static int NAME##_dispatch(const CsdHornerT5CpuPlan *plan, uint32_t p_cols, \
                           const int64_t *b_mat, int64_t *const *out, uint32_t panel, \
                           TABLE_T *table, ACC_T *partials) { \
    if (panel & (panel - 1u)) return NAME(plan, p_cols, b_mat, out, panel, table, partials, 0u); \
    uint32_t column = 0u; \
    while (column < p_cols) { \
        uint32_t width = panel; \
        while (width > p_cols - column) width >>= 1u; \
        uint32_t complete = column + ((p_cols - column) / width) * width; \
        int st; \
        switch (width) { \
            case 1u: st = NAME##_full1(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
            case 2u: st = NAME##_full2(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
            case 4u: st = NAME##_full4(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
            case 8u: st = NAME##_full8(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
            case 16u: st = NAME##_full16(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
            default: st = NAME##_full32(plan, p_cols, b_mat, out, table, partials, column, complete); break; \
        } \
        if (st != MM_OK) return st; \
        column = complete; \
    } \
    return MM_OK; \
}
MM_T5_CPU_CHUNK_DISPATCH(t5_cpu_chunk_i16_i32, int16_t, int32_t)
MM_T5_CPU_CHUNK_DISPATCH(t5_cpu_chunk_i32_i32, int32_t, int32_t)
MM_T5_CPU_CHUNK_DISPATCH(t5_cpu_chunk_i64_i64, int64_t, int64_t)
#undef MM_T5_CPU_CHUNK_DISPATCH

static int t5_cpu_i256(const CsdHornerT5CpuPlan *plan, uint32_t p_cols,
                       const int64_t *b_mat, int64_t *const *bank_out_mats,
                       uint32_t panel, mm_i256 *table) {
    MM_T5_CPU_ALIGN64 mm_i256 plane_acc[32];
    MM_T5_CPU_ALIGN64 mm_i256 total[32];
    uint32_t column = 0u;
    while (column < p_cols) {
        uint32_t lanes = p_cols - column < panel ? p_cols - column : panel;
        for (uint32_t block = 0u; block < plan->num_blocks5; block++) {
            uint32_t start = block * 5u;
            uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u;
            mm_i256 *bt = table + (size_t)block * 122u * panel;
            for (uint32_t pos = 0u; pos < length; pos++) {
                uint32_t h = MM_T5_POW3[pos];
                uint32_t smaller = (h - 1u) / 2u;
                mm_i256 *seed = bt + (size_t)h * panel;
                const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column;
                for (uint32_t t = 0u; t < lanes; t++) seed[t] = mm_i256_from_i64(input[t]);
                for (uint32_t u = 1u; u <= smaller; u++) {
                    const mm_i256 *prev = bt + (size_t)u * panel;
                    mm_i256 *minus = bt + (size_t)(h - u) * panel;
                    mm_i256 *plus = bt + (size_t)(h + u) * panel;
                    for (uint32_t t = 0u; t < lanes; t++) {
                        minus[t] = mm_i256_sub(seed[t], prev[t]);
                        plus[t] = mm_i256_add(seed[t], prev[t]);
                    }
                }
            }
        }
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) {
            uint32_t row_start = plan->banks[bank].row_start;
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) {
                const t5_row_desc *row = &plan->rows[row_start + r];
                uint32_t previous = 0u;
                for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_zero();
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) {
                    const t5_cpu_plane_desc *pd = &plan->planes[row->plane_start + pi];
                    uint32_t begin = pd->entry_start;
                    uint32_t positive_end = begin + pd->positive_count;
                    uint32_t end = begin + pd->entry_count;
                    const mm_i256 *first = table + (size_t)t5_cpu_offset(plan, begin) * panel;
                    uint32_t positive_begin, negative_begin;
                    if (pd->positive_count) {
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = first[t];
                        positive_begin = begin + 1u;
                        negative_begin = positive_end;
                    } else {
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_neg(first[t]);
                        positive_begin = begin;
                        negative_begin = begin + 1u;
                    }
                    for (uint32_t ei = positive_begin; ei < positive_end; ei++) {
                        const mm_i256 *values = table + (size_t)t5_cpu_offset(plan, ei) * panel;
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_add(plane_acc[t], values[t]);
                    }
                    for (uint32_t ei = negative_begin; ei < end; ei++) {
                        const mm_i256 *values = table + (size_t)t5_cpu_offset(plan, ei) * panel;
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_sub(plane_acc[t], values[t]);
                    }
                    if (pi == 0u) {
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = plane_acc[t];
                    } else {
                        uint32_t shift = previous - pd->plane;
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_add(mm_i256_shl(total[t], shift), plane_acc[t]);
                    }
                    previous = pd->plane;
                }
                if (row->plane_count && previous) {
                    for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_shl(total[t], previous);
                }
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column;
                for (uint32_t t = 0u; t < lanes; t++) {
                    mm_i256 value = plan->denominator == 1 ? total[t] : mm_i256_div_pos_i64(total[t], plan->denominator);
                    if (mm_i256_to_i64_checked(value, &output[t]) != MM_OK) return MM_ERR_OVERFLOW;
                }
            }
        }
        column += lanes;
    }
    return MM_OK;
}

static int t5_cpu_chunk_i256(const CsdHornerT5CpuPlan *plan, uint32_t p_cols,
                             const int64_t *b_mat, int64_t *const *bank_out_mats,
                             uint32_t panel, mm_i256 *table, mm_i256 *partials) {
    MM_T5_CPU_ALIGN64 mm_i256 plane_acc[32];
    MM_T5_CPU_ALIGN64 mm_i256 total[32];
    uint32_t column = 0u;
    while (column < p_cols) {
        uint32_t lanes = p_cols - column < panel ? p_cols - column : panel;
        for (uint32_t sp = 0u; sp < plan->num_subpanels; sp++) {
            uint32_t first_block = sp * plan->subpanel_blocks;
            uint32_t blocks = plan->num_blocks5 - first_block;
            if (blocks > plan->subpanel_blocks) blocks = plan->subpanel_blocks;
            for (uint32_t block = 0u; block < blocks; block++) {
                uint32_t start = (first_block + block) * 5u;
                uint32_t length = plan->n_inner - start < 5u ? plan->n_inner - start : 5u;
                mm_i256 *bt = table + (size_t)block * 122u * panel;
                for (uint32_t pos = 0u; pos < length; pos++) {
                    uint32_t h = MM_T5_POW3[pos];
                    uint32_t smaller = (h - 1u) / 2u;
                    mm_i256 *seed = bt + (size_t)h * panel;
                    const int64_t *input = b_mat + (size_t)(start + pos) * p_cols + column;
                    for (uint32_t t = 0u; t < lanes; t++) seed[t] = mm_i256_from_i64(input[t]);
                    for (uint32_t u = 1u; u <= smaller; u++) {
                        const mm_i256 *prev = bt + (size_t)u * panel;
                        mm_i256 *minus = bt + (size_t)(h - u) * panel;
                        mm_i256 *plus = bt + (size_t)(h + u) * panel;
                        for (uint32_t t = 0u; t < lanes; t++) {
                            minus[t] = mm_i256_sub(seed[t], prev[t]);
                            plus[t] = mm_i256_add(seed[t], prev[t]);
                        }
                    }
                }
            }
            uint32_t cursor = plan->subpanel_entry_start[sp];
            const uint8_t *positive = plan->subpanel_positive + (size_t)sp * plan->num_planes;
            const uint8_t *negative = plan->subpanel_negative + (size_t)sp * plan->num_planes;
            for (uint32_t gp = 0u; gp < plan->num_planes; gp++) {
                uint32_t pc = positive[gp], nc = negative[gp];
                if (!(pc || nc)) continue;
                uint32_t begin = cursor, positive_end = begin + pc, end = positive_end + nc;
                cursor = end;
                mm_i256 *saved = partials + (size_t)gp * panel;
                uint32_t positive_begin = begin, negative_begin = positive_end;
                if (plan->plane_first_subpanel[gp] == sp) {
                    const mm_i256 *first = table + (size_t)plan->offsets16[begin] * panel;
                    if (pc) {
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = first[t];
                        positive_begin++;
                    } else {
                        for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_neg(first[t]);
                        negative_begin++;
                    }
                } else {
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = saved[t];
                }
                for (uint32_t ei = positive_begin; ei < positive_end; ei++) {
                    const mm_i256 *values = table + (size_t)plan->offsets16[ei] * panel;
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_add(plane_acc[t], values[t]);
                }
                for (uint32_t ei = negative_begin; ei < end; ei++) {
                    const mm_i256 *values = table + (size_t)plan->offsets16[ei] * panel;
                    for (uint32_t t = 0u; t < lanes; t++) plane_acc[t] = mm_i256_sub(plane_acc[t], values[t]);
                }
                for (uint32_t t = 0u; t < lanes; t++) saved[t] = plane_acc[t];
            }
        }
        for (uint32_t bank = 0u; bank < plan->num_banks; bank++) {
            uint32_t row_start = plan->banks[bank].row_start;
            for (uint32_t r = 0u; r < plan->banks[bank].num_rows; r++) {
                const t5_row_desc *row = &plan->rows[row_start + r];
                uint32_t previous = 0u;
                for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_zero();
                for (uint32_t pi = 0u; pi < row->plane_count; pi++) {
                    uint32_t gp = row->plane_start + pi;
                    const mm_i256 *saved = partials + (size_t)gp * panel;
                    const t5_cpu_plane_desc *pd = &plan->planes[gp];
                    if (pi == 0u) {
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = saved[t];
                    } else {
                        uint32_t shift = previous - pd->plane;
                        for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_add(mm_i256_shl(total[t], shift), saved[t]);
                    }
                    previous = pd->plane;
                }
                if (row->plane_count && previous) {
                    for (uint32_t t = 0u; t < lanes; t++) total[t] = mm_i256_shl(total[t], previous);
                }
                int64_t *output = bank_out_mats[bank] + (size_t)r * p_cols + column;
                for (uint32_t t = 0u; t < lanes; t++) {
                    mm_i256 value = plan->denominator == 1 ? total[t] : mm_i256_div_pos_i64(total[t], plan->denominator);
                    if (mm_i256_to_i64_checked(value, &output[t]) != MM_OK) return MM_ERR_OVERFLOW;
                }
            }
        }
        column += lanes;
    }
    return MM_OK;
}

MM_API int csd_horner_t5_cpu_execute_c11(
    const CsdHornerT5CpuPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    uint32_t panel_columns,
    mm_csd_t5_counters *counters,
    mm_csd_t5_cpu_exec_info *info
) {
    if (!plan || !b_mat || !bank_out_mats || !p_cols || panel_columns > 32u) return MM_BAD_ARGUMENT;
    if ((uint64_t)plan->n_inner * p_cols > (uint64_t)SIZE_MAX / sizeof(int64_t)) return MM_BAD_ARGUMENT;
    for (uint32_t b = 0u; b < plan->num_banks; b++) {
        if (plan->banks[b].num_rows && !bank_out_mats[b]) return MM_BAD_ARGUMENT;
        if ((uint64_t)plan->banks[b].num_rows * p_cols > (uint64_t)SIZE_MAX / sizeof(int64_t)) return MM_BAD_ARGUMENT;
    }
    uint64_t max_b = mm_max_abs_i64(b_mat, (size_t)plan->n_inner * p_cols);
    /* bitlen(width) == ceil(log2(width+1)) without uint32 width+1 overflow. */
    uint32_t required = plan->max_a_bits + mm_bitlen64(max_b) + mm_bitlen64(plan->n_inner) + 3u;
    uint32_t accumulator_bits = required <= 30u ? 32u : (required <= 62u ? 64u : 256u);
    uint32_t table_bits = accumulator_bits;
    if (MM_T5_CPU_USE_I16_TABLE && accumulator_bits == 32u && max_b <= (uint64_t)INT16_MAX / 5u) table_bits = 16u;
    uint32_t panel = panel_columns;
    if (!panel) {
        uint32_t maximum = accumulator_bits == 256u ? 4u : (plan->num_subpanels ? 32u : 16u);
        panel = 1u;
        while (panel < maximum && panel <= p_cols / 2u) panel <<= 1u;
    } else if ((panel & (panel - 1u)) == 0u) {
        while (panel > p_cols) panel >>= 1u;
    }
    uint32_t table_blocks = plan->num_subpanels ? plan->subpanel_blocks : plan->num_blocks5;
    uint64_t elements = (uint64_t)table_blocks * 122u * panel;
    uint32_t table_bytes = table_bits / 8u;
    if (elements > ((uint64_t)SIZE_MAX - 63u) / table_bytes) return MM_ALLOCATION_FAILED;
    size_t bytes = (size_t)elements * table_bytes;
    size_t aligned_bytes = (bytes + 63u) & ~(size_t)63u;
    uint64_t partial_elements = plan->num_subpanels ? (uint64_t)plan->num_planes * panel : 0u;
    uint32_t accumulator_bytes = accumulator_bits / 8u;
    if (partial_elements > ((uint64_t)SIZE_MAX - aligned_bytes - 63u) / accumulator_bytes) return MM_ALLOCATION_FAILED;
    size_t payload_bytes = aligned_bytes + (size_t)partial_elements * accumulator_bytes;
    void *storage = malloc(payload_bytes + 63u);
    if (!storage) return MM_ALLOCATION_FAILED;
    void *table = (void *)(((uintptr_t)storage + 63u) & ~(uintptr_t)63u);
    void *partials = (unsigned char *)table + aligned_bytes;
    if (info) {
        memset(info, 0, sizeof(*info));
        info->accumulator_bits = accumulator_bits;
        info->table_element_bits = table_bits;
        info->panel_columns = panel;
        info->offset_bytes = plan->offset_bytes;
        info->table_workspace_bytes = bytes;
        info->peak_execution_workspace_bytes = (uint64_t)payload_bytes + 63u + 64u * accumulator_bytes;
        info->table_additions_per_column = plan->table_adds_per_column;
    }
    int st;
    if (plan->num_subpanels && accumulator_bits == 32u && table_bits == 16u) {
        st = t5_cpu_chunk_i16_i32_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int16_t *)table, (int32_t *)partials);
    } else if (plan->num_subpanels && accumulator_bits == 32u) {
        st = t5_cpu_chunk_i32_i32_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int32_t *)table, (int32_t *)partials);
    } else if (plan->num_subpanels && accumulator_bits == 64u) {
        st = t5_cpu_chunk_i64_i64_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int64_t *)table, (int64_t *)partials);
    } else if (plan->num_subpanels) {
        st = t5_cpu_chunk_i256(plan, p_cols, b_mat, bank_out_mats, panel, (mm_i256 *)table, (mm_i256 *)partials);
    } else if (accumulator_bits == 32u && table_bits == 16u) {
        st = t5_cpu_i16_i32_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int16_t *)table);
    } else if (accumulator_bits == 32u) {
        st = t5_cpu_i32_i32_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int32_t *)table);
    } else if (accumulator_bits == 64u) {
        st = t5_cpu_i64_i64_dispatch(plan, p_cols, b_mat, bank_out_mats, panel, (int64_t *)table);
    } else {
        st = t5_cpu_i256(plan, p_cols, b_mat, bank_out_mats, panel, (mm_i256 *)table);
    }
    free(storage);
    if (st != MM_OK) return st;
    if (counters) {
        memset(counters, 0, sizeof(*counters));
        counters->response_table_additions = plan->table_adds_per_column * p_cols;
        counters->within_plane_additions = (uint64_t)(plan->num_entries - plan->num_planes) * p_cols;
        counters->between_plane_additions = plan->between_adds_per_column * p_cols;
        counters->horner_shifts = plan->shifts_per_column * p_cols;
        counters->sign_negations = plan->negations_per_column * p_cols;
        counters->exact_divisions = plan->denominator == 1 ? 0u : (uint64_t)plan->total_rows * p_cols;
        counters->total_named_scalar_ops = counters->response_table_additions
            + counters->within_plane_additions + counters->between_plane_additions
            + counters->horner_shifts + counters->sign_negations + counters->exact_divisions;
        counters->table_reads = (uint64_t)plan->num_entries * p_cols;
        counters->naf_nonzero_trits = plan->naf_nonzero_trits;
        counters->stored_block_codes = plan->num_entries;
    }
    return MM_OK;
}

#undef MM_T5_CPU_ALIGN64
#undef MM_T5_CPU_RESTRICT
