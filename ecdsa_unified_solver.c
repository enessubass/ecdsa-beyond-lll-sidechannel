/*
 * Yol 4: Unified 8-Core C11/arm64 NEON Side-Channel & Partial/Scattered Nonce
 * ECDSA Cryptanalysis Engine for secp256k1.
 *
 * Unifies and extends Cephe 1 (Eisenstein mu6-spin MITM) and Cephe 8
 * (<10 MB RAM 2^64 Schroeppel-Shamir) into a single high-performance arm64 engine:
 *
 *   1. Exact 256-bit mod-n arithmetic (4x64-bit + CIOS Montgomery multiplication)
 *      and branchless 256-bit Solinas F_p field + affine curve arithmetic.
 *   2. Engine 1 (Modular SS4 + mu6-Spin): 8-Core Lock-Free Dual-Stage L1D Blocked
 *      Bloom Filter + Non-Empty Bucket-Stream 4-List Schroeppel-Shamir solver.
 *        - Solves arbitrary discrete product spaces up to 2^68 (~2.95 x 10^20)
 *          in < 20 MB RAM (quarter lists up to 2^17 = 131,072).
 *        - Native 6-valued Eisenstein mu6-spin mode up to 6^24 (~4.74 x 10^18).
 *        - Explicit arm64 NEON (<arm_neon.h>) fast filter zeroing & SIMD helpers.
 *   3. Engine 2 (HNP-LLL/BKZ + Curve-MITM Hybrid): 8-Core Batch-Montgomery
 *      Symmetric-Box Affine Curve Meet-in-the-Middle solver with automatic
 *      large-coordinate radix splitting and 2x +-P x-symmetry reduction.
 */

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ECDSA_HAS_NEON 1
#else
#define ECDSA_HAS_NEON 0
#endif
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * 1. secp256k1 Field (p) and Group Order (n) Constants
 * ========================================================================== */

#define SECP_C  0x1000003D1ULL
#define SECP_P0 0xFFFFFFFEFFFFFC2FULL
#define SECP_P1 0xFFFFFFFFFFFFFFFFULL
#define SECP_P2 0xFFFFFFFFFFFFFFFFULL
#define SECP_P3 0xFFFFFFFFFFFFFFFFULL

#define SECP_N0  0xBFD25E8CD0364141ULL
#define SECP_N1  0xBAAEDCE6AF48A03BULL
#define SECP_N2  0xFFFFFFFFFFFFFFFEULL
#define SECP_N3  0xFFFFFFFFFFFFFFFFULL

/* 2^256 - n */
#define SECP_NC0 0x402DA1732FC9BEBFULL
#define SECP_NC1 0x4551231950B75FC4ULL
#define SECP_NC2 0x0000000000000001ULL

/* -n^{-1} mod 2^64 for CIOS Montgomery multiplication mod n */
#define SECP_N_INV64 0x4B0DFF665588B13FULL

typedef struct {
    uint64_t d[4];
} u256;

typedef struct {
    u256 x;
    u256 y;
    int infinity;
} pt_affine;

static const u256 U256_ZERO = {{0ULL, 0ULL, 0ULL, 0ULL}};
static const u256 U256_ONE  = {{1ULL, 0ULL, 0ULL, 0ULL}};

static const uint64_t SECP_N_LIMBS[4] = {SECP_N0, SECP_N1, SECP_N2, SECP_N3};

/* R^2 mod n = 2^512 mod n */
static const u256 SECP_R2_MOD_N = {{
    0x896CF21467D7D140ULL,
    0x741496C20E7CF878ULL,
    0xE697F5E45BCD07C6ULL,
    0x9D671CD581C69BC5ULL
}};

/* Eisenstein cube roots of unity modulo n: lambda^2 + lambda + 1 = 0 (mod n) */
static const u256 SECP_LAMBDA_N = {{
    0xDF02967C1B23BD72ULL,
    0x122E22EA20816678ULL,
    0xA5261C028812645AULL,
    0x5363AD4CC05C30E0ULL
}};

static const u256 SECP_LAMBDA2_N = {{
    0xE0CFC810B51283CEULL,
    0xA880B9FC8EC739C2ULL,
    0x5AD9E3FD77ED9BA4ULL,
    0xAC9C52B33FA3CF1FULL
}};

static const pt_affine SECP_G_PT = {
    {{0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL, 0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL}},
    {{0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL, 0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL}},
    0
};

/* ==========================================================================
 * 2. NEON Helpers & Exact 256-Bit Scalar Arithmetic Modulo n
 * ========================================================================== */

static inline void neon_zero_u64(uint64_t *dst, size_t n_u64) {
#if ECDSA_HAS_NEON
    uint64x2_t z = vdupq_n_u64(0ULL);
    size_t i = 0;
    for (; i + 8 <= n_u64; i += 8) {
        vst1q_u64(dst + i, z);
        vst1q_u64(dst + i + 2, z);
        vst1q_u64(dst + i + 4, z);
        vst1q_u64(dst + i + 6, z);
    }
    for (; i < n_u64; ++i) {
        dst[i] = 0ULL;
    }
#else
    memset(dst, 0, n_u64 * sizeof(uint64_t));
#endif
}

static inline int u256_is_zero(const u256 *a) {
    return (a->d[0] | a->d[1] | a->d[2] | a->d[3]) == 0ULL;
}

static inline int u256_eq(const u256 *a, const u256 *b) {
#if ECDSA_HAS_NEON
    uint64x2_t x0 = veorq_u64(vld1q_u64(&a->d[0]), vld1q_u64(&b->d[0]));
    uint64x2_t x1 = veorq_u64(vld1q_u64(&a->d[2]), vld1q_u64(&b->d[2]));
    uint64x2_t o = vorrq_u64(x0, x1);
    return (vgetq_lane_u64(o, 0) | vgetq_lane_u64(o, 1)) == 0ULL;
#else
    return ((a->d[0] ^ b->d[0]) | (a->d[1] ^ b->d[1]) |
            (a->d[2] ^ b->d[2]) | (a->d[3] ^ b->d[3])) == 0ULL;
#endif
}

static inline int sc_ge_n(const u256 *a) {
    if (a->d[3] != SECP_N3) return a->d[3] > SECP_N3;
    if (a->d[2] != SECP_N2) return a->d[2] > SECP_N2;
    if (a->d[1] != SECP_N1) return a->d[1] > SECP_N1;
    return a->d[0] >= SECP_N0;
}

static inline void sc_add_mod_n(u256 *r, const u256 *a, const u256 *b) {
    __uint128_t acc = (__uint128_t)a->d[0] + b->d[0];
    u256 s;
    s.d[0] = (uint64_t)acc;
    acc = (acc >> 64) + a->d[1] + b->d[1];
    s.d[1] = (uint64_t)acc;
    acc = (acc >> 64) + a->d[2] + b->d[2];
    s.d[2] = (uint64_t)acc;
    acc = (acc >> 64) + a->d[3] + b->d[3];
    s.d[3] = (uint64_t)acc;
    uint64_t carry = (uint64_t)(acc >> 64);

    if (carry || sc_ge_n(&s)) {
        __uint128_t c = (__uint128_t)s.d[0] + SECP_NC0;
        r->d[0] = (uint64_t)c;
        c = (c >> 64) + s.d[1] + SECP_NC1;
        r->d[1] = (uint64_t)c;
        c = (c >> 64) + s.d[2] + SECP_NC2;
        r->d[2] = (uint64_t)c;
        c = (c >> 64) + s.d[3];
        r->d[3] = (uint64_t)c;
    } else {
        *r = s;
    }
}

static inline void sc_neg_mod_n(u256 *r, const u256 *a) {
    if (u256_is_zero(a)) {
        *r = U256_ZERO;
        return;
    }
    __uint128_t acc = (__uint128_t)SECP_N0 - a->d[0];
    r->d[0] = (uint64_t)acc;
    uint64_t brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)SECP_N1 - a->d[1] - brw;
    r->d[1] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)SECP_N2 - a->d[2] - brw;
    r->d[2] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    r->d[3] = SECP_N3 - a->d[3] - brw;
}

static inline void sc_sub_mod_n(u256 *r, const u256 *a, const u256 *b) {
    u256 nb;
    sc_neg_mod_n(&nb, b);
    sc_add_mod_n(r, a, &nb);
}

/* Exact 4-limb CIOS Montgomery multiplication: r = a * b * 2^{-256} mod n */
static void sc_mont_mul_n(u256 *r, const u256 *a, const u256 *b) {
    uint64_t t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};

    for (int i = 0; i < 4; ++i) {
        __uint128_t c = 0;
        uint64_t ai = a->d[i];
        for (int j = 0; j < 4; ++j) {
            __uint128_t p = (__uint128_t)ai * b->d[j] + t[j] + c;
            t[j] = (uint64_t)p;
            c = p >> 64;
        }
        __uint128_t top = (__uint128_t)t[4] + c;
        t[4] = (uint64_t)top;
        uint64_t t5 = (uint64_t)(top >> 64);

        uint64_t m = t[0] * SECP_N_INV64;
        __uint128_t p0 = (__uint128_t)m * SECP_N_LIMBS[0] + t[0];
        c = p0 >> 64;
        for (int j = 1; j < 4; ++j) {
            __uint128_t p = (__uint128_t)m * SECP_N_LIMBS[j] + t[j] + c;
            t[j - 1] = (uint64_t)p;
            c = p >> 64;
        }
        __uint128_t s4 = (__uint128_t)t[4] + c;
        t[3] = (uint64_t)s4;
        t[4] = t5 + (uint64_t)(s4 >> 64);
    }

    u256 res = {{t[0], t[1], t[2], t[3]}};
    if (t[4] || sc_ge_n(&res)) {
        __uint128_t c = (__uint128_t)res.d[0] + SECP_NC0;
        r->d[0] = (uint64_t)c;
        c = (c >> 64) + res.d[1] + SECP_NC1;
        r->d[1] = (uint64_t)c;
        c = (c >> 64) + res.d[2] + SECP_NC2;
        r->d[2] = (uint64_t)c;
        c = (c >> 64) + res.d[3];
        r->d[3] = (uint64_t)c;
    } else {
        *r = res;
    }
}

static void sc_mul_mod_n(u256 *r, const u256 *a, const u256 *b) {
    u256 tmp;
    sc_mont_mul_n(&tmp, a, b);
    sc_mont_mul_n(r, &tmp, &SECP_R2_MOD_N);
}

/* Exported verification helpers for Python tests */
void ecdsa_sc_mul_mod_n(uint64_t *out4, const uint64_t *a4, const uint64_t *b4) {
    u256 a, b, r;
    memcpy(a.d, a4, 32);
    memcpy(b.d, b4, 32);
    sc_mul_mod_n(&r, &a, &b);
    memcpy(out4, r.d, 32);
}

void ecdsa_sc_sub_mod_n(uint64_t *out4, const uint64_t *a4, const uint64_t *b4) {
    u256 a, b, r;
    memcpy(a.d, a4, 32);
    memcpy(b.d, b4, 32);
    sc_sub_mod_n(&r, &a, &b);
    memcpy(out4, r.d, 32);
}

/* ==========================================================================
 * 3. Branchless 256-Bit Solinas Field Arithmetic Modulo p & secp256k1 Curve
 * ========================================================================== */

static inline void fe_add(u256 *r, const u256 *a, const u256 *b) {
    __uint128_t acc = (__uint128_t)a->d[0] + b->d[0];
    uint64_t s0 = (uint64_t)acc;
    acc = (acc >> 64) + a->d[1] + b->d[1];
    uint64_t s1 = (uint64_t)acc;
    acc = (acc >> 64) + a->d[2] + b->d[2];
    uint64_t s2 = (uint64_t)acc;
    acc = (acc >> 64) + a->d[3] + b->d[3];
    uint64_t s3 = (uint64_t)acc;
    uint64_t carry1 = (uint64_t)(acc >> 64);

    __uint128_t c = (__uint128_t)s0 + SECP_C;
    uint64_t u0 = (uint64_t)c;
    c = (c >> 64) + s1;
    uint64_t u1 = (uint64_t)c;
    c = (c >> 64) + s2;
    uint64_t u2 = (uint64_t)c;
    c = (c >> 64) + s3;
    uint64_t u3 = (uint64_t)c;
    uint64_t carry2 = (uint64_t)(c >> 64);

    uint64_t mask = -(carry1 | carry2);
    r->d[0] = (s0 & ~mask) | (u0 & mask);
    r->d[1] = (s1 & ~mask) | (u1 & mask);
    r->d[2] = (s2 & ~mask) | (u2 & mask);
    r->d[3] = (s3 & ~mask) | (u3 & mask);
}

static inline void fe_sub(u256 *r, const u256 *a, const u256 *b) {
    __uint128_t acc = (__uint128_t)a->d[0] - b->d[0];
    uint64_t d0 = (uint64_t)acc;
    uint64_t brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)a->d[1] - b->d[1] - brw;
    uint64_t d1 = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)a->d[2] - b->d[2] - brw;
    uint64_t d2 = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)a->d[3] - b->d[3] - brw;
    uint64_t d3 = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    uint64_t adj = brw ? SECP_C : 0ULL;
    acc = (__uint128_t)d0 - adj;
    r->d[0] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)d1 - brw;
    r->d[1] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)d2 - brw;
    r->d[2] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    r->d[3] = d3 - brw;
}

static inline void fe_neg(u256 *r, const u256 *a) {
    if (u256_is_zero(a)) {
        *r = U256_ZERO;
        return;
    }
    __uint128_t acc = (__uint128_t)SECP_P0 - a->d[0];
    r->d[0] = (uint64_t)acc;
    uint64_t brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)SECP_P1 - a->d[1] - brw;
    r->d[1] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    acc = (__uint128_t)SECP_P2 - a->d[2] - brw;
    r->d[2] = (uint64_t)acc;
    brw = (uint64_t)(acc >> 127);

    r->d[3] = SECP_P3 - a->d[3] - brw;
}

static inline void fe_reduce512(u256 *r, const uint64_t t[8]) {
    __uint128_t acc = (__uint128_t)t[0] + (__uint128_t)t[4] * SECP_C;
    uint64_t s0 = (uint64_t)acc;
    acc = (acc >> 64) + t[1] + (__uint128_t)t[5] * SECP_C;
    uint64_t s1 = (uint64_t)acc;
    acc = (acc >> 64) + t[2] + (__uint128_t)t[6] * SECP_C;
    uint64_t s2 = (uint64_t)acc;
    acc = (acc >> 64) + t[3] + (__uint128_t)t[7] * SECP_C;
    uint64_t s3 = (uint64_t)acc;
    uint64_t h4 = (uint64_t)(acc >> 64);

    acc = (__uint128_t)s0 + (__uint128_t)h4 * SECP_C;
    uint64_t r0 = (uint64_t)acc;
    acc = (acc >> 64) + s1;
    uint64_t r1 = (uint64_t)acc;
    acc = (acc >> 64) + s2;
    uint64_t r2 = (uint64_t)acc;
    acc = (acc >> 64) + s3;
    uint64_t r3 = (uint64_t)acc;
    uint64_t carry1 = (uint64_t)(acc >> 64);

    __uint128_t c = (__uint128_t)r0 + SECP_C;
    uint64_t u0 = (uint64_t)c;
    c = (c >> 64) + r1;
    uint64_t u1 = (uint64_t)c;
    c = (c >> 64) + r2;
    uint64_t u2 = (uint64_t)c;
    c = (c >> 64) + r3;
    uint64_t u3 = (uint64_t)c;
    uint64_t carry2 = (uint64_t)(c >> 64);

    uint64_t mask = -(carry1 | carry2);
    r->d[0] = (r0 & ~mask) | (u0 & mask);
    r->d[1] = (r1 & ~mask) | (u1 & mask);
    r->d[2] = (r2 & ~mask) | (u2 & mask);
    r->d[3] = (r3 & ~mask) | (u3 & mask);
}

static inline void fe_mul(u256 *r, const u256 *a, const u256 *b) {
    uint64_t t[8];
    __uint128_t p, c;

    p = (__uint128_t)a->d[0] * b->d[0];
    t[0] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[0] * b->d[1] + c;
    t[1] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[0] * b->d[2] + c;
    t[2] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[0] * b->d[3] + c;
    t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);

    p = (__uint128_t)a->d[1] * b->d[0] + t[1];
    t[1] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[1] * b->d[1] + t[2] + c;
    t[2] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[1] * b->d[2] + t[3] + c;
    t[3] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[1] * b->d[3] + t[4] + c;
    t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);

    p = (__uint128_t)a->d[2] * b->d[0] + t[2];
    t[2] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[2] * b->d[1] + t[3] + c;
    t[3] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[2] * b->d[2] + t[4] + c;
    t[4] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[2] * b->d[3] + t[5] + c;
    t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);

    p = (__uint128_t)a->d[3] * b->d[0] + t[3];
    t[3] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[3] * b->d[1] + t[4] + c;
    t[4] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[3] * b->d[2] + t[5] + c;
    t[5] = (uint64_t)p; c = p >> 64;
    p = (__uint128_t)a->d[3] * b->d[3] + t[6] + c;
    t[6] = (uint64_t)p; t[7] = (uint64_t)(p >> 64);

    fe_reduce512(r, t);
}

static inline void fe_sqr(u256 *r, const u256 *a) {
    fe_mul(r, a, a);
}

static void fe_inv(u256 *r, const u256 *a) {
    static const uint64_t PM2[4] = {SECP_P0 - 2ULL, SECP_P1, SECP_P2, SECP_P3};
    if (u256_is_zero(a)) {
        *r = U256_ZERO;
        return;
    }
    u256 res = U256_ONE;
    u256 base = *a;
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = PM2[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) {
                fe_mul(&res, &res, &base);
            }
            fe_sqr(&base, &base);
        }
    }
    *r = res;
}

static void ec_neg_pt(pt_affine *r, const pt_affine *p) {
    if (p->infinity) {
        r->infinity = 1;
        r->x = U256_ZERO;
        r->y = U256_ZERO;
        return;
    }
    r->infinity = 0;
    r->x = p->x;
    fe_neg(&r->y, &p->y);
}

static void ec_add_affine(pt_affine *r, const pt_affine *p, const pt_affine *q) {
    if (p->infinity) { *r = *q; return; }
    if (q->infinity) { *r = *p; return; }

    u256 lam;
    if (u256_eq(&p->x, &q->x)) {
        if (!u256_eq(&p->y, &q->y) || u256_is_zero(&p->y)) {
            r->infinity = 1;
            r->x = U256_ZERO;
            r->y = U256_ZERO;
            return;
        }
        u256 x2, num, den, inv_den;
        fe_sqr(&x2, &p->x);
        fe_add(&num, &x2, &x2);
        fe_add(&num, &num, &x2); /* 3 x^2 */
        fe_add(&den, &p->y, &p->y);
        fe_inv(&inv_den, &den);
        fe_mul(&lam, &num, &inv_den);
    } else {
        u256 dy, dx, inv_dx;
        fe_sub(&dy, &q->y, &p->y);
        fe_sub(&dx, &q->x, &p->x);
        fe_inv(&inv_dx, &dx);
        fe_mul(&lam, &dy, &inv_dx);
    }

    u256 lam2, rx, tmp, ry;
    fe_sqr(&lam2, &lam);
    fe_sub(&rx, &lam2, &p->x);
    fe_sub(&rx, &rx, &q->x);
    fe_sub(&tmp, &p->x, &rx);
    fe_mul(&ry, &lam, &tmp);
    fe_sub(&ry, &ry, &p->y);

    r->infinity = 0;
    r->x = rx;
    r->y = ry;
}

static void ec_mul_small_signed(pt_affine *r, const pt_affine *p, int64_t k) {
    pt_affine acc;
    acc.infinity = 1;
    acc.x = U256_ZERO;
    acc.y = U256_ZERO;
    if (k == 0 || p->infinity) {
        *r = acc;
        return;
    }
    pt_affine base;
    uint64_t uk;
    if (k < 0) {
        ec_neg_pt(&base, p);
        uk = (uint64_t)(-k);
    } else {
        base = *p;
        uk = (uint64_t)k;
    }
    while (uk > 0ULL) {
        if (uk & 1ULL) {
            pt_affine next;
            ec_add_affine(&next, &acc, &base);
            acc = next;
        }
        uk >>= 1;
        if (uk > 0ULL) {
            pt_affine dbl;
            ec_add_affine(&dbl, &base, &base);
            base = dbl;
        }
    }
    *r = acc;
}

/* Exported secp256k1 [d]G computation for C-level verification */
void ecdsa_secp256k1_pubkey(uint64_t *out_xy8, const uint64_t *d4) {
    pt_affine acc;
    acc.infinity = 1;
    acc.x = U256_ZERO;
    acc.y = U256_ZERO;
    pt_affine base = SECP_G_PT;
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = d4[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) {
                pt_affine next;
                ec_add_affine(&next, &acc, &base);
                acc = next;
            }
            pt_affine dbl;
            ec_add_affine(&dbl, &base, &base);
            base = dbl;
        }
    }
    memcpy(out_xy8, acc.x.d, 32);
    memcpy(out_xy8 + 4, acc.y.d, 32);
}

/* ==========================================================================
 * 4. ENGINE 1: 8-Core Dual-Stage L1D Blocked Bloom + Bucket-Stream SS4
 *    Solves sum_{m=0}^{V-1} choices[m][dig_m] == target (mod n)
 *    up to 2^68 (~2.95 x 10^20) in < 20 MB RAM!
 * ========================================================================== */

typedef struct {
    uint64_t lo;
    uint64_t hi;
} lh128_t;

typedef struct {
    uint32_t r;
    uint32_t start;
    uint32_t end;
} ne_bucket_t;

typedef struct {
    int count;
    const int32_t *radices;
    const u256 *choices;
    const int *choice_offsets;
    u256 initial_offset;
    int negate_terms;
} quarter_spec_t;

typedef struct {
    quarter_spec_t qspec[4];
    lh128_t *A;
    uint32_t *A_off;
    uint32_t nA;

    lh128_t *B;
    uint32_t *B_off;
    ne_bucket_t *B_ne;
    uint32_t nB_ne;
    uint32_t nB;

    lh128_t *C;
    uint32_t *C_off;
    uint32_t nC;

    lh128_t *D;
    uint32_t *D_off;
    ne_bucket_t *D_ne;
    uint32_t nD_ne;
    uint32_t nD;

    uint32_t num_slices;
    int slice_bits;
    uint32_t mask_B;
    uint32_t n0_B;

    /* Generation-tagged open-addressing L2-resident hash table config */
    uint32_t ht_cap;
    uint32_t ht_mask;
    int ht_shift; /* 64 - ht_bits */

    _Atomic uint32_t next_slice;
    _Atomic uint32_t slices_done;
    _Atomic int found;
    pthread_mutex_t res_lock;
    uint32_t win_idx[4];
} ss4_ctx_t;

static void eval_quarter_full_table(u256 *out, const quarter_spec_t *qs, uint32_t *out_len) {
    out[0] = qs->initial_offset;
    uint32_t cur_len = 1U;
    for (int i = 0; i < qs->count; ++i) {
        int rad = qs->radices[i];
        int base_off = qs->choice_offsets[i];
        u256 term[32];
        for (int r = 0; r < rad; ++r) {
            if (qs->negate_terms) {
                sc_neg_mod_n(&term[r], &qs->choices[base_off + r]);
            } else {
                term[r] = qs->choices[base_off + r];
            }
        }
        /* Copy r >= 1 first, then update r == 0 in place */
        for (int r = rad - 1; r >= 1; --r) {
            uint32_t dst_base = (uint32_t)r * cur_len;
            const u256 *tr = &term[r];
            for (uint32_t j = 0; j < cur_len; ++j) {
                sc_add_mod_n(&out[dst_base + j], &out[j], tr);
            }
        }
        if (!u256_is_zero(&term[0])) {
            const u256 *t0 = &term[0];
            for (uint32_t j = 0; j < cur_len; ++j) {
                sc_add_mod_n(&out[j], &out[j], t0);
            }
        }
        cur_len *= (uint32_t)rad;
    }
    *out_len = cur_len;
}

static void eval_quarter_single_u256(u256 *out, const quarter_spec_t *qs, uint32_t flat_idx) {
    u256 acc = qs->initial_offset;
    uint32_t rem = flat_idx;
    for (int i = 0; i < qs->count; ++i) {
        uint32_t rad = (uint32_t)qs->radices[i];
        uint32_t dig = rem % rad;
        rem /= rad;
        u256 term = qs->choices[qs->choice_offsets[i] + (int)dig];
        if (qs->negate_terms) {
            u256 nt;
            sc_neg_mod_n(&nt, &term);
            term = nt;
        }
        sc_add_mod_n(&acc, &acc, &term);
    }
    *out = acc;
}

static void sort_bucket_by_hi(lh128_t *arr, uint32_t start, uint32_t end) {
    uint32_t n = end - start;
    if (n <= 1U) return;
    lh128_t *p = arr + start;
    if (n <= 16U) {
        for (uint32_t i = 1U; i < n; ++i) {
            lh128_t key = p[i];
            uint32_t j = i;
            while (j > 0U && (p[j - 1U].hi > key.hi ||
                              (p[j - 1U].hi == key.hi && p[j - 1U].lo > key.lo))) {
                p[j] = p[j - 1U];
                j--;
            }
            p[j] = key;
        }
        return;
    }
    static const uint32_t gaps[6] = {132U, 57U, 23U, 10U, 4U, 1U};
    for (int g = 0; g < 6; ++g) {
        uint32_t gap = gaps[g];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; ++i) {
            lh128_t key = p[i];
            uint32_t j = i;
            while (j >= gap && (p[j - gap].hi > key.hi ||
                                (p[j - gap].hi == key.hi && p[j - gap].lo > key.lo))) {
                p[j] = p[j - gap];
                j -= gap;
            }
            p[j] = key;
        }
    }
}

static void build_bucketed_lh128(
    lh128_t *out_arr,
    uint32_t *out_off,
    ne_bucket_t **out_ne,
    uint32_t *out_n_ne,
    const u256 *tmp_u256,
    uint32_t n_elems,
    uint32_t num_slices
) {
    uint32_t mask_B = num_slices - 1U;
    memset(out_off, 0, sizeof(uint32_t) * (size_t)(num_slices + 1U));

    for (uint32_t i = 0; i < n_elems; ++i) {
        uint32_t b = (uint32_t)tmp_u256[i].d[0] & mask_B;
        out_off[b + 1U]++;
    }
    for (uint32_t b = 0; b < num_slices; ++b) {
        out_off[b + 1U] += out_off[b];
    }

    uint32_t *cursor = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)num_slices);
    memcpy(cursor, out_off, sizeof(uint32_t) * (size_t)num_slices);

    for (uint32_t i = 0; i < n_elems; ++i) {
        uint32_t b = (uint32_t)tmp_u256[i].d[0] & mask_B;
        uint32_t pos = cursor[b]++;
        out_arr[pos].lo = tmp_u256[i].d[0];
        out_arr[pos].hi = tmp_u256[i].d[3];
    }
    free(cursor);

    uint32_t ne_cnt = 0U;
    for (uint32_t b = 0; b < num_slices; ++b) {
        uint32_t s = out_off[b], e = out_off[b + 1U];
        if (s < e) {
            sort_bucket_by_hi(out_arr, s, e);
            ne_cnt++;
        }
    }

    if (out_ne && out_n_ne) {
        ne_bucket_t *ne = (ne_bucket_t *)malloc(sizeof(ne_bucket_t) * (size_t)(ne_cnt ? ne_cnt : 1U));
        uint32_t k = 0U;
        for (uint32_t b = 0; b < num_slices; ++b) {
            uint32_t s = out_off[b], e = out_off[b + 1U];
            if (s < e) {
                ne[k].r = b;
                ne[k].start = s;
                ne[k].end = e;
                k++;
            }
        }
        *out_ne = ne;
        *out_n_ne = ne_cnt;
    }
}

/* Fast single-multiply Fibonacci hash (1 arm64 MUL instruction!) */
static inline uint64_t fib_hash64(uint64_t z, int slice_bits) {
    uint64_t x = z >> slice_bits;
    return (x ^ (x >> 23)) * 0x9E3779B97F4A7C15ULL;
}

static int ss4_verify_full_quad(
    ss4_ctx_t *ctx,
    lh128_t a_target,
    lh128_t b_target,
    lh128_t c_target,
    lh128_t d_target
) {
    lh128_t targets[4] = {a_target, b_target, c_target, d_target};
    uint32_t cands[4][16];
    int cand_cnt[4] = {0, 0, 0, 0};
    uint32_t lens[4] = {ctx->nA, ctx->nB, ctx->nC, ctx->nD};

    for (int q = 0; q < 4; ++q) {
        for (uint32_t idx = 0; idx < lens[q]; ++idx) {
            u256 val;
            eval_quarter_single_u256(&val, &ctx->qspec[q], idx);
            if (val.d[0] == targets[q].lo && val.d[3] == targets[q].hi) {
                if (cand_cnt[q] < 16) cands[q][cand_cnt[q]++] = idx;
            }
        }
    }

    for (int i0 = 0; i0 < cand_cnt[0]; ++i0) {
        u256 vA;
        eval_quarter_single_u256(&vA, &ctx->qspec[0], cands[0][i0]);
        for (int i1 = 0; i1 < cand_cnt[1]; ++i1) {
            u256 vB, sumL;
            eval_quarter_single_u256(&vB, &ctx->qspec[1], cands[1][i1]);
            sc_add_mod_n(&sumL, &vA, &vB);
            for (int i2 = 0; i2 < cand_cnt[2]; ++i2) {
                u256 vC;
                eval_quarter_single_u256(&vC, &ctx->qspec[2], cands[2][i2]);
                for (int i3 = 0; i3 < cand_cnt[3]; ++i3) {
                    u256 vD, sumR;
                    eval_quarter_single_u256(&vD, &ctx->qspec[3], cands[3][i3]);
                    sc_add_mod_n(&sumR, &vC, &vD);
                    if (u256_eq(&sumL, &sumR)) {
                        pthread_mutex_lock(&ctx->res_lock);
                        if (!atomic_load(&ctx->found)) {
                            ctx->win_idx[0] = cands[0][i0];
                            ctx->win_idx[1] = cands[1][i1];
                            ctx->win_idx[2] = cands[2][i2];
                            ctx->win_idx[3] = cands[3][i3];
                            atomic_store(&ctx->found, 1);
                        }
                        pthread_mutex_unlock(&ctx->res_lock);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static int ss4_verify_hit_exact(
    ss4_ctx_t *ctx,
    uint32_t z0,
    uint64_t zr_lo,
    uint64_t cr_hi_sum,
    lh128_t c_target,
    lh128_t d_target
) {
    const uint32_t mask_B = ctx->mask_B;
    const uint32_t n0_B = ctx->n0_B;
    const lh128_t *A = ctx->A;
    const uint32_t *A_off = ctx->A_off;
    const lh128_t *B = ctx->B;
    const ne_bucket_t *B_ne = ctx->B_ne;
    const uint32_t nB_ne = ctx->nB_ne;

    for (uint32_t k = 0; k < nB_ne; ++k) {
        uint32_t rB = B_ne[k].r;
        uint32_t sb = B_ne[k].start, eb = B_ne[k].end;

        /* L0: A + B < n */
        uint32_t rA0 = (z0 - rB) & mask_B;
        uint32_t sa0 = A_off[rA0], ea0 = A_off[rA0 + 1U];
        if (sa0 < ea0) {
            for (uint32_t ib = sb; ib < eb; ++ib) {
                uint64_t b_lo = B[ib].lo;
                uint64_t b_hi = B[ib].hi;
                uint64_t max_a_hi = ~b_hi;
                for (uint32_t ia = sa0; ia < ea0; ++ia) {
                    if (A[ia].hi > max_a_hi) break;
                    if (A[ia].lo + b_lo == zr_lo) {
                        uint64_t diff_hi = (A[ia].hi + b_hi) - cr_hi_sum;
                        if (diff_hi + 3ULL <= 6ULL) {
                            if (ss4_verify_full_quad(ctx, A[ia], B[ib], c_target, d_target)) {
                                return 1;
                            }
                        }
                    }
                }
            }
        }

        /* L1: A + B >= n */
        uint32_t rA1 = (z0 + n0_B - rB) & mask_B;
        uint32_t sa1 = A_off[rA1], ea1 = A_off[rA1 + 1U];
        if (sa1 < ea1) {
            for (uint32_t ib = sb; ib < eb; ++ib) {
                uint64_t b_lo = B[ib].lo;
                uint64_t b_hi = B[ib].hi;
                uint64_t min_a_hi = (b_hi == 0xFFFFFFFFFFFFFFFFULL) ? 0ULL : (0xFFFFFFFFFFFFFFFEULL - b_hi);
                for (int32_t ia = (int32_t)ea1 - 1; ia >= (int32_t)sa1; --ia) {
                    if (A[ia].hi < min_a_hi) break;
                    if (A[ia].lo + b_lo - SECP_N0 == zr_lo) {
                        uint64_t diff_hi = (A[ia].hi + b_hi) - cr_hi_sum;
                        if (diff_hi + 3ULL <= 6ULL) {
                            if (ss4_verify_full_quad(ctx, A[ia], B[ib], c_target, d_target)) {
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

typedef struct {
    ss4_ctx_t *ctx;
    uint32_t *ht;
} ss4_worker_arg_t;

#define SS4_PF_DEPTH 16U
#define SS4_PF_MASK  (SS4_PF_DEPTH - 1U)

typedef struct {
    uint32_t pos;
    uint32_t want;
    uint32_t ic;
    uint32_t id_flag; /* low 31 bits = id, bit 31 = R1 flag */
} rhs_pf_slot_t;

static inline int ss4_handle_rhs_hit(
    ss4_ctx_t *ctx,
    uint32_t z0,
    const lh128_t *C,
    const lh128_t *D,
    uint32_t ic,
    uint32_t id_flag
) {
    uint32_t id = id_flag & 0x7FFFFFFFU;
    uint64_t zr_lo = (id_flag & 0x80000000U)
        ? (C[ic].lo + D[id].lo - SECP_N0)
        : (C[ic].lo + D[id].lo);
    return ss4_verify_hit_exact(ctx, z0, zr_lo, C[ic].hi + D[id].hi, C[ic], D[id]);
}

static void *ss4_slice_worker(void *raw_arg) {
    ss4_worker_arg_t *warg = (ss4_worker_arg_t *)raw_arg;
    ss4_ctx_t *ctx = warg->ctx;
    uint32_t *ht = warg->ht;

    const lh128_t *A = ctx->A;
    const uint32_t *A_off = ctx->A_off;
    const lh128_t *B = ctx->B;
    const ne_bucket_t *B_ne = ctx->B_ne;
    const uint32_t nB_ne = ctx->nB_ne;

    const lh128_t *C = ctx->C;
    const uint32_t *C_off = ctx->C_off;
    const lh128_t *D = ctx->D;
    const ne_bucket_t *D_ne = ctx->D_ne;
    const uint32_t nD_ne = ctx->nD_ne;

    const uint32_t M = ctx->num_slices;
    const uint32_t mask_B = ctx->mask_B;
    const uint32_t n0_B = ctx->n0_B;
    const int slice_bits = ctx->slice_bits;
    const uint32_t ht_cap = ctx->ht_cap;
    const uint32_t ht_mask = ctx->ht_mask;
    const int ht_shift = ctx->ht_shift;

    uint32_t gen8 = 0U;
    uint32_t lhs_pos_q[SS4_PF_DEPTH];
    uint32_t lhs_ent_q[SS4_PF_DEPTH];
    rhs_pf_slot_t rhs_q[SS4_PF_DEPTH];

    while (!atomic_load_explicit(&ctx->found, memory_order_relaxed)) {
        uint32_t z0 = atomic_fetch_add_explicit(&ctx->next_slice, 1U, memory_order_relaxed);
        if (z0 >= M) break;

        gen8++;
        if (gen8 == 256U) {
            neon_zero_u64((uint64_t *)ht, (size_t)(ht_cap >> 1));
            gen8 = 1U;
        }
        const uint32_t gen_hi = gen8 << 24;

        /* ---- 1. LHS build with 16-deep software-prefetched hash ring ---- */
        uint32_t q_cnt = 0U;

        /* Pass L0: A + B < n */
        for (uint32_t k = 0; k < nB_ne; ++k) {
            uint32_t rB = B_ne[k].r;
            uint32_t rA0 = (z0 - rB) & mask_B;
            uint32_t sa0 = A_off[rA0], ea0 = A_off[rA0 + 1U];
            if (sa0 >= ea0) continue;
            uint32_t sb = B_ne[k].start, eb = B_ne[k].end;
            for (uint32_t ib = sb; ib < eb; ++ib) {
                uint64_t b_lo = B[ib].lo;
                uint64_t b_hi = B[ib].hi;
                uint64_t max_a_hi = ~b_hi;
                for (uint32_t ia = sa0; ia < ea0; ++ia) {
                    if (A[ia].hi > max_a_hi) break;
                    uint64_t h = fib_hash64(A[ia].lo + b_lo, slice_bits);
                    uint32_t pos = (uint32_t)(h >> ht_shift);
                    uint32_t ent = gen_hi | ((uint32_t)(h >> 16) & 0xFFFFFFU);
                    __builtin_prefetch(&ht[pos], 1, 1);
                    if (__builtin_expect(q_cnt >= SS4_PF_DEPTH, 1)) {
                        uint32_t slot = q_cnt & SS4_PF_MASK;
                        uint32_t p = lhs_pos_q[slot];
                        uint32_t e = lhs_ent_q[slot];
                        for (;;) {
                            uint32_t cur = ht[p];
                            if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) { ht[p] = e; break; }
                            if (cur == e) break;
                            p = (p + 1U) & ht_mask;
                        }
                    }
                    uint32_t slot = q_cnt & SS4_PF_MASK;
                    lhs_pos_q[slot] = pos;
                    lhs_ent_q[slot] = ent;
                    q_cnt++;
                }
            }
        }

        /* Pass L1: A + B >= n */
        for (uint32_t k = 0; k < nB_ne; ++k) {
            uint32_t rB = B_ne[k].r;
            uint32_t rA1 = (z0 + n0_B - rB) & mask_B;
            uint32_t sa1 = A_off[rA1], ea1 = A_off[rA1 + 1U];
            if (sa1 >= ea1) continue;
            uint32_t sb = B_ne[k].start, eb = B_ne[k].end;
            for (uint32_t ib = sb; ib < eb; ++ib) {
                uint64_t b_lo = B[ib].lo;
                uint64_t b_hi = B[ib].hi;
                uint64_t min_a_hi = (b_hi == 0xFFFFFFFFFFFFFFFFULL) ? 0ULL : (0xFFFFFFFFFFFFFFFEULL - b_hi);
                for (int32_t ia = (int32_t)ea1 - 1; ia >= (int32_t)sa1; --ia) {
                    if (A[ia].hi < min_a_hi) break;
                    uint64_t h = fib_hash64(A[ia].lo + b_lo - SECP_N0, slice_bits);
                    uint32_t pos = (uint32_t)(h >> ht_shift);
                    uint32_t ent = gen_hi | ((uint32_t)(h >> 16) & 0xFFFFFFU);
                    __builtin_prefetch(&ht[pos], 1, 1);
                    if (__builtin_expect(q_cnt >= SS4_PF_DEPTH, 1)) {
                        uint32_t slot = q_cnt & SS4_PF_MASK;
                        uint32_t p = lhs_pos_q[slot];
                        uint32_t e = lhs_ent_q[slot];
                        for (;;) {
                            uint32_t cur = ht[p];
                            if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) { ht[p] = e; break; }
                            if (cur == e) break;
                            p = (p + 1U) & ht_mask;
                        }
                    }
                    uint32_t slot = q_cnt & SS4_PF_MASK;
                    lhs_pos_q[slot] = pos;
                    lhs_ent_q[slot] = ent;
                    q_cnt++;
                }
            }
        }

        /* Drain remaining LHS ring items */
        uint32_t drain_start = (q_cnt > SS4_PF_DEPTH) ? (q_cnt - SS4_PF_DEPTH) : 0U;
        for (uint32_t idx = drain_start; idx < q_cnt; ++idx) {
            uint32_t slot = idx & SS4_PF_MASK;
            uint32_t p = lhs_pos_q[slot];
            uint32_t e = lhs_ent_q[slot];
            for (;;) {
                uint32_t cur = ht[p];
                if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) { ht[p] = e; break; }
                if (cur == e) break;
                p = (p + 1U) & ht_mask;
            }
        }

        /* ---- 2. RHS probe with 16-byte compact prefetch ring ---- */
        uint32_t r_cnt = 0U;

        /* Pass R0: C + D < n */
        for (uint32_t k = 0; k < nD_ne; ++k) {
            uint32_t rD = D_ne[k].r;
            uint32_t rC0 = (z0 - rD) & mask_B;
            uint32_t sc0 = C_off[rC0], ec0 = C_off[rC0 + 1U];
            if (sc0 >= ec0) continue;
            uint32_t sd = D_ne[k].start, ed = D_ne[k].end;
            for (uint32_t id = sd; id < ed; ++id) {
                uint64_t d_lo = D[id].lo;
                uint64_t d_hi = D[id].hi;
                uint64_t max_c_hi = ~d_hi;
                for (uint32_t ic = sc0; ic < ec0; ++ic) {
                    if (C[ic].hi > max_c_hi) break;
                    uint64_t h = fib_hash64(C[ic].lo + d_lo, slice_bits);
                    uint32_t pos = (uint32_t)(h >> ht_shift);
                    uint32_t want = gen_hi | ((uint32_t)(h >> 16) & 0xFFFFFFU);
                    __builtin_prefetch(&ht[pos], 0, 1);
                    if (__builtin_expect(r_cnt >= SS4_PF_DEPTH, 1)) {
                        rhs_pf_slot_t s = rhs_q[r_cnt & SS4_PF_MASK];
                        uint32_t p = s.pos;
                        uint32_t w = s.want;
                        for (;;) {
                            uint32_t cur = ht[p];
                            if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) break;
                            if (__builtin_expect(cur == w, 0)) {
                                if (ss4_handle_rhs_hit(ctx, z0, C, D, s.ic, s.id_flag)) {
                                    atomic_fetch_add_explicit(&ctx->slices_done, 1U, memory_order_relaxed);
                                    return NULL;
                                }
                                break;
                            }
                            p = (p + 1U) & ht_mask;
                        }
                    }
                    uint32_t slot = r_cnt & SS4_PF_MASK;
                    rhs_q[slot].pos = pos;
                    rhs_q[slot].want = want;
                    rhs_q[slot].ic = ic;
                    rhs_q[slot].id_flag = id;
                    r_cnt++;
                }
            }
        }

        /* Pass R1: C + D >= n */
        for (uint32_t k = 0; k < nD_ne; ++k) {
            uint32_t rD = D_ne[k].r;
            uint32_t rC1 = (z0 + n0_B - rD) & mask_B;
            uint32_t sc1 = C_off[rC1], ec1 = C_off[rC1 + 1U];
            if (sc1 >= ec1) continue;
            uint32_t sd = D_ne[k].start, ed = D_ne[k].end;
            for (uint32_t id = sd; id < ed; ++id) {
                uint64_t d_lo = D[id].lo;
                uint64_t d_hi = D[id].hi;
                uint64_t min_c_hi = (d_hi == 0xFFFFFFFFFFFFFFFFULL) ? 0ULL : (0xFFFFFFFFFFFFFFFEULL - d_hi);
                for (int32_t ic = (int32_t)ec1 - 1; ic >= (int32_t)sc1; --ic) {
                    if (C[ic].hi < min_c_hi) break;
                    uint64_t h = fib_hash64(C[ic].lo + d_lo - SECP_N0, slice_bits);
                    uint32_t pos = (uint32_t)(h >> ht_shift);
                    uint32_t want = gen_hi | ((uint32_t)(h >> 16) & 0xFFFFFFU);
                    __builtin_prefetch(&ht[pos], 0, 1);
                    if (__builtin_expect(r_cnt >= SS4_PF_DEPTH, 1)) {
                        rhs_pf_slot_t s = rhs_q[r_cnt & SS4_PF_MASK];
                        uint32_t p = s.pos;
                        uint32_t w = s.want;
                        for (;;) {
                            uint32_t cur = ht[p];
                            if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) break;
                            if (__builtin_expect(cur == w, 0)) {
                                if (ss4_handle_rhs_hit(ctx, z0, C, D, s.ic, s.id_flag)) {
                                    atomic_fetch_add_explicit(&ctx->slices_done, 1U, memory_order_relaxed);
                                    return NULL;
                                }
                                break;
                            }
                            p = (p + 1U) & ht_mask;
                        }
                    }
                    uint32_t slot = r_cnt & SS4_PF_MASK;
                    rhs_q[slot].pos = pos;
                    rhs_q[slot].want = want;
                    rhs_q[slot].ic = (uint32_t)ic;
                    rhs_q[slot].id_flag = id | 0x80000000U;
                    r_cnt++;
                }
            }
        }

        /* Drain remaining RHS ring items */
        uint32_t r_drain = (r_cnt > SS4_PF_DEPTH) ? (r_cnt - SS4_PF_DEPTH) : 0U;
        for (uint32_t idx = r_drain; idx < r_cnt; ++idx) {
            rhs_pf_slot_t s = rhs_q[idx & SS4_PF_MASK];
            uint32_t p = s.pos;
            uint32_t w = s.want;
            for (;;) {
                uint32_t cur = ht[p];
                if (__builtin_expect((cur & 0xFF000000U) != gen_hi, 1)) break;
                if (__builtin_expect(cur == w, 0)) {
                    if (ss4_handle_rhs_hit(ctx, z0, C, D, s.ic, s.id_flag)) {
                        atomic_fetch_add_explicit(&ctx->slices_done, 1U, memory_order_relaxed);
                        return NULL;
                    }
                    break;
                }
                p = (p + 1U) & ht_mask;
            }
        }

        atomic_fetch_add_explicit(&ctx->slices_done, 1U, memory_order_relaxed);
    }
    return NULL;
}

/*
 * Exported API 1:
 *   Unified Mixed-Radix 256-Bit Modular Schroeppel-Shamir 4-List Solver
 *   Supports up to 2^68 (quarter length <= 131,072) and radices 2..32 in < 22 MB RAM!
 */
int ecdsa_unified_ss4_solve(
    int num_vars,
    const int32_t *radices,
    const uint64_t *choices_limbs,
    const uint64_t *target_limbs,
    int num_threads,
    int32_t *out_digits,
    uint64_t *out_peak_ram_bytes,
    uint32_t *out_slices_scanned,
    uint32_t *out_total_slices
) {
    if (num_vars < 4 || num_vars > 128) return 0;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;

    int total_choices = 0;
    for (int m = 0; m < num_vars; ++m) {
        if (radices[m] < 2 || radices[m] > 32) return 0;
        total_choices += radices[m];
    }

    u256 *all_choices = (u256 *)malloc(sizeof(u256) * (size_t)total_choices);
    int *var_choice_off = (int *)malloc(sizeof(int) * (size_t)num_vars);
    int cur_off = 0;
    for (int m = 0; m < num_vars; ++m) {
        var_choice_off[m] = cur_off;
        for (int r = 0; r < radices[m]; ++r) {
            memcpy(all_choices[cur_off + r].d, &choices_limbs[(cur_off + r) * 4], 32);
        }
        cur_off += radices[m];
    }

    u256 target_T;
    memcpy(target_T.d, target_limbs, 32);

    /* Balanced 4-way contiguous partition with exact log2(radices[m]) */
    double cum_log[129];
    cum_log[0] = 0.0;
    for (int m = 0; m < num_vars; ++m) {
        cum_log[m + 1] = cum_log[m] + log2((double)radices[m]);
    }
    double log_tot = cum_log[num_vars];

    int q_bounds[5];
    q_bounds[0] = 0;
    q_bounds[4] = num_vars;
    for (int q = 1; q <= 3; ++q) {
        double goal = (log_tot * (double)q) / 4.0;
        int best_m = q_bounds[q - 1] + 1;
        double best_diff = 1e30;
        for (int m = q_bounds[q - 1] + 1; m <= num_vars - (4 - q); ++m) {
            double d = fabs(cum_log[m] - goal);
            if (d < best_diff) {
                best_diff = d;
                best_m = m;
            }
        }
        q_bounds[q] = best_m;
    }

    uint32_t q_lens[4];
    uint32_t max_q_len = 1U;
    for (int q = 0; q < 4; ++q) {
        uint64_t prod = 1ULL;
        for (int m = q_bounds[q]; m < q_bounds[q + 1]; ++m) {
            prod *= (uint64_t)radices[m];
            if (prod > 131072ULL) {
                free(all_choices);
                free(var_choice_off);
                return 0;
            }
        }
        q_lens[q] = (uint32_t)prod;
        if (q_lens[q] > max_q_len) max_q_len = q_lens[q];
    }

    /* Choose slice count M = 2^B so expected pairs/slice <= 262144 (keeps ht <= 2 MB/thread, total RAM < 28 MB even at U=68!) */
    uint64_t lhs_pairs = (uint64_t)q_lens[0] * (uint64_t)q_lens[1];
    uint64_t rhs_pairs = (uint64_t)q_lens[2] * (uint64_t)q_lens[3];
    uint64_t max_side_pairs = (lhs_pairs > rhs_pairs) ? lhs_pairs : rhs_pairs;

    uint32_t num_slices = 16U;
    int slice_bits = 4;
    while ((uint64_t)num_slices * 262144ULL < max_side_pairs && num_slices < 65536U) {
        num_slices <<= 1;
        slice_bits++;
    }

    uint64_t expected_per_slice = (max_side_pairs + num_slices - 1ULL) / num_slices;
    uint32_t ht_cap = 1024U;
    int ht_bits = 10;
    while ((uint64_t)ht_cap < expected_per_slice * 2ULL && ht_cap < 524288U) {
        ht_cap <<= 1;
        ht_bits++;
    }

    ss4_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    for (int q = 0; q < 4; ++q) {
        int s_var = q_bounds[q];
        ctx.qspec[q].count = q_bounds[q + 1] - s_var;
        ctx.qspec[q].radices = &radices[s_var];
        ctx.qspec[q].choices = all_choices;
        ctx.qspec[q].choice_offsets = &var_choice_off[s_var];
        ctx.qspec[q].initial_offset = (q == 2) ? target_T : U256_ZERO;
        ctx.qspec[q].negate_terms = (q >= 2) ? 1 : 0;
    }

    lh128_t *A = (lh128_t *)malloc(sizeof(lh128_t) * q_lens[0]);
    lh128_t *B = (lh128_t *)malloc(sizeof(lh128_t) * q_lens[1]);
    lh128_t *C = (lh128_t *)malloc(sizeof(lh128_t) * q_lens[2]);
    lh128_t *D = (lh128_t *)malloc(sizeof(lh128_t) * q_lens[3]);

    uint32_t *A_off = (uint32_t *)malloc(sizeof(uint32_t) * (num_slices + 1U));
    uint32_t *B_off = (uint32_t *)malloc(sizeof(uint32_t) * (num_slices + 1U));
    uint32_t *C_off = (uint32_t *)malloc(sizeof(uint32_t) * (num_slices + 1U));
    uint32_t *D_off = (uint32_t *)malloc(sizeof(uint32_t) * (num_slices + 1U));

    u256 *tmp_u256 = (u256 *)malloc(sizeof(u256) * max_q_len);
    uint32_t built_len = 0U;

    eval_quarter_full_table(tmp_u256, &ctx.qspec[0], &built_len);
    build_bucketed_lh128(A, A_off, NULL, NULL, tmp_u256, built_len, num_slices);

    eval_quarter_full_table(tmp_u256, &ctx.qspec[1], &built_len);
    build_bucketed_lh128(B, B_off, &ctx.B_ne, &ctx.nB_ne, tmp_u256, built_len, num_slices);

    eval_quarter_full_table(tmp_u256, &ctx.qspec[2], &built_len);
    build_bucketed_lh128(C, C_off, NULL, NULL, tmp_u256, built_len, num_slices);

    eval_quarter_full_table(tmp_u256, &ctx.qspec[3], &built_len);
    build_bucketed_lh128(D, D_off, &ctx.D_ne, &ctx.nD_ne, tmp_u256, built_len, num_slices);

    uint64_t base_tables_bytes =
        (uint64_t)(q_lens[0] + q_lens[1] + q_lens[2] + q_lens[3]) * sizeof(lh128_t) +
        4ULL * (uint64_t)(num_slices + 1U) * sizeof(uint32_t) +
        (uint64_t)(ctx.nB_ne + ctx.nD_ne) * sizeof(ne_bucket_t) +
        (uint64_t)total_choices * sizeof(u256);
    uint64_t build_phase_peak = base_tables_bytes + (uint64_t)max_q_len * sizeof(u256);

    free(tmp_u256);

    ctx.A = A; ctx.A_off = A_off; ctx.nA = q_lens[0];
    ctx.B = B; ctx.B_off = B_off; ctx.nB = q_lens[1];
    ctx.C = C; ctx.C_off = C_off; ctx.nC = q_lens[2];
    ctx.D = D; ctx.D_off = D_off; ctx.nD = q_lens[3];
    ctx.num_slices = num_slices;
    ctx.slice_bits = slice_bits;
    ctx.mask_B = num_slices - 1U;
    ctx.n0_B = (uint32_t)SECP_N0 & (num_slices - 1U);
    ctx.ht_cap = ht_cap;
    ctx.ht_mask = ht_cap - 1U;
    ctx.ht_shift = 64 - ht_bits;
    atomic_init(&ctx.next_slice, 0U);
    atomic_init(&ctx.slices_done, 0U);
    atomic_init(&ctx.found, 0);
    pthread_mutex_init(&ctx.res_lock, NULL);

    int nt = ((uint32_t)num_threads > num_slices) ? (int)num_slices : num_threads;
    if (nt < 1) nt = 1;

    uint64_t search_phase_peak = base_tables_bytes + (uint64_t)nt * (uint64_t)ht_cap * sizeof(uint32_t);
    if (out_peak_ram_bytes) {
        *out_peak_ram_bytes = (search_phase_peak > build_phase_peak) ? search_phase_peak : build_phase_peak;
    }

    pthread_t threads[8];
    ss4_worker_arg_t wargs[8];
    for (int t = 0; t < nt; ++t) {
        wargs[t].ctx = &ctx;
        wargs[t].ht = (uint32_t *)calloc((size_t)ht_cap, sizeof(uint32_t));
        pthread_create(&threads[t], NULL, ss4_slice_worker, &wargs[t]);
    }
    for (int t = 0; t < nt; ++t) {
        pthread_join(threads[t], NULL);
        free(wargs[t].ht);
    }

    if (out_slices_scanned) *out_slices_scanned = atomic_load(&ctx.slices_done);
    if (out_total_slices) *out_total_slices = num_slices;

    int ok = atomic_load(&ctx.found);
    if (ok) {
        for (int q = 0; q < 4; ++q) {
            uint32_t rem = ctx.win_idx[q];
            for (int m = q_bounds[q]; m < q_bounds[q + 1]; ++m) {
                uint32_t rad = (uint32_t)radices[m];
                out_digits[m] = (int32_t)(rem % rad);
                rem /= rad;
            }
        }
        u256 check_sum = U256_ZERO;
        for (int m = 0; m < num_vars; ++m) {
            sc_add_mod_n(&check_sum, &check_sum, &all_choices[var_choice_off[m] + out_digits[m]]);
        }
        if (!u256_eq(&check_sum, &target_T)) {
            ok = 0;
        }
    }

    pthread_mutex_destroy(&ctx.res_lock);
    free(ctx.D_ne); free(ctx.B_ne);
    free(D_off); free(C_off); free(B_off); free(A_off);
    free(D); free(C); free(B); free(A);
    free(var_choice_off);
    free(all_choices);
    return ok;
}

/* Convenience wrapper for pure binary scattered unknown bits up to U <= 68 */
int ecdsa_unified_ss4_solve_binary(
    int U,
    const uint64_t *weights_limbs,
    const uint64_t *target_limbs,
    int num_threads,
    uint64_t *out_mask_lo,
    uint64_t *out_mask_hi,
    uint64_t *out_peak_ram_bytes,
    uint32_t *out_slices_scanned,
    uint32_t *out_total_slices
) {
    if (U < 4 || U > 68) return 0;
    int32_t radices[68];
    uint64_t *choices = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(U * 2 * 4));
    for (int m = 0; m < U; ++m) {
        radices[m] = 2;
        memset(&choices[m * 8], 0, 32);
        memcpy(&choices[m * 8 + 4], &weights_limbs[m * 4], 32);
    }
    int32_t out_digits[68];
    int ok = ecdsa_unified_ss4_solve(
        U, radices, choices, target_limbs, num_threads,
        out_digits, out_peak_ram_bytes, out_slices_scanned, out_total_slices
    );
    free(choices);
    if (ok) {
        uint64_t lo = 0ULL, hi = 0ULL;
        for (int m = 0; m < U; ++m) {
            if (out_digits[m]) {
                if (m < 64) lo |= (1ULL << m);
                else hi |= (1ULL << (m - 64));
            }
        }
        if (out_mask_lo) *out_mask_lo = lo;
        if (out_mask_hi) *out_mask_hi = hi;
    }
    return ok;
}

/* Native 6-valued Eisenstein mu6-spin mode: u <= 24 (up to 6^24 ~ 4.74 x 10^18) */
int ecdsa_unified_ss4_solve_mu6(
    int u_spins,
    const uint64_t *base_weights_limbs,
    const uint64_t *target_limbs,
    int num_threads,
    int32_t *out_mu6_idx, /* 0..5 -> {+1, +lam, +lam^2, -1, -lam, -lam^2} */
    uint64_t *out_peak_ram_bytes,
    uint32_t *out_slices_scanned,
    uint32_t *out_total_slices
) {
    if (u_spins < 4 || u_spins > 24) return 0;
    int32_t radices[24];
    uint64_t *choices = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(u_spins * 6 * 4));

    for (int m = 0; m < u_spins; ++m) {
        radices[m] = 6;
        u256 w, wl, wl2, nw, nwl, nwl2;
        memcpy(w.d, &base_weights_limbs[m * 4], 32);
        sc_mul_mod_n(&wl, &w, &SECP_LAMBDA_N);
        sc_mul_mod_n(&wl2, &w, &SECP_LAMBDA2_N);
        sc_neg_mod_n(&nw, &w);
        sc_neg_mod_n(&nwl, &wl);
        sc_neg_mod_n(&nwl2, &wl2);

        memcpy(&choices[(m * 6 + 0) * 4], w.d, 32);
        memcpy(&choices[(m * 6 + 1) * 4], wl.d, 32);
        memcpy(&choices[(m * 6 + 2) * 4], wl2.d, 32);
        memcpy(&choices[(m * 6 + 3) * 4], nw.d, 32);
        memcpy(&choices[(m * 6 + 4) * 4], nwl.d, 32);
        memcpy(&choices[(m * 6 + 5) * 4], nwl2.d, 32);
    }

    int ok = ecdsa_unified_ss4_solve(
        u_spins, radices, choices, target_limbs, num_threads,
        out_mu6_idx, out_peak_ram_bytes, out_slices_scanned, out_total_slices
    );
    free(choices);
    return ok;
}

/* ==========================================================================
 * 5. ENGINE 2: 8-Core Batch-Montgomery Symmetric-Box Curve MITM
 *    For Scenario B (HNP-LLL/BKZ + MITM Hybrid beyond the 256-bit IT wall!)
 *    Solves sum_{j=0}^{D-1} [delta_j] P_j == T with |delta_j| <= B_j
 * ========================================================================== */

#define CMITM_MAX_VDIMS 64
#define CMITM_BATCH_MAX 2048

typedef struct {
    pt_affine P;
    int32_t bound;   /* range [-bound, +bound], radix = 2*bound + 1 */
    int orig_dim;    /* index in original 0..D-1 */
    int32_t mult;    /* contribution to original delta_j is val * mult */
} vdim_t;

typedef struct {
    vdim_t dims[CMITM_MAX_VDIMS];
    int n_dims;
    int n_in;          /* inner coords 0 .. n_in-1 */
    int n_out;         /* outer coords n_in .. n_dims-1 */
    uint32_t in_size;  /* <= CMITM_BATCH_MAX */
    uint64_t out_size;
    uint64_t total_size;
    pt_affine *in_pts; /* length in_size */
} half_spec_t;

typedef struct {
    half_spec_t L;
    half_spec_t R;
    pt_affine T;
    uint64_t L_half_count; /* (L.total_size + 1) / 2 */

    _Atomic uint64_t *ht;
    uint64_t ht_cap;
    uint64_t ht_mask;
    int ht_bits;

    _Atomic uint64_t next_out;
    _Atomic int found;
    pthread_mutex_t res_lock;
    uint64_t win_L_idx;
    uint64_t win_R_idx;
    int win_L_sign; /* +1 or -1 */
} cmitm_ctx_t;

static inline uint64_t mix64_cmitm(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void eval_half_point(pt_affine *out, const half_spec_t *H, uint64_t flat_idx) {
    pt_affine acc;
    acc.infinity = 1;
    acc.x = U256_ZERO;
    acc.y = U256_ZERO;
    uint64_t rem = flat_idx;
    for (int i = 0; i < H->n_dims; ++i) {
        uint64_t rad = (uint64_t)(2 * H->dims[i].bound + 1);
        int64_t dig = (int64_t)(rem % rad) - (int64_t)H->dims[i].bound;
        rem /= rad;
        if (dig != 0) {
            pt_affine term, nxt;
            ec_mul_small_signed(&term, &H->dims[i].P, dig);
            ec_add_affine(&nxt, &acc, &term);
            acc = nxt;
        }
    }
    *out = acc;
}

static void eval_outer_point(pt_affine *out, const half_spec_t *H, uint64_t out_idx) {
    pt_affine acc;
    acc.infinity = 1;
    acc.x = U256_ZERO;
    acc.y = U256_ZERO;
    uint64_t rem = out_idx;
    for (int i = H->n_in; i < H->n_dims; ++i) {
        uint64_t rad = (uint64_t)(2 * H->dims[i].bound + 1);
        int64_t dig = (int64_t)(rem % rad) - (int64_t)H->dims[i].bound;
        rem /= rad;
        if (dig != 0) {
            pt_affine term, nxt;
            ec_mul_small_signed(&term, &H->dims[i].P, dig);
            ec_add_affine(&nxt, &acc, &term);
            acc = nxt;
        }
    }
    *out = acc;
}

static void build_inner_table(half_spec_t *H) {
    H->in_pts = (pt_affine *)malloc(sizeof(pt_affine) * (size_t)H->in_size);
    for (uint32_t idx = 0; idx < H->in_size; ++idx) {
        pt_affine acc;
        acc.infinity = 1;
        acc.x = U256_ZERO;
        acc.y = U256_ZERO;
        uint32_t rem = idx;
        for (int i = 0; i < H->n_in; ++i) {
            uint32_t rad = (uint32_t)(2 * H->dims[i].bound + 1);
            int64_t dig = (int64_t)(rem % rad) - (int64_t)H->dims[i].bound;
            rem /= rad;
            if (dig != 0) {
                pt_affine term, nxt;
                ec_mul_small_signed(&term, &H->dims[i].P, dig);
                ec_add_affine(&nxt, &acc, &term);
                acc = nxt;
            }
        }
        H->in_pts[idx] = acc;
    }
}

static inline void ht_insert_x(cmitm_ctx_t *ctx, uint64_t x0, uint64_t idx_L) {
    uint64_t h = mix64_cmitm(x0);
    uint64_t tag = (h >> ctx->ht_bits) & 0x7FFFFFFFFFULL; /* 39 bits */
    uint64_t val = (1ULL << 63) | (tag << 24) | (idx_L & 0xFFFFFFULL);
    uint64_t pos = h & ctx->ht_mask;
    for (;;) {
        uint64_t expected = 0ULL;
        if (atomic_compare_exchange_weak_explicit(
                &ctx->ht[pos], &expected, val,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
        pos = (pos + 1ULL) & ctx->ht_mask;
    }
}

static void cmitm_check_candidate(cmitm_ctx_t *ctx, uint64_t idx_L, uint64_t idx_R) {
    pt_affine pL, pR, neg_pL, sum_pos, sum_neg;
    eval_half_point(&pL, &ctx->L, idx_L);
    eval_half_point(&pR, &ctx->R, idx_R);
    ec_add_affine(&sum_pos, &pL, &pR);
    if (!sum_pos.infinity && !ctx->T.infinity &&
        u256_eq(&sum_pos.x, &ctx->T.x) && u256_eq(&sum_pos.y, &ctx->T.y)) {
        pthread_mutex_lock(&ctx->res_lock);
        if (!atomic_load(&ctx->found)) {
            ctx->win_L_idx = idx_L;
            ctx->win_R_idx = idx_R;
            ctx->win_L_sign = 1;
            atomic_store(&ctx->found, 1);
        }
        pthread_mutex_unlock(&ctx->res_lock);
        return;
    }
    ec_neg_pt(&neg_pL, &pL);
    ec_add_affine(&sum_neg, &neg_pL, &pR);
    if (!sum_neg.infinity && !ctx->T.infinity &&
        u256_eq(&sum_neg.x, &ctx->T.x) && u256_eq(&sum_neg.y, &ctx->T.y)) {
        pthread_mutex_lock(&ctx->res_lock);
        if (!atomic_load(&ctx->found)) {
            ctx->win_L_idx = idx_L;
            ctx->win_R_idx = idx_R;
            ctx->win_L_sign = -1;
            atomic_store(&ctx->found, 1);
        }
        pthread_mutex_unlock(&ctx->res_lock);
    }
}

static inline void ht_probe_x(cmitm_ctx_t *ctx, uint64_t x0, uint64_t idx_R) {
    uint64_t h = mix64_cmitm(x0);
    uint64_t want_top = (1ULL << 63) | (((h >> ctx->ht_bits) & 0x7FFFFFFFFFULL) << 24);
    uint64_t pos = h & ctx->ht_mask;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&ctx->ht[pos], memory_order_relaxed);
        if (cur == 0ULL) return;
        if (__builtin_expect((cur & 0xFFFFFFFFFF000000ULL) == want_top, 0)) {
            uint64_t idx_L = cur & 0xFFFFFFULL;
            cmitm_check_candidate(ctx, idx_L, idx_R);
            if (atomic_load_explicit(&ctx->found, memory_order_relaxed)) return;
        }
        pos = (pos + 1ULL) & ctx->ht_mask;
    }
}

/* Batch-Montgomery x_3 computation for base + in_pts[0..cnt-1] */
static void *cmitm_build_worker(void *raw) {
    cmitm_ctx_t *ctx = (cmitm_ctx_t *)raw;
    const uint32_t in_sz = ctx->L.in_size;
    const pt_affine *in_pts = ctx->L.in_pts;
    const uint64_t half_lim = ctx->L_half_count;
    const uint64_t max_out = (half_lim + in_sz - 1ULL) / in_sz;

    u256 *dx = (u256 *)malloc(sizeof(u256) * in_sz);
    u256 *prod = (u256 *)malloc(sizeof(u256) * in_sz);
    uint32_t *valid_i = (uint32_t *)malloc(sizeof(uint32_t) * in_sz);

    for (;;) {
        uint64_t out_idx = atomic_fetch_add_explicit(&ctx->next_out, 1ULL, memory_order_relaxed);
        if (out_idx >= max_out) break;

        uint64_t base_flat = out_idx * (uint64_t)in_sz;
        uint32_t cnt = in_sz;
        if (base_flat + cnt > half_lim) cnt = (uint32_t)(half_lim - base_flat);

        pt_affine Q_out;
        eval_outer_point(&Q_out, &ctx->L, out_idx);

        if (Q_out.infinity) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (!in_pts[i].infinity) {
                    ht_insert_x(ctx, in_pts[i].x.d[0], base_flat + i);
                }
            }
            continue;
        }

        uint32_t nv = 0U;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (in_pts[i].infinity) {
                ht_insert_x(ctx, Q_out.x.d[0], base_flat + i);
            } else if (u256_eq(&Q_out.x, &in_pts[i].x)) {
                pt_affine exact;
                ec_add_affine(&exact, &Q_out, &in_pts[i]);
                if (!exact.infinity) ht_insert_x(ctx, exact.x.d[0], base_flat + i);
            } else {
                fe_sub(&dx[nv], &in_pts[i].x, &Q_out.x);
                if (nv == 0U) prod[0] = dx[0];
                else fe_mul(&prod[nv], &prod[nv - 1U], &dx[nv]);
                valid_i[nv] = i;
                nv++;
            }
        }

        if (nv > 0U) {
            u256 inv_acc;
            fe_inv(&inv_acc, &prod[nv - 1U]);
            for (int32_t k = (int32_t)nv - 1; k >= 0; --k) {
                u256 inv_dx;
                if (k > 0) {
                    fe_mul(&inv_dx, &inv_acc, &prod[k - 1]);
                    u256 next_inv;
                    fe_mul(&next_inv, &inv_acc, &dx[k]);
                    inv_acc = next_inv;
                } else {
                    inv_dx = inv_acc;
                }
                uint32_t i = valid_i[k];
                u256 dy, lam, lam2, rx;
                fe_sub(&dy, &in_pts[i].y, &Q_out.y);
                fe_mul(&lam, &dy, &inv_dx);
                fe_sqr(&lam2, &lam);
                fe_sub(&rx, &lam2, &Q_out.x);
                fe_sub(&rx, &rx, &in_pts[i].x);
                ht_insert_x(ctx, rx.d[0], base_flat + i);
            }
        }
    }

    free(valid_i);
    free(prod);
    free(dx);
    return NULL;
}

static void *cmitm_probe_worker(void *raw) {
    cmitm_ctx_t *ctx = (cmitm_ctx_t *)raw;
    const uint32_t in_sz = ctx->R.in_size;
    const pt_affine *in_pts = ctx->R.in_pts;
    const uint64_t max_out = ctx->R.out_size;

    u256 *dx = (u256 *)malloc(sizeof(u256) * in_sz);
    u256 *prod = (u256 *)malloc(sizeof(u256) * in_sz);
    uint32_t *valid_i = (uint32_t *)malloc(sizeof(uint32_t) * in_sz);

    /* Pre-negate inner points so we compute (T - R_out) + (-R_in[i]) = T - (R_out + R_in[i]) */
    pt_affine *neg_in = (pt_affine *)malloc(sizeof(pt_affine) * in_sz);
    for (uint32_t i = 0; i < in_sz; ++i) {
        ec_neg_pt(&neg_in[i], &in_pts[i]);
    }

    while (!atomic_load_explicit(&ctx->found, memory_order_relaxed)) {
        uint64_t out_idx = atomic_fetch_add_explicit(&ctx->next_out, 1ULL, memory_order_relaxed);
        if (out_idx >= max_out) break;

        uint64_t base_flat = out_idx * (uint64_t)in_sz;
        pt_affine R_out, neg_Rout, base_pt;
        eval_outer_point(&R_out, &ctx->R, out_idx);
        ec_neg_pt(&neg_Rout, &R_out);
        ec_add_affine(&base_pt, &ctx->T, &neg_Rout); /* T - R_out */

        if (base_pt.infinity) {
            for (uint32_t i = 0; i < in_sz; ++i) {
                if (neg_in[i].infinity) {
                    /* T - R == O => P_L == O (center index L_half_count - 1) */
                    cmitm_check_candidate(ctx, ctx->L_half_count - 1ULL, base_flat + i);
                } else {
                    ht_probe_x(ctx, neg_in[i].x.d[0], base_flat + i);
                }
            }
            continue;
        }

        uint32_t nv = 0U;
        for (uint32_t i = 0; i < in_sz; ++i) {
            if (neg_in[i].infinity) {
                ht_probe_x(ctx, base_pt.x.d[0], base_flat + i);
            } else if (u256_eq(&base_pt.x, &neg_in[i].x)) {
                pt_affine exact;
                ec_add_affine(&exact, &base_pt, &neg_in[i]);
                if (exact.infinity) {
                    cmitm_check_candidate(ctx, ctx->L_half_count - 1ULL, base_flat + i);
                } else {
                    ht_probe_x(ctx, exact.x.d[0], base_flat + i);
                }
            } else {
                fe_sub(&dx[nv], &neg_in[i].x, &base_pt.x);
                if (nv == 0U) prod[0] = dx[0];
                else fe_mul(&prod[nv], &prod[nv - 1U], &dx[nv]);
                valid_i[nv] = i;
                nv++;
            }
        }

        if (nv > 0U) {
            u256 inv_acc;
            fe_inv(&inv_acc, &prod[nv - 1U]);
            for (int32_t k = (int32_t)nv - 1; k >= 0; --k) {
                u256 inv_dx;
                if (k > 0) {
                    fe_mul(&inv_dx, &inv_acc, &prod[k - 1]);
                    u256 next_inv;
                    fe_mul(&next_inv, &inv_acc, &dx[k]);
                    inv_acc = next_inv;
                } else {
                    inv_dx = inv_acc;
                }
                uint32_t i = valid_i[k];
                u256 dy, lam, lam2, rx;
                fe_sub(&dy, &neg_in[i].y, &base_pt.y);
                fe_mul(&lam, &dy, &inv_dx);
                fe_sqr(&lam2, &lam);
                fe_sub(&rx, &lam2, &base_pt.x);
                fe_sub(&rx, &rx, &neg_in[i].x);
                ht_probe_x(ctx, rx.d[0], base_flat + i);
                if (atomic_load_explicit(&ctx->found, memory_order_relaxed)) break;
            }
        }
    }

    free(neg_in);
    free(valid_i);
    free(prod);
    free(dx);
    return NULL;
}

static void setup_half_inner_outer(half_spec_t *H) {
    H->total_size = 1ULL;
    for (int i = 0; i < H->n_dims; ++i) {
        H->total_size *= (uint64_t)(2 * H->dims[i].bound + 1);
    }
    uint64_t in_prod = 1ULL;
    int split = 0;
    for (int i = 0; i < H->n_dims; ++i) {
        uint64_t rad = (uint64_t)(2 * H->dims[i].bound + 1);
        if (in_prod * rad <= CMITM_BATCH_MAX) {
            in_prod *= rad;
            split = i + 1;
        } else {
            break;
        }
    }
    if (split == 0 && H->n_dims > 0) {
        /* Single large dimension > 2048 shouldn't happen due to radix splitting, fallback safely */
        split = 1;
        in_prod = (uint64_t)(2 * H->dims[0].bound + 1);
    }
    H->n_in = split;
    H->n_out = H->n_dims - split;
    H->in_size = (uint32_t)in_prod;
    H->out_size = H->total_size / in_prod;
}

/*
 * Exported API 2:
 *   8-Core Batch-Montgomery Symmetric-Box Curve MITM Solver
 *   Solves sum_{j=0}^{D-1} [delta_j] P_j == T with |delta_j| <= bounds[j].
 */
int ecdsa_unified_curve_box_mitm(
    int D,
    const uint64_t *pts_limbs,    /* D * 8 limbs: affine (x, y) */
    const int32_t *bounds,        /* D non-negative bounds B_j */
    const uint64_t *target_limbs, /* 8 limbs: affine (x, y) of T */
    int target_inf,
    int num_threads,
    int32_t *out_delta,
    uint64_t *out_peak_ram_bytes,
    uint64_t *out_left_stored,
    uint64_t *out_right_size
) {
    if (D < 1 || D > 32) return 0;
    memset(out_delta, 0, sizeof(int32_t) * (size_t)D);
    if (target_inf) {
        if (out_peak_ram_bytes) *out_peak_ram_bytes = 0ULL;
        if (out_left_stored) *out_left_stored = 1ULL;
        if (out_right_size) *out_right_size = 1ULL;
        return 1;
    }
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;

    /* Expand large coordinates (B_j > 10) into symmetric radix-2 split (c_lo + (2h+1)*c_hi) */
    vdim_t vdims[CMITM_MAX_VDIMS];
    int n_v = 0;
    for (int j = 0; j < D; ++j) {
        int32_t B = bounds[j];
        if (B <= 0) continue;
        pt_affine Pj;
        Pj.infinity = 0;
        memcpy(Pj.x.d, &pts_limbs[j * 8], 32);
        memcpy(Pj.y.d, &pts_limbs[j * 8 + 4], 32);

        if (B > 10 && n_v + 2 <= CMITM_MAX_VDIMS) {
            int32_t h = (int32_t)(sqrt((double)(2 * B + 1)) * 0.5);
            if (h < 2) h = 2;
            int32_t step = 2 * h + 1;
            int32_t H_hi = (B + h) / step;
            pt_affine P_hi;
            ec_mul_small_signed(&P_hi, &Pj, (int64_t)step);

            vdims[n_v].P = Pj;
            vdims[n_v].bound = h;
            vdims[n_v].orig_dim = j;
            vdims[n_v].mult = 1;
            n_v++;

            vdims[n_v].P = P_hi;
            vdims[n_v].bound = H_hi;
            vdims[n_v].orig_dim = j;
            vdims[n_v].mult = step;
            n_v++;
        } else if (n_v < CMITM_MAX_VDIMS) {
            vdims[n_v].P = Pj;
            vdims[n_v].bound = B;
            vdims[n_v].orig_dim = j;
            vdims[n_v].mult = 1;
            n_v++;
        }
    }

    if (n_v == 0) return 0;

    /* Sort virtual dims by bound descending for balanced greedy Left/Right partition */
    for (int i = 1; i < n_v; ++i) {
        vdim_t key = vdims[i];
        int j = i;
        while (j > 0 && vdims[j - 1].bound < key.bound) {
            vdims[j] = vdims[j - 1];
            j--;
        }
        vdims[j] = key;
    }

    cmitm_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.T.infinity = 0;
    memcpy(ctx.T.x.d, target_limbs, 32);
    memcpy(ctx.T.y.d, target_limbs + 4, 32);

    /* Balance log(prod_L) - 1.0 (because of 2x +-P symmetry) vs log(prod_R), keeping L_half <= 2^23 */
    double logL = -1.0, logR = 0.0;
    for (int i = 0; i < n_v; ++i) {
        double lv = log2((double)(2 * vdims[i].bound + 1));
        if ((logL <= logR && logL + lv <= 22.8) || ctx.L.n_dims == 0) {
            ctx.L.dims[ctx.L.n_dims++] = vdims[i];
            logL += lv;
        } else {
            ctx.R.dims[ctx.R.n_dims++] = vdims[i];
            logR += lv;
        }
    }
    if (ctx.R.n_dims == 0 && ctx.L.n_dims > 1) {
        ctx.R.dims[0] = ctx.L.dims[ctx.L.n_dims - 1];
        ctx.R.n_dims = 1;
        ctx.L.n_dims--;
    }

    setup_half_inner_outer(&ctx.L);
    if (ctx.R.n_dims > 0) {
        setup_half_inner_outer(&ctx.R);
    } else {
        ctx.R.n_in = 0;
        ctx.R.n_out = 0;
        ctx.R.in_size = 1U;
        ctx.R.out_size = 1ULL;
        ctx.R.total_size = 1ULL;
    }

    ctx.L_half_count = (ctx.L.total_size + 1ULL) / 2ULL;
    if (ctx.L_half_count > (1ULL << 24)) {
        return 0; /* Exceeds 24-bit index budget */
    }

    uint64_t ht_cap = 1024ULL;
    int ht_bits = 10;
    while (ht_cap < ctx.L_half_count * 2ULL) {
        ht_cap <<= 1;
        ht_bits++;
    }

    ctx.ht = (_Atomic uint64_t *)calloc((size_t)ht_cap, sizeof(_Atomic uint64_t));
    if (!ctx.ht) return 0;
    ctx.ht_cap = ht_cap;
    ctx.ht_mask = ht_cap - 1ULL;
    ctx.ht_bits = ht_bits;

    build_inner_table(&ctx.L);
    if (ctx.R.n_dims > 0) {
        build_inner_table(&ctx.R);
    } else {
        ctx.R.in_pts = (pt_affine *)malloc(sizeof(pt_affine));
        ctx.R.in_pts[0].infinity = 1;
        ctx.R.in_pts[0].x = U256_ZERO;
        ctx.R.in_pts[0].y = U256_ZERO;
    }

    if (out_peak_ram_bytes) {
        *out_peak_ram_bytes = ht_cap * sizeof(uint64_t) +
                              (uint64_t)(ctx.L.in_size + ctx.R.in_size) * sizeof(pt_affine);
    }
    if (out_left_stored) *out_left_stored = ctx.L_half_count;
    if (out_right_size) *out_right_size = ctx.R.total_size;

    atomic_init(&ctx.found, 0);
    pthread_mutex_init(&ctx.res_lock, NULL);

    pthread_t threads[8];

    /* Phase 1: Parallel Batch-Montgomery Left Table Build */
    atomic_init(&ctx.next_out, 0ULL);
    for (int t = 0; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, cmitm_build_worker, &ctx);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }

    /* Phase 2: Parallel Batch-Montgomery Right Probe */
    atomic_init(&ctx.next_out, 0ULL);
    for (int t = 0; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, cmitm_probe_worker, &ctx);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }

    int ok = atomic_load(&ctx.found);
    if (ok) {
        uint64_t remL = ctx.win_L_idx;
        for (int i = 0; i < ctx.L.n_dims; ++i) {
            uint64_t rad = (uint64_t)(2 * ctx.L.dims[i].bound + 1);
            int32_t dig = (int32_t)(remL % rad) - ctx.L.dims[i].bound;
            remL /= rad;
            out_delta[ctx.L.dims[i].orig_dim] += ctx.win_L_sign * dig * ctx.L.dims[i].mult;
        }
        uint64_t remR = ctx.win_R_idx;
        for (int i = 0; i < ctx.R.n_dims; ++i) {
            uint64_t rad = (uint64_t)(2 * ctx.R.dims[i].bound + 1);
            int32_t dig = (int32_t)(remR % rad) - ctx.R.dims[i].bound;
            remR /= rad;
            out_delta[ctx.R.dims[i].orig_dim] += dig * ctx.R.dims[i].mult;
        }
    }

    pthread_mutex_destroy(&ctx.res_lock);
    free(ctx.R.in_pts);
    free(ctx.L.in_pts);
    free(ctx.ht);
    return ok;
}
