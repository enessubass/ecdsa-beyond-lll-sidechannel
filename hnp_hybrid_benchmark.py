#!/usr/bin/env python3
"""Yol 4: Birleşik Yan-Kanal / Kısmi & Dağınık Sızıntılı secp256k1 ECDSA Saldırı Motoru.

Gerçek 256-bit secp256k1 ECDSA imzaları (r_i, s_i, z_i) ve ekili-olmayan
OS-entropi + SHA-256 gizli anahtarları d* üzerinde:
  - Senaryo A1: 2-İmza Sıfır-d-Sızıntılı Dağınık İkili Bit Faz Geçişi Haritası
                (Klasik 3B HNP-LLL vs Bit-Genişletilmiş LLL(0.75)/LLL(0.99)/BKZ-20
                 vs 8-Çekirdekli C11/NEON Schroeppel-Shamir SS4, U=40..68)
  - Senaryo A2: 2-İmza Sıfır-d-Sızıntılı Eisenstein mu6-Spin Blokları
                (u=16, 20, 24 => 6^16, 6^20 ~ 3.66e15, 6^24 ~ 4.74e18)
  - Senaryo B1: Çok-İmzalı M in {4, 8, 16} Düşük-Bit HNP (Bilgi-Kuramsal 256-Bit
                Kafes Duvarının Ötesi: Tek Başına LLL/BKZ-20 vs Hibrit
                HNP-BKZ + C11 Batch-Montgomery Curve-MITM)
  - Senaryo B2: Çok-İmzalı M in {4, 8} Dağınık Bozuk-MSB Pencereli HNP
                (Klasik HNP-LLL %0 & Bit-Genişletilmiş BKZ %0 vs Hibrit %100)
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
_LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"
DYLIB_PATH = HERE / f"libecdsa_unified.{_LIB_EXT}"


def resolve_sage_bin() -> str:
    env_sage = os.environ.get("SAGE_BIN")
    if env_sage and Path(env_sage).exists():
        return env_sage
    found = shutil.which("sage")
    if found:
        return found
    home_local = Path.home() / ".local" / "bin" / "sage"
    if home_local.exists():
        return str(home_local)
    raise FileNotFoundError(
        "SageMath (sage) not found on PATH. Install SageMath with fpylll or set SAGE_BIN=/path/to/sage."
    )

# ==============================================================================
# 1. Exact secp256k1 Curve & Eisenstein Ring Z[omega] Constants
# ==============================================================================

SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
SECP_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
SECP_G = (SECP_GX, SECP_GY)

SECP_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
SECP_LAMBDA2 = (SECP_LAMBDA * SECP_LAMBDA) % SECP_N

# Kernel generator pi_ker = A_N + B_N * omega of Z[omega] -> Z/nZ
PI_KER_A = -64502973549206556628585045361533709077
PI_KER_B = 303414439467246543595250775667605759171

# Order matches C11 engine: {+1, +lam, +lam^2, -1, -lam, -lam^2}
MU6_Z_OMEGA = [
    (1, 0),    # +1
    (0, 1),    # +omega -> +lambda
    (-1, -1),  # +omega^2 = -1 - omega -> +lambda^2
    (-1, 0),   # -1
    (0, -1),   # -omega -> -lambda
    (1, 1),    # -omega^2 = 1 + omega -> -lambda^2
]
MU6_SCALARS_MOD_N = [
    1,
    SECP_LAMBDA,
    SECP_LAMBDA2,
    SECP_N - 1,
    (-SECP_LAMBDA) % SECP_N,
    (-SECP_LAMBDA2) % SECP_N,
]

assert (SECP_LAMBDA2 + SECP_LAMBDA + 1) % SECP_N == 0
assert (PI_KER_A + PI_KER_B * SECP_LAMBDA) % SECP_N == 0
assert PI_KER_A * PI_KER_A - PI_KER_A * PI_KER_B + PI_KER_B * PI_KER_B == SECP_N


def ec_add(p: Optional[Tuple[int, int]], q: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p is None:
        return q
    if q is None:
        return p
    x1, y1 = p
    x2, y2 = q
    if x1 == x2:
        if (y1 + y2) % SECP_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, SECP_P)) % SECP_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, SECP_P)) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)


def ec_neg(p: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p is None:
        return None
    return (p[0], (-p[1]) % SECP_P)


def ec_mul(k: int, p: Optional[Tuple[int, int]] = SECP_G) -> Optional[Tuple[int, int]]:
    k %= SECP_N
    if k == 0 or p is None:
        return None
    acc: Optional[Tuple[int, int]] = None
    base = p
    while k > 0:
        if k & 1:
            acc = ec_add(acc, base)
        base = ec_add(base, base)
        k >>= 1
    return acc


def fresh_unseeded_scalar(tag: bytes) -> int:
    """Generate an unseeded 256-bit secret scalar from OS CSPRNG + SHA-256."""
    h = hashlib.sha256(os.urandom(32) + tag + secrets.token_bytes(16)).digest()
    return 1 + (int.from_bytes(h, "big") % (SECP_N - 1))


def ecdsa_sign(d: int, msg: bytes, k_nonce: int) -> Tuple[int, int, int]:
    z = int.from_bytes(hashlib.sha256(msg).digest(), "big") % SECP_N
    R = ec_mul(k_nonce, SECP_G)
    assert R is not None
    r = R[0] % SECP_N
    assert r != 0
    s = (pow(k_nonce, -1, SECP_N) * (z + r * d)) % SECP_N
    assert s != 0
    return r, s, z


def u256_limbs(x: int) -> List[int]:
    m = (1 << 64) - 1
    x %= (1 << 256)
    return [(x >> (64 * i)) & m for i in range(4)]


def limbs_to_u256(limbs4) -> int:
    return sum(int(limbs4[i]) << (64 * i) for i in range(4))


# ==============================================================================
# 2. Exact Eisenstein mu6-Spin M=129 Encoder (Teorem BB)
# ==============================================================================

def _zomega_mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    a0, a1 = a
    b0, b1 = b
    # (a0 + a1*w)(b0 + b1*w) = (a0*b0 - a1*b1) + (a0*b1 + a1*b0 - a1*b1)*w
    return (a0 * b0 - a1 * b1, a0 * b1 + a1 * b0 - a1 * b1)


def _hex_norm(z: Tuple[int, int]) -> int:
    a, b = z
    return max(abs(a), abs(b), abs(a - b))


def encode_scalar_mu6_129(k: int) -> List[int]:
    """Exact backtrack-free O(129) Eisenstein mu6-spin expansion (Teorem BB)."""
    k %= SECP_N
    # Round k * conj(pi_ker) / n where conj(A + B*w) = (A - B) - B*w
    num0 = k * (PI_KER_A - PI_KER_B)
    num1 = -k * PI_KER_B
    q0 = (2 * num0 + SECP_N) // (2 * SECP_N)
    q1 = (2 * num1 + SECP_N) // (2 * SECP_N)
    p0, p1 = _zomega_mul((q0, q1), (PI_KER_A, PI_KER_B))
    r = (k - p0, -p1)

    # Check nearby Voronoi shifts to ensure odd (not divisible by 2) & minimal hex norm <= 2^129 - 1
    best_r = None
    best_hn = 1 << 300
    for d0 in (-1, 0, 1):
        for d1 in (-1, 0, 1):
            s0, s1 = _zomega_mul((d0, d1), (PI_KER_A, PI_KER_B))
            cand = (r[0] + s0, r[1] + s1)
            if (cand[0] & 1) == 0 and (cand[1] & 1) == 0:
                continue
            hn = _hex_norm(cand)
            if hn < best_hn:
                best_hn = hn
                best_r = cand
    assert best_r is not None and best_hn <= (1 << 129) - 1
    cur = best_r

    digits: List[int] = []
    for step in range(129):
        if step == 128:
            assert cur in MU6_Z_OMEGA, f"Residual at step 128 not in mu6: {cur}"
            digits.append(MU6_Z_OMEGA.index(cur))
            break
        best_idx = -1
        best_next = None
        best_next_hn = 1 << 300
        for idx, (u0, u1) in enumerate(MU6_Z_OMEGA):
            d0 = cur[0] - u0
            d1 = cur[1] - u1
            if (d0 & 1) == 0 and (d1 & 1) == 0:
                nxt = (d0 >> 1, d1 >> 1)
                if step < 127 and (nxt[0] & 1) == 0 and (nxt[1] & 1) == 0:
                    continue
                if step == 127 and nxt not in MU6_Z_OMEGA:
                    continue
                hn = _hex_norm(nxt)
                if hn < best_next_hn:
                    best_next_hn = hn
                    best_idx = idx
                    best_next = nxt
        assert best_idx >= 0 and best_next is not None
        digits.append(best_idx)
        cur = best_next

    assert sum(MU6_SCALARS_MOD_N[digits[i]] * (1 << i) for i in range(129)) % SECP_N == k
    return digits


# ==============================================================================
# 3. C11/arm64 Unified Engine ctypes Binding
# ==============================================================================

def load_unified_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DYLIB_PATH))

    lib.ecdsa_sc_mul_mod_n.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ecdsa_sc_mul_mod_n.restype = None

    lib.ecdsa_secp256k1_pubkey.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ecdsa_secp256k1_pubkey.restype = None

    lib.ecdsa_unified_ss4_solve_binary.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ecdsa_unified_ss4_solve_binary.restype = ctypes.c_int

    lib.ecdsa_unified_ss4_solve_mu6.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ecdsa_unified_ss4_solve_mu6.restype = ctypes.c_int

    lib.ecdsa_unified_curve_box_mitm.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ecdsa_unified_curve_box_mitm.restype = ctypes.c_int

    return lib


def verify_pubkey_both(lib: ctypes.CDLL, d_rec: int, pk_expected: Tuple[int, int]) -> bool:
    """Verify [d_rec]G == PK independently in BOTH pure Python AND C11 arm64."""
    py_ok = (ec_mul(d_rec, SECP_G) == pk_expected)
    c_out = (ctypes.c_uint64 * 8)()
    d_in = (ctypes.c_uint64 * 4)(*u256_limbs(d_rec % SECP_N))
    lib.ecdsa_secp256k1_pubkey(c_out, d_in)
    c_pk = (limbs_to_u256(c_out[:4]), limbs_to_u256(c_out[4:8]))
    return py_ok and (c_pk == pk_expected)


# ==============================================================================
# 4. Single-Process SageMath fpylll Worker (LLL/BKZ Baselines & HNP Reduction)
# ==============================================================================

_SAGE_BATCH_SCRIPT = r"""
import json, math, sys, time
from fpylll import IntegerMatrix, LLL, BKZ, GSO, FPLLL
from sage.all import matrix, ZZ, vector, RealField

FPLLL.set_precision(400)
RF = RealField(400)
n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
inv2 = (n + 1) // 2

payload = json.loads(sys.stdin.read())
out = {"scenario_a_baselines": {}, "scenario_b1_reductions": [], "scenario_b2_reductions": []}

# 1. Scenario A: 3B Contiguous-Envelope HNP-LLL + Bit-Expanded Ising LLL(0.75) / LLL(0.99) / BKZ-20
for item in payload["scenario_a_cases"]:
    U = int(item["U"])
    weights = [int(x) for x in item["weights"]]
    target = int(item["target"])
    c1 = int(item["c1"])
    c2 = int(item["c2"])
    span1 = int(item["span1"])
    span2 = int(item["span2"])
    k1_unk_val = int(item["k1_unk_val"])
    k2_unk_val = int(item["k2_unk_val"])
    run_bkz = bool(item.get("run_bkz", False))

    # 1a. Classic 3B Contiguous-Envelope HNP-LLL (models k1_unk in [0, 2^span1], k2_unk in [0, 2^span2])
    # Kannan 4x4: c1*x1 + c2*x2 - target*t == 0 mod n, with |x1| <= 2^span1, |x2| <= 2^span2, t = 1
    S3 = 1 << 8
    W_max = max(1 << span1, 1 << span2)
    A3 = IntegerMatrix(4, 4)
    A3[0, 0] = S3 * n
    A3[1, 0] = S3 * c1; A3[1, 1] = 1
    A3[2, 0] = S3 * c2; A3[2, 2] = 1
    A3[3, 0] = (-S3 * target) % (S3 * n); A3[3, 3] = W_max
    t0 = time.perf_counter()
    M3 = GSO.Mat(A3, float_type='mpfr')
    LLL.Reduction(M3, delta=0.99)()
    t_3b = time.perf_counter() - t0
    hit_3b = False
    for r in range(4):
        if A3[r, 0] == 0 and abs(A3[r, 3]) == W_max:
            sgn = 1 if int(A3[r, 3]) > 0 else -1
            x1_c = int(A3[r, 1]) * sgn
            x2_c = int(A3[r, 2]) * sgn
            if x1_c == k1_unk_val and x2_c == k2_unk_val:
                hit_3b = True
                break

    # 1b. Bit-Expanded Ising Kannan Lattice (dim = U + 2)
    wh = [(w * inv2) % n for w in weights]
    tc = (target - sum(wh)) % n
    D = U + 2
    S = 4

    def run_ising_lattice(delta_val, bkz_beta=0):
        A = IntegerMatrix(D, D)
        A[0, 0] = S * n
        for i in range(U):
            A[i + 1, 0] = S * wh[i]
            A[i + 1, i + 1] = 1
        A[U + 1, 0] = (-S * tc) % (S * n)
        A[U + 1, U + 1] = 1
        t_s = time.perf_counter()
        Mg = GSO.Mat(A, float_type='mpfr')
        lo = LLL.Reduction(Mg, delta=delta_val)
        lo()
        if bkz_beta > 0:
            BKZ.Reduction(Mg, lo, BKZ.Param(block_size=bkz_beta))()
        dt = time.perf_counter() - t_s
        for r in range(D):
            if A[r, 0] == 0 and abs(A[r, U + 1]) == 1 and all(abs(A[r, i + 1]) == 1 for i in range(U)):
                sgn = int(A[r, U + 1])
                cand = [1 if int(A[r, i + 1]) * sgn == 1 else 0 for i in range(U)]
                if sum(c * wi for c, wi in zip(cand, weights)) % n == target:
                    return True, dt
        return False, dt

    hit_lll75, t_lll75 = run_ising_lattice(0.75, 0)
    hit_lll99, t_lll99 = run_ising_lattice(0.99, 0)
    hit_bkz20, t_bkz20 = (None, None)
    if run_bkz:
        hit_bkz20, t_bkz20 = run_ising_lattice(0.99, 20)

    out["scenario_a_baselines"][str(U)] = {
        "envelope_3b_lll_hit": hit_3b,
        "envelope_3b_lll_s": round(t_3b, 4),
        "ising_lll_delta075_hit": hit_lll75,
        "ising_lll_delta075_s": round(t_lll75, 4),
        "ising_lll_delta099_hit": hit_lll99,
        "ising_lll_delta099_s": round(t_lll99, 4),
        "ising_bkz20_hit": hit_bkz20,
        "ising_bkz20_s": round(t_bkz20, 4) if t_bkz20 is not None else None,
    }

# 2. Scenario B1: M in {4, 8, 16} Low-Bit Contiguous HNP (Standalone LLL vs BKZ-20 vs Hybrid Reduction)
for case in payload["scenario_b1_cases"]:
    M = int(case["M"])
    L = int(case["L"])
    ts = [int(x) for x in case["ts"]]
    us = [int(x) for x in case["us"]]
    S = 1 << L
    D = M + 1

    def solve_hnp_lattice(use_bkz):
        A = IntegerMatrix(D, D)
        for i in range(M):
            A[i, i] = n * S
        for i in range(M):
            A[M, i] = ts[i] * S
        A[M, M] = 1
        U = IntegerMatrix.identity(D)
        t_s = time.perf_counter()
        Mg = GSO.Mat(A, U=U, float_type='mpfr')
        lo = LLL.Reduction(Mg, delta=0.99)
        lo()
        if use_bkz:
            BKZ.Reduction(Mg, lo, BKZ.Param(block_size=min(D, 20)))()
        dt = time.perf_counter() - t_s

        # Exact MPFR Babai rounding: c_round = round(y * R^{-1})
        R_rf = matrix(RF, [[RF(int(A[r, c])) for c in range(D)] for r in range(D)])
        R_inv = R_rf.inverse()
        y_vec = vector(RF, [RF(-us[i] * S + (1 << 255)) for i in range(M)] + [RF(1 << 255)])
        c_float = y_vec * R_inv
        c_round = [int(x.round()) for x in c_float]

        # Key coordinate of reduced basis row j is A[j, M] (which equals U[j, M]!)
        deltas = [int(A[j, M]) % n for j in range(D)]
        d0 = sum(c_round[j] * deltas[j] for j in range(D)) % n

        # 100% blind Dual-R^-1 std dev & deterministic L1 bounds
        sigmas = []
        l1_bounds = []
        for j in range(D):
            col = [float(R_inv[i, j]) for i in range(D)]
            l1 = (2.0 ** 255) * sum(abs(x) for x in col)
            sig = (2.0 ** 256 / math.sqrt(12.0)) * math.sqrt(sum(x * x for x in col))
            sigmas.append(sig)
            l1_bounds.append(int(math.ceil(l1 + 0.5)))

        # Also check exact Babai Nearest Plane for standalone LLL/BKZ baseline
        # (Exact MPFR GSO)
        Bstar = [[RF(0)] * D for _ in range(D)]
        norms2 = [RF(0)] * D
        R_list = [[RF(int(A[r, c])) for c in range(D)] for r in range(D)]
        for i in range(D):
            v = list(R_list[i])
            for j in range(i):
                mu = sum(R_list[i][c] * Bstar[j][c] for c in range(D)) / norms2[j]
                for c in range(D):
                    v[c] -= mu * Bstar[j][c]
            Bstar[i] = v
            norms2[i] = sum(x * x for x in v)
        w = [RF(x) for x in y_vec]
        c_np = [0] * D
        for j in range(D - 1, -1, -1):
            cj = int((sum(w[c] * Bstar[j][c] for c in range(D)) / norms2[j]).round())
            c_np[j] = cj
            for c in range(D):
                w[c] -= RF(cj) * R_list[j][c]
        d_np = sum(c_np[j] * deltas[j] for j in range(D)) % n

        return {
            "elapsed_s": dt,
            "d0_round": str(d0),
            "d0_babai_np": str(d_np),
            "deltas": [str(x) for x in deltas],
            "sigmas": sigmas,
            "l1_bounds": l1_bounds,
        }

    res_lll = solve_hnp_lattice(False)
    res_bkz = solve_hnp_lattice(True)
    out["scenario_b1_reductions"].append({
        "case_id": case["case_id"],
        "M": M,
        "L": L,
        "lll": res_lll,
        "bkz20": res_bkz,
    })

# 3. Scenario B2: Scattered Corrupted-MSB Windows HNP (M in {4, 8})
for case in payload["scenario_b2_cases"]:
    M = int(case["M"])
    L = int(case["L"])
    ts = [int(x) for x in case["ts"]]
    us = [int(x) for x in case["us"]]
    k_known = [int(x) for x in case["k_known"]]
    sc_pos = [(int(a), int(b)) for a, b in case["sc_pos"]]
    W = len(sc_pos)
    S = 1 << L

    # 3a. Naive contiguous HNP-BKZ ignoring scattered unknown bits
    D0 = M + 1
    A0 = IntegerMatrix(D0, D0)
    for i in range(M): A0[i, i] = n * S
    for i in range(M): A0[M, i] = ts[i] * S
    A0[M, M] = 1
    Mg0 = GSO.Mat(A0, float_type='mpfr')
    lo0 = LLL.Reduction(Mg0, delta=0.99); lo0()
    BKZ.Reduction(Mg0, lo0, BKZ.Param(block_size=min(D0, 20)))()
    R0_rf = matrix(RF, [[RF(int(A0[r, c])) for c in range(D0)] for r in range(D0)])
    y0 = vector(RF, [RF((k_known[i] - us[i]) * S + (1 << 255)) for i in range(M)] + [RF(1 << 255)])
    c0_round = [int(x.round()) for x in (y0 * R0_rf.inverse())]
    d0_naive = sum(c0_round[j] * (int(A0[j, M]) % n) for j in range(D0)) % n

    # 3b. Bit-Expanded Scattered HNP-BKZ (dim = M + 1 + W)
    D = M + 1 + W
    A = IntegerMatrix(D, D)
    for i in range(M): A[i, i] = n * S
    for i in range(M): A[M, i] = ts[i] * S
    A[M, M] = 1
    for j, (si, p) in enumerate(sc_pos):
        A[M + 1 + j, si] = (-(1 << p)) * S
        A[M + 1 + j, M + 1 + j] = (1 << 256)
    t_s = time.perf_counter()
    Mg = GSO.Mat(A, float_type='mpfr')
    lo = LLL.Reduction(Mg, delta=0.99); lo()
    BKZ.Reduction(Mg, lo, BKZ.Param(block_size=min(D, 20)))()
    dt = time.perf_counter() - t_s

    R_rf = matrix(RF, [[RF(int(A[r, c])) for c in range(D)] for r in range(D)])
    R_inv = R_rf.inverse()
    y_vec = vector(RF, [RF((k_known[i] - us[i]) * S + (1 << 255)) for i in range(M)] + [RF(1 << 255)] * (1 + W))
    c_round = [int(x.round()) for x in (y_vec * R_inv)]
    deltas = [int(A[j, M]) % n for j in range(D)]
    d0_exp = sum(c_round[j] * deltas[j] for j in range(D)) % n

    sigmas = []
    for j in range(D):
        col = [float(R_inv[i, j]) for i in range(D)]
        var = sum((col[i]**2) * (2.0**512 / 12.0) for i in range(M + 1)) + sum((col[i]**2) * (2.0**510) for i in range(M + 1, D))
        sigmas.append(math.sqrt(var))

    out["scenario_b2_reductions"].append({
        "case_id": case["case_id"],
        "M": M,
        "L": L,
        "W_sc": W,
        "naive_bkz_d": str(d0_naive),
        "expanded_bkz_d": str(d0_exp),
        "bkz_elapsed_s": dt,
        "deltas": [str(x) for x in deltas],
        "sigmas": sigmas,
    })

print(json.dumps(out, default=float))
"""


def run_sage_batch(payload: Dict[str, object]) -> Dict[str, object]:
    proc = subprocess.run(
        [resolve_sage_bin(), "-c", _SAGE_BATCH_SCRIPT],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SageMath failed (rc={proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


# ==============================================================================
# 5. Hybrid C11 Curve-MITM Blind Box Solver (Progressive Widening)
# ==============================================================================

def solve_hybrid_curve_mitm(
    lib: ctypes.CDLL,
    d0: int,
    deltas: List[int],
    sigmas: List[float],
    l1_bounds: Optional[List[int]],
    pk_expected: Tuple[int, int],
    num_threads: int = 8,
    max_box_log2: float = 44.5,
) -> Dict[str, object]:
    """100% blind progressive-radius Curve-Box MITM: never touches d*!"""
    if verify_pubkey_both(lib, d0, pk_expected):
        return {
            "recovered": True,
            "d_rec": d0,
            "mitm_elapsed_s": 0.0,
            "mitm_peak_ram_mb": 0.0,
            "box_log2": 0.0,
            "kappa_used": 0.0,
            "left_stored": 1,
            "right_size": 1,
            "stage": "babai_direct",
        }

    D_orig = len(deltas)
    P_d0 = ec_mul(d0, SECP_G)
    T = ec_add(pk_expected, ec_neg(P_d0))
    assert T is not None

    # Filter out basis vectors with delta_j == 0 (mod n), which contribute [0]G = O to PK
    active_idx = [j for j in range(D_orig) if (deltas[j] % SECP_N) != 0]
    D = len(active_idx)
    if D == 0:
        return {
            "recovered": False,
            "d_rec": None,
            "mitm_elapsed_s": 0.0,
            "mitm_peak_ram_mb": 0.0,
            "box_log2": 0.0,
            "stage": "no_active_deltas",
        }

    deltas_act = [deltas[j] for j in active_idx]
    sigmas_act = [sigmas[j] for j in active_idx]
    l1_act = [l1_bounds[j] for j in active_idx] if l1_bounds is not None else None

    pts_limbs: List[int] = []
    for dl in deltas_act:
        P = ec_mul(dl, SECP_G)
        assert P is not None
        pts_limbs.extend(u256_limbs(P[0]))
        pts_limbs.extend(u256_limbs(P[1]))

    t_limbs = u256_limbs(T[0]) + u256_limbs(T[1])
    pts_c = (ctypes.c_uint64 * len(pts_limbs))(*pts_limbs)
    t_c = (ctypes.c_uint64 * 8)(*t_limbs)

    # Progressive blind schedules: tight +-1 -> medium -> wide -> deterministic L1
    schedules: List[Tuple[str, List[int]]] = []
    for name, mult, add_bias, cutoff in [
        ("pm1_tight", 0.0, 1.0, 0.20),
        ("1.4sigma", 1.4, 0.15, 0.22),
        ("1.7sigma", 1.7, 0.30, 0.22),
        ("2.2sigma", 2.2, 0.35, 0.18),
        ("2.8sigma", 2.8, 0.45, 0.12),
    ]:
        if name == "pm1_tight":
            b = [0 if s < cutoff else 1 for s in sigmas_act]
        else:
            b = [0 if s < cutoff else int(math.ceil(mult * s + add_bias)) for s in sigmas_act]
        if l1_act is not None:
            b = [min(b[j], l1_act[j]) for j in range(D)]
        schedules.append((name, b))
    if l1_act is not None:
        schedules.append(("L1_exact", list(l1_act)))

    total_t = 0.0
    peak_ram_all = 0
    seen_boxes = set()

    for stage_name, bounds in schedules:
        bt = tuple(bounds)
        if bt in seen_boxes:
            continue
        seen_boxes.add(bt)
        box_log2 = sum(math.log2(2 * b + 1) for b in bounds if b > 0)
        if box_log2 > max_box_log2 or box_log2 == 0.0:
            continue

        out_delta = (ctypes.c_int32 * D)()
        ram_b = ctypes.c_uint64(0)
        lsz = ctypes.c_uint64(0)
        rsz = ctypes.c_uint64(0)
        t0 = time.perf_counter()
        ok = lib.ecdsa_unified_curve_box_mitm(
            D,
            pts_c,
            (ctypes.c_int32 * D)(*bounds),
            t_c,
            0,
            num_threads,
            out_delta,
            ctypes.byref(ram_b),
            ctypes.byref(lsz),
            ctypes.byref(rsz),
        )
        dt = time.perf_counter() - t0
        total_t += dt
        peak_ram_all = max(peak_ram_all, ram_b.value)

        if ok == 1:
            d_rec = (d0 + sum(int(out_delta[j]) * deltas_act[j] for j in range(D))) % SECP_N
            assert verify_pubkey_both(lib, d_rec, pk_expected), "Curve-MITM hit failed [d_rec]G == PK!"
            return {
                "recovered": True,
                "d_rec": d_rec,
                "mitm_elapsed_s": total_t,
                "mitm_peak_ram_mb": round(peak_ram_all / (1024 * 1024), 3),
                "box_log2": round(box_log2, 2),
                "stage": stage_name,
                "left_stored": int(lsz.value),
                "right_size": int(rsz.value),
            }

    return {
        "recovered": False,
        "d_rec": None,
        "mitm_elapsed_s": total_t,
        "mitm_peak_ram_mb": round(peak_ram_all / (1024 * 1024), 3),
        "box_log2": None,
        "stage": "exceeded_budget",
    }


# ==============================================================================
# 6. Main Benchmark Runner
# ==============================================================================

def run_full_benchmark(include_u68: bool = True, num_threads: int = 8) -> Dict[str, object]:
    lib = load_unified_lib()
    t_suite_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Prepare ALL Scenario A1, B1, B2 real 256-bit secp256k1 instances
    # ------------------------------------------------------------------
    a1_U_list = [40, 48, 56, 60, 64, 66, 68] if include_u68 else [40, 48, 56, 60, 64]
    a1_lll_only_list = [72]  # Pin exact fpylll LLL(0.99) collapse wall!
    a1_instances: Dict[int, Dict[str, object]] = {}
    sage_a_cases: List[Dict[str, object]] = []

    rng_sys = secrets.SystemRandom()
    for U in a1_U_list + a1_lll_only_list:
        d_sec = fresh_unseeded_scalar(f"ECDSA-HNP-A1-d-U{U}".encode())
        pk = ec_mul(d_sec, SECP_G)
        assert pk is not None
        k1 = fresh_unseeded_scalar(f"ECDSA-HNP-A1-k1-U{U}".encode())
        k2 = fresh_unseeded_scalar(f"ECDSA-HNP-A1-k2-U{U}".encode())
        r1, s1, z1 = ecdsa_sign(d_sec, f"ECDSA-HNP-A1-Sig1-U{U}".encode(), k1)
        r2, s2, z2 = ecdsa_sign(d_sec, f"ECDSA-HNP-A1-Sig2-U{U}".encode(), k2)

        u1 = U // 2
        u2 = U - u1
        # Realistic physical side-channel geometry: uniformly random scattered unknown bit positions across [0..255]
        pos1 = sorted(rng_sys.sample(range(256), u1))
        pos2 = sorted(rng_sys.sample(range(256), u2))
        assert len(set(pos1)) == u1 and len(set(pos2)) == u2

        k1_known, k1_unk_val = k1, 0
        for p in pos1:
            if (k1 >> p) & 1:
                k1_known -= (1 << p)
                k1_unk_val += (1 << p)
        k2_known, k2_unk_val = k2, 0
        for p in pos2:
            if (k2 >> p) & 1:
                k2_known -= (1 << p)
                k2_unk_val += (1 << p)

        # Eliminate d completely: r2*s1*k1 - r1*s2*k2 == r2*z1 - r1*z2 (mod n)
        c1 = (r2 * s1) % SECP_N
        c2 = (-r1 * s2) % SECP_N
        rhs = (r2 * z1 - r1 * z2) % SECP_N
        target = (rhs - c1 * k1_known - c2 * k2_known) % SECP_N
        weights = [(c1 * (1 << p)) % SECP_N for p in pos1] + [(c2 * (1 << p)) % SECP_N for p in pos2]
        assert (c1 * k1_unk_val + c2 * k2_unk_val) % SECP_N == target

        a1_instances[U] = {
            "d_sec": d_sec, "pk": pk,
            "r1": r1, "s1": s1, "z1": z1, "k1_known": k1_known, "pos1": pos1,
            "r2": r2, "s2": s2, "z2": z2, "k2_known": k2_known, "pos2": pos2,
            "weights": weights, "target": target,
        }
        sage_a_cases.append({
            "U": U,
            "weights": [str(w) for w in weights],
            "target": str(target),
            "c1": str(c1),
            "c2": str(c2),
            "span1": max(pos1) + 1,
            "span2": max(pos2) + 1,
            "k1_unk_val": str(k1_unk_val),
            "k2_unk_val": str(k2_unk_val),
            "run_bkz": (U in (40, 48, 56, 64, 68)),
        })

    # Prepare Scenario B1 real ECDSA instances: M in {4, 8, 16}
    b1_grid = [
        (4, [66, 64, 60, 58, 56, 54]),
        (8, [34, 32, 31, 30, 29, 28]),
        (16, [19, 18, 17, 16, 15]),
    ]
    b1_truth: Dict[str, Dict[str, object]] = {}
    sage_b1_cases: List[Dict[str, object]] = []

    for M, L_list in b1_grid:
        for L in L_list:
            cid = f"M{M}_L{L}"
            ell = 256 - L
            d_sec = fresh_unseeded_scalar(f"ECDSA-HNP-B1-{cid}".encode())
            pk = ec_mul(d_sec, SECP_G)
            assert pk is not None
            ts, us = [], []
            for i in range(M):
                # Real ECDSA signature with random 256-bit nonce; side-channel leaks top L MSBs
                k_full = fresh_unseeded_scalar(f"ECDSA-HNP-B1-{cid}-k{i}".encode())
                r_i, s_i, z_i = ecdsa_sign(d_sec, f"ECDSA-HNP-B1-{cid}-msg{i}".encode(), k_full)
                k_high = k_full - (k_full & ((1 << ell) - 1))
                # k_low = k_full - k_high = (s_i^-1 * r_i)*d + (s_i^-1 * z_i - k_high) mod n
                inv_s = pow(s_i, -1, SECP_N)
                t_i = (inv_s * r_i) % SECP_N
                u_i = (inv_s * z_i - k_high) % SECP_N
                assert (t_i * d_sec + u_i) % SECP_N == (k_full & ((1 << ell) - 1))
                ts.append(t_i)
                us.append(u_i)
            b1_truth[cid] = {"d_sec": d_sec, "pk": pk, "M": M, "L": L}
            sage_b1_cases.append({
                "case_id": cid, "M": M, "L": L,
                "ts": [str(x) for x in ts], "us": [str(x) for x in us],
            })

    # Prepare Scenario B2: Scattered Corrupted-MSB Windows HNP (M=4 and M=8)
    b2_specs = [
        ("M4_L64_Wsc16", 4, 64, 4),   # 4 sigs, 64 leaked MSBs minus 4 scattered unknown bits/sig => net 240 bits (-16 below 256!)
        ("M8_L32_Wsc12", 8, 32, 0),   # custom 12 scattered bits across 8 sigs => net 244 bits (-12 below 256!)
    ]
    b2_truth: Dict[str, Dict[str, object]] = {}
    sage_b2_cases: List[Dict[str, object]] = []
    rng_sys = secrets.SystemRandom()

    for cid, M, L, w_per in b2_specs:
        ell = 256 - L
        d_sec = fresh_unseeded_scalar(f"ECDSA-HNP-B2-{cid}".encode())
        pk = ec_mul(d_sec, SECP_G)
        assert pk is not None
        ts, us, k_known, sc_pos = [], [], [], []
        mask_low = (1 << ell) - 1
        for i in range(M):
            k_full = fresh_unseeded_scalar(f"ECDSA-HNP-B2-{cid}-k{i}".encode())
            r_i, s_i, z_i = ecdsa_sign(d_sec, f"ECDSA-HNP-B2-{cid}-msg{i}".encode(), k_full)
            inv_s = pow(s_i, -1, SECP_N)
            t_i = (inv_s * r_i) % SECP_N
            u_i = (inv_s * z_i) % SECP_N
            ts.append(t_i)
            us.append(u_i)
            n_w = w_per if w_per > 0 else (2 if i < 4 else 1)  # 4*2 + 4*1 = 12 scattered bits
            pos = sorted(rng_sys.sample(range(ell + 2, 255), n_w))
            kk = k_full - (k_full & mask_low)
            for p in pos:
                if (k_full >> p) & 1:
                    kk -= (1 << p)
                sc_pos.append([i, p])
            k_known.append(kk)
        b2_truth[cid] = {"d_sec": d_sec, "pk": pk, "M": M, "L": L, "W_sc": len(sc_pos)}
        sage_b2_cases.append({
            "case_id": cid, "M": M, "L": L,
            "ts": [str(x) for x in ts],
            "us": [str(x) for x in us],
            "k_known": [str(x) for x in k_known],
            "sc_pos": sc_pos,
        })

    print("[1/4] SageMath fpylll (LLL/BKZ-20 baseline & HNP indirgeme) çalıştırılıyor...", flush=True)
    t_sage0 = time.perf_counter()
    sage_res = run_sage_batch({
        "scenario_a_cases": sage_a_cases,
        "scenario_b1_cases": sage_b1_cases,
        "scenario_b2_cases": sage_b2_cases,
    })
    sage_total_s = time.perf_counter() - t_sage0
    print(f"      SageMath toplu koşumu tamamlandı ({sage_total_s:.2f}s).", flush=True)

    # ------------------------------------------------------------------
    # Run Scenario A1: C11/NEON Unified SS4 Binary on U = 40..68
    # ------------------------------------------------------------------
    print("[2/4] Senaryo A1: 8-Çekirdekli C11/NEON SS4 (U=40..68, sıfır d-sızıntısı) çalıştırılıyor...", flush=True)
    scenario_a1_rows: List[Dict[str, object]] = []
    for U in a1_U_list + a1_lll_only_list:
        base = sage_res["scenario_a_baselines"][str(U)]
        row: Dict[str, object] = {
            "U_scattered_bits": U,
            "search_space_str": f"2^{U} = {1 << U:,}",
            "d_bits_leaked": 0,
            "naive_2list_mitm_ram_gb": round(((1 << (U // 2)) * 32) / (1024 ** 3), 3),
            "envelope_3b_hnp_lll_hit": base["envelope_3b_lll_hit"],
            "ising_lll_delta075_hit": base["ising_lll_delta075_hit"],
            "ising_lll_delta075_s": base["ising_lll_delta075_s"],
            "ising_lll_delta099_hit": base["ising_lll_delta099_hit"],
            "ising_lll_delta099_s": base["ising_lll_delta099_s"],
            "ising_bkz20_hit": base["ising_bkz20_hit"],
            "ising_bkz20_s": base["ising_bkz20_s"],
        }
        if U in a1_U_list:
            inst = a1_instances[U]
            wl: List[int] = []
            for w in inst["weights"]:
                wl.extend(u256_limbs(w))
            lo, hi, ram = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            sc, tot = ctypes.c_uint32(0), ctypes.c_uint32(0)
            t0 = time.perf_counter()
            ok = lib.ecdsa_unified_ss4_solve_binary(
                U,
                (ctypes.c_uint64 * len(wl))(*wl),
                (ctypes.c_uint64 * 4)(*u256_limbs(inst["target"])),
                num_threads,
                ctypes.byref(lo),
                ctypes.byref(hi),
                ctypes.byref(ram),
                ctypes.byref(sc),
                ctypes.byref(tot),
            )
            dt = time.perf_counter() - t0
            assert ok == 1, f"C11 SS4 failed at U={U}"

            pos1, pos2 = inst["pos1"], inst["pos2"]
            u1, u2 = len(pos1), len(pos2)
            rec_bits = [((lo.value >> i) & 1) if i < 64 else ((hi.value >> (i - 64)) & 1) for i in range(U)]
            k1_rec = inst["k1_known"] + sum(rec_bits[j] << pos1[j] for j in range(u1))
            k2_rec = inst["k2_known"] + sum(rec_bits[u1 + j] << pos2[j] for j in range(u2))
            d1 = ((inst["s1"] * k1_rec - inst["z1"]) * pow(inst["r1"], -1, SECP_N)) % SECP_N
            d2 = ((inst["s2"] * k2_rec - inst["z2"]) * pow(inst["r2"], -1, SECP_N)) % SECP_N
            assert d1 == d2 == inst["d_sec"]
            assert verify_pubkey_both(lib, d1, inst["pk"])

            frac = sc.value / max(tot.value, 1)
            ram_mb = ram.value / (1024 * 1024)
            row.update({
                "ss4_recovered": True,
                "ss4_elapsed_s": round(dt, 4),
                "ss4_peak_ram_mb": round(ram_mb, 3),
                "ss4_slices_scanned": int(sc.value),
                "ss4_total_slices": int(tot.value),
                "ss4_est_full_sweep_s": round(dt / max(frac, 1e-6), 2),
                "ram_savings_vs_naive_x": round((row["naive_2list_mitm_ram_gb"] * 1024.0) / max(ram_mb, 1e-6), 1),
                "pubkey_verified_py_and_c": True,
            })
            print(
                f"      U={U:2d}: 3B-LLL={base['envelope_3b_lll_hit']} | LLL(.75)={base['ising_lll_delta075_hit']} "
                f"| LLL(.99)={base['ising_lll_delta099_hit']} | C11-SS4={dt:.3f}s ({ram_mb:.2f} MB, "
                f"{sc.value}/{tot.value} dilim, [d]G==PK OK)",
                flush=True,
            )
        else:
            row.update({"ss4_recovered": None, "note": "LLL(0.99)/BKZ-20 çöküş duvarı doğrulama noktası"})
            print(
                f"      U={U:2d}: 3B-LLL={base['envelope_3b_lll_hit']} | LLL(.75)={base['ising_lll_delta075_hit']} "
                f"| LLL(.99)={base['ising_lll_delta099_hit']} | BKZ-20={base['ising_bkz20_hit']} (Hermite duvarı)",
                flush=True,
            )
        scenario_a1_rows.append(row)

    # ------------------------------------------------------------------
    # Run Scenario A2: C11/NEON Unified SS4 Eisenstein mu6-Spin Mode (u=16, 20, 24)
    # ------------------------------------------------------------------
    print("[3/4] Senaryo A2: 2-İmza Sıfır-d Eisenstein mu6-Spin SS4 (6^16, 6^20, 6^24) çalıştırılıyor...", flush=True)
    scenario_a2_rows: List[Dict[str, object]] = []
    for u_spins in [16, 20, 24]:
        d_sec = fresh_unseeded_scalar(f"ECDSA-HNP-A2-mu6-d-u{u_spins}".encode())
        pk = ec_mul(d_sec, SECP_G)
        assert pk is not None
        k1 = fresh_unseeded_scalar(f"ECDSA-HNP-A2-mu6-k1-u{u_spins}".encode())
        k2 = fresh_unseeded_scalar(f"ECDSA-HNP-A2-mu6-k2-u{u_spins}".encode())
        r1, s1, z1 = ecdsa_sign(d_sec, f"ECDSA-HNP-A2-mu6-Sig1-u{u_spins}".encode(), k1)
        r2, s2, z2 = ecdsa_sign(d_sec, f"ECDSA-HNP-A2-mu6-Sig2-u{u_spins}".encode(), k2)

        dig1 = encode_scalar_mu6_129(k1)
        dig2 = encode_scalar_mu6_129(k2)
        u1 = u_spins // 2
        u2 = u_spins - u1
        pos1 = sorted(((7 * j + 3) % 129) for j in range(u1))
        pos2 = sorted(((11 * j + 5) % 129) for j in range(u2))
        set1, set2 = set(pos1), set(pos2)

        k1_known = sum(MU6_SCALARS_MOD_N[dig1[i]] * (1 << i) for i in range(129) if i not in set1) % SECP_N
        k2_known = sum(MU6_SCALARS_MOD_N[dig2[i]] * (1 << i) for i in range(129) if i not in set2) % SECP_N

        c1 = (r2 * s1) % SECP_N
        c2 = (-r1 * s2) % SECP_N
        rhs = (r2 * z1 - r1 * z2) % SECP_N
        target = (rhs - c1 * k1_known - c2 * k2_known) % SECP_N
        base_w = [(c1 * (1 << p)) % SECP_N for p in pos1] + [(c2 * (1 << p)) % SECP_N for p in pos2]

        wl: List[int] = []
        for w in base_w:
            wl.extend(u256_limbs(w))
        out_dig = (ctypes.c_int32 * u_spins)()
        ram = ctypes.c_uint64(0)
        sc, tot = ctypes.c_uint32(0), ctypes.c_uint32(0)

        t0 = time.perf_counter()
        ok = lib.ecdsa_unified_ss4_solve_mu6(
            u_spins,
            (ctypes.c_uint64 * len(wl))(*wl),
            (ctypes.c_uint64 * 4)(*u256_limbs(target)),
            num_threads,
            out_dig,
            ctypes.byref(ram),
            ctypes.byref(sc),
            ctypes.byref(tot),
        )
        dt = time.perf_counter() - t0
        assert ok == 1, f"mu6 SS4 failed at u={u_spins}"

        k1_rec = (k1_known + sum(MU6_SCALARS_MOD_N[int(out_dig[j])] * (1 << pos1[j]) for j in range(u1))) % SECP_N
        k2_rec = (k2_known + sum(MU6_SCALARS_MOD_N[int(out_dig[u1 + j])] * (1 << pos2[j]) for j in range(u2))) % SECP_N
        d1 = ((s1 * k1_rec - z1) * pow(r1, -1, SECP_N)) % SECP_N
        d2 = ((s2 * k2_rec - z2) * pow(r2, -1, SECP_N)) % SECP_N
        assert d1 == d2 == d_sec
        assert verify_pubkey_both(lib, d1, pk)

        eq_bits = u_spins * math.log2(6.0)
        frac = sc.value / max(tot.value, 1)
        ram_mb = ram.value / (1024 * 1024)
        naive_gb = ((6 ** (u_spins // 2)) * 32) / (1024 ** 3)
        row = {
            "u_mu6_spins": u_spins,
            "search_space": f"6^{u_spins} = {6**u_spins:,}",
            "equiv_bits": round(eq_bits, 2),
            "d_bits_leaked": 0,
            "naive_2list_mitm_ram_gb": round(naive_gb, 3),
            "ss4_mu6_elapsed_s": round(dt, 4),
            "ss4_mu6_peak_ram_mb": round(ram_mb, 3),
            "ss4_slices_scanned": int(sc.value),
            "ss4_total_slices": int(tot.value),
            "ss4_est_full_sweep_s": round(dt / max(frac, 1e-6), 2),
            "pubkey_verified_py_and_c": True,
        }
        scenario_a2_rows.append(row)
        print(
            f"      mu6 u={u_spins:2d} (6^{u_spins} ~ 2^{eq_bits:.2f}): {dt:.4f}s | RAM={ram_mb:.2f} MB | "
            f"{sc.value}/{tot.value} dilim | [d]G==PK OK",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Run Scenario B1 & B2: Hybrid HNP-BKZ + C11 Batch-Montgomery Curve-MITM
    # ------------------------------------------------------------------
    print("[4/4] Senaryo B1 & B2: Çok-İmzalı HNP-LLL/BKZ vs Hibrit (BKZ + C11 Curve-MITM) çalıştırılıyor...", flush=True)
    scenario_b1_rows: List[Dict[str, object]] = []
    for red in sage_res["scenario_b1_reductions"]:
        cid = red["case_id"]
        tr = b1_truth[cid]
        d_sec, pk, M, L = tr["d_sec"], tr["pk"], tr["M"], tr["L"]

        lll_d_r = int(red["lll"]["d0_round"])
        lll_d_np = int(red["lll"]["d0_babai_np"])
        lll_hit = (lll_d_r == d_sec) or (lll_d_np == d_sec)

        bkz_d_r = int(red["bkz20"]["d0_round"])
        bkz_d_np = int(red["bkz20"]["d0_babai_np"])
        bkz_hit = (bkz_d_r == d_sec) or (bkz_d_np == d_sec)

        deltas = [int(x) for x in red["bkz20"]["deltas"]]
        sigmas = [float(x) for x in red["bkz20"]["sigmas"]]
        l1_b = [int(x) for x in red["bkz20"]["l1_bounds"]]

        hyb = solve_hybrid_curve_mitm(
            lib, bkz_d_r, deltas, sigmas, l1_b, pk, num_threads=num_threads, max_box_log2=44.5
        )
        if hyb["recovered"]:
            assert hyb["d_rec"] == d_sec

        row = {
            "case_id": cid,
            "M_signatures": M,
            "L_bits_per_sig": L,
            "total_leaked_bits_ML": M * L,
            "bits_below_256_it_wall": 256 - M * L,
            "standalone_lll_hit": lll_hit,
            "standalone_lll_s": round(red["lll"]["elapsed_s"], 4),
            "standalone_bkz20_hit": bkz_hit,
            "standalone_bkz20_s": round(red["bkz20"]["elapsed_s"], 4),
            "hybrid_recovered": hyb["recovered"],
            "hybrid_mitm_s": round(hyb["mitm_elapsed_s"], 4),
            "hybrid_total_s": round(red["bkz20"]["elapsed_s"] + hyb["mitm_elapsed_s"], 4),
            "hybrid_peak_ram_mb": hyb["mitm_peak_ram_mb"],
            "hybrid_box_log2": hyb["box_log2"],
            "hybrid_stage": hyb["stage"],
            "pubkey_verified_py_and_c": bool(hyb["recovered"]),
        }
        scenario_b1_rows.append(row)
        print(
            f"      B1 M={M:2d} L={L:2d} (ML={M*L:3d}, duvar={256-M*L:+3d} bit): "
            f"LLL={str(lll_hit):5s} | BKZ20={str(bkz_hit):5s} | Hibrit={str(hyb['recovered']):5s} "
            f"({hyb['mitm_elapsed_s']:.4f}s, RAM={hyb['mitm_peak_ram_mb']:.2f} MB, box=2^{hyb['box_log2']})",
            flush=True,
        )

    scenario_b2_rows: List[Dict[str, object]] = []
    for red in sage_res["scenario_b2_reductions"]:
        cid = red["case_id"]
        tr = b2_truth[cid]
        d_sec, pk, M, L, W_sc = tr["d_sec"], tr["pk"], tr["M"], tr["L"], tr["W_sc"]

        naive_hit = (int(red["naive_bkz_d"]) == d_sec)
        exp_bkz_d = int(red["expanded_bkz_d"])
        exp_hit = (exp_bkz_d == d_sec)

        deltas = [int(x) for x in red["deltas"]]
        sigmas = [float(x) for x in red["sigmas"]]

        # For B2 (scattered binary bits + contiguous core), Babai rounding errors are tiny (+-1..2)
        hyb = solve_hybrid_curve_mitm(
            lib, exp_bkz_d, deltas, sigmas, None, pk, num_threads=num_threads, max_box_log2=42.0
        )
        if hyb["recovered"]:
            assert hyb["d_rec"] == d_sec

        row = {
            "case_id": cid,
            "M_signatures": M,
            "L_base_msb_bits": L,
            "W_scattered_lost_bits": W_sc,
            "net_known_bits": M * L - W_sc,
            "bits_below_256_it_wall": 256 - (M * L - W_sc),
            "naive_contiguous_hnp_bkz_hit": naive_hit,
            "bit_expanded_hnp_bkz_hit": exp_hit,
            "bkz_elapsed_s": round(red["bkz_elapsed_s"], 4),
            "hybrid_recovered": hyb["recovered"],
            "hybrid_mitm_s": round(hyb["mitm_elapsed_s"], 4),
            "hybrid_total_s": round(red["bkz_elapsed_s"] + hyb["mitm_elapsed_s"], 4),
            "hybrid_peak_ram_mb": hyb["mitm_peak_ram_mb"],
            "hybrid_box_log2": hyb["box_log2"],
            "hybrid_stage": hyb["stage"],
            "pubkey_verified_py_and_c": bool(hyb["recovered"]),
        }
        scenario_b2_rows.append(row)
        print(
            f"      B2 {cid} (net={M*L-W_sc} bit, W_sc={W_sc}): "
            f"Klasik-BKZ={naive_hit} | Genisletilmis-BKZ={exp_hit} | "
            f"Hibrit={hyb['recovered']} ({hyb['mitm_elapsed_s']:.4f}s, RAM={hyb['mitm_peak_ram_mb']:.2f} MB)",
            flush=True,
        )

    total_suite_s = time.perf_counter() - t_suite_start
    metrics = {
        "meta": {
            "project": "Yol 4 — Birlesik Yan-Kanal / Kismi-Daginik Sizintili secp256k1 ECDSA Motoru",
            "curve": "secp256k1 (256-bit, gercek ECDSA imzalari, ekili-olmayan OS+SHA-256 anahtarlari)",
            "cpu_threads": num_threads,
            "compiler_flags": "clang -std=c11 -O3 -mcpu=apple-m1 -pthread -Wall -Wextra -Werror",
            "total_benchmark_elapsed_s": round(total_suite_s, 2),
            "sage_batch_elapsed_s": round(sage_total_s, 2),
        },
        "scenario_a1_2sig_binary_scattered_phase_transition": scenario_a1_rows,
        "scenario_a2_2sig_mu6_spin_scattered": scenario_a2_rows,
        "scenario_b1_multisig_lowbit_hnp_hybrid": scenario_b1_rows,
        "scenario_b2_multisig_scattered_msb_hnp_hybrid": scenario_b2_rows,
    }

    out_path = HERE / "metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nTamamlandı! Toplam süre: {total_suite_s:.2f}s -> {out_path}", flush=True)
    return metrics


def run_b2_refresh(num_threads: int = 8) -> None:
    """Re-run Scenario B2 cleanly and update metrics.json in place."""
    lib = load_unified_lib()
    b2_specs = [
        ("M4_L64_Wsc16", 4, 64, 4),
        ("M8_L32_Wsc12", 8, 32, 0),
    ]
    b2_truth: Dict[str, Dict[str, object]] = {}
    sage_b2_cases: List[Dict[str, object]] = []
    rng_sys = secrets.SystemRandom()

    for cid, M, L, w_per in b2_specs:
        ell = 256 - L
        d_sec = fresh_unseeded_scalar(f"ECDSA-HNP-B2-{cid}".encode())
        pk = ec_mul(d_sec, SECP_G)
        assert pk is not None
        ts, us, k_known, sc_pos = [], [], [], []
        mask_low = (1 << ell) - 1
        for i in range(M):
            k_full = fresh_unseeded_scalar(f"ECDSA-HNP-B2-{cid}-k{i}".encode())
            r_i, s_i, z_i = ecdsa_sign(d_sec, f"ECDSA-HNP-B2-{cid}-msg{i}".encode(), k_full)
            inv_s = pow(s_i, -1, SECP_N)
            ts.append((inv_s * r_i) % SECP_N)
            us.append((inv_s * z_i) % SECP_N)
            n_w = w_per if w_per > 0 else (2 if i < 4 else 1)
            pos = sorted(rng_sys.sample(range(ell + 2, 255), n_w))
            kk = k_full - (k_full & mask_low)
            for p in pos:
                if (k_full >> p) & 1:
                    kk -= (1 << p)
                sc_pos.append([i, p])
            k_known.append(kk)
        b2_truth[cid] = {"d_sec": d_sec, "pk": pk, "M": M, "L": L, "W_sc": len(sc_pos)}
        sage_b2_cases.append({
            "case_id": cid, "M": M, "L": L,
            "ts": [str(x) for x in ts], "us": [str(x) for x in us],
            "k_known": [str(x) for x in k_known], "sc_pos": sc_pos,
        })

    sage_res = run_sage_batch({
        "scenario_a_cases": [],
        "scenario_b1_cases": [],
        "scenario_b2_cases": sage_b2_cases,
    })

    rows: List[Dict[str, object]] = []
    for red in sage_res["scenario_b2_reductions"]:
        cid = red["case_id"]
        tr = b2_truth[cid]
        d_sec, pk, M, L, W_sc = tr["d_sec"], tr["pk"], tr["M"], tr["L"], tr["W_sc"]
        naive_hit = (int(red["naive_bkz_d"]) == d_sec)
        exp_bkz_d = int(red["expanded_bkz_d"])
        exp_hit = (exp_bkz_d == d_sec)
        deltas = [int(x) for x in red["deltas"]]
        sigmas = [float(x) for x in red["sigmas"]]

        hyb = solve_hybrid_curve_mitm(
            lib, exp_bkz_d, deltas, sigmas, None, pk, num_threads=num_threads, max_box_log2=44.5
        )
        if hyb["recovered"]:
            assert hyb["d_rec"] == d_sec

        row = {
            "case_id": cid,
            "M_signatures": M,
            "L_base_msb_bits": L,
            "W_scattered_lost_bits": W_sc,
            "net_known_bits": M * L - W_sc,
            "bits_below_256_it_wall": 256 - (M * L - W_sc),
            "naive_contiguous_hnp_bkz_hit": naive_hit,
            "bit_expanded_hnp_bkz_hit": exp_hit,
            "bkz_elapsed_s": round(red["bkz_elapsed_s"], 4),
            "hybrid_recovered": hyb["recovered"],
            "hybrid_mitm_s": round(hyb["mitm_elapsed_s"], 4),
            "hybrid_total_s": round(red["bkz_elapsed_s"] + hyb["mitm_elapsed_s"], 4),
            "hybrid_peak_ram_mb": hyb["mitm_peak_ram_mb"],
            "hybrid_box_log2": hyb["box_log2"],
            "hybrid_stage": hyb["stage"],
            "pubkey_verified_py_and_c": bool(hyb["recovered"]),
        }
        rows.append(row)
        print(
            f"B2 {cid} (net={M*L-W_sc} bit, W_sc={W_sc}): "
            f"Klasik-BKZ={naive_hit} | Genisletilmis-BKZ={exp_hit} | "
            f"Hibrit={hyb['recovered']} ({hyb['mitm_elapsed_s']:.4f}s, RAM={hyb['mitm_peak_ram_mb']:.2f} MB, "
            f"box=2^{hyb['box_log2']}, stage={hyb['stage']})",
            flush=True,
        )

    m_path = HERE / "metrics.json"
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["scenario_b2_multisig_scattered_msb_hnp_hybrid"] = rows
    m_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if "--only-b2" in sys.argv:
        run_b2_refresh(num_threads=8)
    else:
        run_full_benchmark(include_u68=True, num_threads=8)
