#!/usr/bin/env python3
"""Standalone Artifact Verification Suite for:
  "Beyond the Lattice Barrier: Sub-27 MB 4-List Schroeppel-Shamir and
   Hybrid HNP-BKZ Curve-MITM Key Recovery on secp256k1 ECDSA"

Performs five independent checks with zero hard-coded absolute paths:
  1. Compiles ecdsa_unified_solver.c with -Wall -Wextra -Werror (zero warnings).
  2. Verifies 1,000x 256-bit CIOS Montgomery mod-n arithmetic, 50x [d]G == PK
     curve operations, and 200x Theorem BB Eisenstein mu6-129 decompositions.
  3. Runs live unseeded 2-signature zero-d-leakage SS4 attacks:
       - Binary scattered nonces (U=48 and U=56) in < 32 MB RAM
       - Eisenstein mu6-spin scattered nonces (u=20 => 6^20 ~ 3.66e15)
  4. Runs live unseeded 5D, 9D, and 17D Batch-Montgomery Curve-Box MITM attacks.
  5. Audits reference_metrics.json (if present) for consistency & < 32 MB SS4 RAM.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hnp_hybrid_benchmark import (  # noqa: E402
    DYLIB_PATH,
    MU6_SCALARS_MOD_N,
    SECP_G,
    SECP_N,
    ec_mul,
    ecdsa_sign,
    encode_scalar_mu6_129,
    fresh_unseeded_scalar,
    limbs_to_u256,
    load_unified_lib,
    u256_limbs,
    verify_pubkey_both,
)


def step1_compile() -> None:
    cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc") or "cc"
    is_darwin = platform.system() == "Darwin"
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")

    cmd = [cc, "-std=c11", "-O3"]
    if is_darwin and is_arm64:
        cmd.append("-mcpu=apple-m1")
    cmd += [
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(HERE / "ecdsa_unified_solver.c"),
        "-lm",
        "-o",
        str(DYLIB_PATH),
    ]
    subprocess.run(cmd, check=True)
    print(f"[PASS 1/5] Zero-warning C11 compilation succeeded ({DYLIB_PATH.name}).")


def step2_arithmetic_tests(lib: ctypes.CDLL) -> None:
    lib.ecdsa_sc_sub_mod_n.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ecdsa_sc_sub_mod_n.restype = None

    for _ in range(1000):
        a = secrets.randbelow(SECP_N)
        b = secrets.randbelow(SECP_N)
        out_m = (ctypes.c_uint64 * 4)()
        out_s = (ctypes.c_uint64 * 4)()
        a_c = (ctypes.c_uint64 * 4)(*u256_limbs(a))
        b_c = (ctypes.c_uint64 * 4)(*u256_limbs(b))
        lib.ecdsa_sc_mul_mod_n(out_m, a_c, b_c)
        lib.ecdsa_sc_sub_mod_n(out_s, a_c, b_c)
        assert limbs_to_u256(out_m) == (a * b) % SECP_N
        assert limbs_to_u256(out_s) == (a - b) % SECP_N

    for i in range(50):
        d = fresh_unseeded_scalar(f"Artifact-PK-{i}".encode())
        pk = ec_mul(d, SECP_G)
        assert pk is not None and verify_pubkey_both(lib, d, pk)

    for i in range(200):
        k = fresh_unseeded_scalar(f"Artifact-Mu6-{i}".encode())
        digs = encode_scalar_mu6_129(k)
        assert len(digs) == 129
        assert sum(MU6_SCALARS_MOD_N[digs[j]] * (1 << j) for j in range(129)) % SECP_N == k

    print("[PASS 2/5] Verified 1,000x CIOS Montgomery mod-n, 50x [d]G==PK, and 200x mu6-129.")


def step3_live_ss4_tests(lib: ctypes.CDLL, num_threads: int) -> None:
    # A. Binary scattered 2-signature zero-d-leakage (U=48 and U=56)
    for U in (48, 56):
        d_sec = fresh_unseeded_scalar(f"Artifact-SS4-Bin-d-{U}".encode())
        pk = ec_mul(d_sec, SECP_G)
        assert pk is not None
        k1 = fresh_unseeded_scalar(f"Artifact-SS4-Bin-k1-{U}".encode())
        k2 = fresh_unseeded_scalar(f"Artifact-SS4-Bin-k2-{U}".encode())
        r1, s1, z1 = ecdsa_sign(d_sec, f"Artifact-Bin-1-{U}".encode(), k1)
        r2, s2, z2 = ecdsa_sign(d_sec, f"Artifact-Bin-2-{U}".encode(), k2)
        u1, u2 = U // 2, U - U // 2
        rng_sys = secrets.SystemRandom()
        pos1 = sorted(rng_sys.sample(range(256), u1))
        pos2 = sorted(rng_sys.sample(range(256), u2))
        k1_known = k1 - sum(((k1 >> p) & 1) << p for p in pos1)
        k2_known = k2 - sum(((k2 >> p) & 1) << p for p in pos2)
        c1, c2 = (r2 * s1) % SECP_N, (-r1 * s2) % SECP_N
        tgt = (r2 * z1 - r1 * z2 - c1 * k1_known - c2 * k2_known) % SECP_N
        weights = [(c1 * (1 << p)) % SECP_N for p in pos1] + [(c2 * (1 << p)) % SECP_N for p in pos2]
        wl = [limb for w in weights for limb in u256_limbs(w)]
        lo, hi, ram = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        sc, tot = ctypes.c_uint32(0), ctypes.c_uint32(0)
        t0 = time.perf_counter()
        ok = lib.ecdsa_unified_ss4_solve_binary(
            U,
            (ctypes.c_uint64 * len(wl))(*wl),
            (ctypes.c_uint64 * 4)(*u256_limbs(tgt)),
            num_threads,
            ctypes.byref(lo),
            ctypes.byref(hi),
            ctypes.byref(ram),
            ctypes.byref(sc),
            ctypes.byref(tot),
        )
        dt = time.perf_counter() - t0
        assert ok == 1
        rec_bits = [((lo.value >> i) & 1) if i < 64 else ((hi.value >> (i - 64)) & 1) for i in range(U)]
        k1_rec = k1_known + sum(rec_bits[j] << pos1[j] for j in range(u1))
        d_rec = ((s1 * k1_rec - z1) * pow(r1, -1, SECP_N)) % SECP_N
        assert d_rec == d_sec and verify_pubkey_both(lib, d_rec, pk)
        assert ram.value < 32 * 1024 * 1024
        print(f"           Live SS4 Binary U={U}: {dt:.4f}s, RAM={ram.value/(1024*1024):.2f} MB, [d_rec]G==PK OK")

    # B. Eisenstein mu6-spin 2-signature zero-d-leakage (u=20 => 6^20 ~ 3.66e15)
    u_spins = 20
    d_sec = fresh_unseeded_scalar(b"Artifact-SS4-Mu6-d-20")
    pk = ec_mul(d_sec, SECP_G)
    assert pk is not None
    k1 = fresh_unseeded_scalar(b"Artifact-SS4-Mu6-k1-20")
    k2 = fresh_unseeded_scalar(b"Artifact-SS4-Mu6-k2-20")
    r1, s1, z1 = ecdsa_sign(d_sec, b"Artifact-Mu6-1", k1)
    r2, s2, z2 = ecdsa_sign(d_sec, b"Artifact-Mu6-2", k2)
    dig1, dig2 = encode_scalar_mu6_129(k1), encode_scalar_mu6_129(k2)
    pos1 = sorted(((7 * j + 3) % 129) for j in range(10))
    pos2 = sorted(((11 * j + 5) % 129) for j in range(10))
    set1, set2 = set(pos1), set(pos2)
    k1_kn = sum(MU6_SCALARS_MOD_N[dig1[i]] * (1 << i) for i in range(129) if i not in set1) % SECP_N
    k2_kn = sum(MU6_SCALARS_MOD_N[dig2[i]] * (1 << i) for i in range(129) if i not in set2) % SECP_N
    c1, c2 = (r2 * s1) % SECP_N, (-r1 * s2) % SECP_N
    tgt = (r2 * z1 - r1 * z2 - c1 * k1_kn - c2 * k2_kn) % SECP_N
    base_w = [(c1 * (1 << p)) % SECP_N for p in pos1] + [(c2 * (1 << p)) % SECP_N for p in pos2]
    wl = [limb for w in base_w for limb in u256_limbs(w)]
    out_d = (ctypes.c_int32 * u_spins)()
    ram = ctypes.c_uint64(0)
    sc, tot = ctypes.c_uint32(0), ctypes.c_uint32(0)
    t0 = time.perf_counter()
    ok = lib.ecdsa_unified_ss4_solve_mu6(
        u_spins,
        (ctypes.c_uint64 * len(wl))(*wl),
        (ctypes.c_uint64 * 4)(*u256_limbs(tgt)),
        num_threads,
        out_d,
        ctypes.byref(ram),
        ctypes.byref(sc),
        ctypes.byref(tot),
    )
    dt = time.perf_counter() - t0
    assert ok == 1
    k1_rec = (k1_kn + sum(MU6_SCALARS_MOD_N[int(out_d[j])] * (1 << pos1[j]) for j in range(10))) % SECP_N
    d_rec = ((s1 * k1_rec - z1) * pow(r1, -1, SECP_N)) % SECP_N
    assert d_rec == d_sec and verify_pubkey_both(lib, d_rec, pk)
    print(f"           Live SS4 mu6 u=20 (6^20=3.66e15): {dt:.4f}s, RAM={ram.value/(1024*1024):.2f} MB, [d_rec]G==PK OK")
    print("[PASS 3/5] Live 2-signature SS4 (binary + Eisenstein mu6-spin) 100% key recovery verified.")


def step4_live_curve_mitm_tests(lib: ctypes.CDLL, num_threads: int) -> None:
    for label, bounds in [
        ("5D_HNP_box", [48, 36, 28, 22, 18]),
        ("9D_HNP_box", [5, 5, 4, 4, 4, 4, 3, 3, 3]),
        ("17D_HNP_box", [2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
    ]:
        D = len(bounds)
        deltas = [fresh_unseeded_scalar(f"Artifact-CM-{label}-{j}".encode()) for j in range(D)]
        true_c = [secrets.randbelow(2 * b + 1) - b for b in bounds]
        d_target = sum(c * dl for c, dl in zip(true_c, deltas)) % SECP_N
        if d_target == 0:
            true_c[0] = 1
            d_target = sum(c * dl for c, dl in zip(true_c, deltas)) % SECP_N
        pts = []
        for dl in deltas:
            P = ec_mul(dl, SECP_G)
            assert P is not None
            pts.extend(u256_limbs(P[0]) + u256_limbs(P[1]))
        T = ec_mul(d_target, SECP_G)
        assert T is not None
        out_c = (ctypes.c_int32 * D)()
        ram, lsz, rsz = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        t0 = time.perf_counter()
        ok = lib.ecdsa_unified_curve_box_mitm(
            D,
            (ctypes.c_uint64 * len(pts))(*pts),
            (ctypes.c_int32 * D)(*bounds),
            (ctypes.c_uint64 * 8)(*(u256_limbs(T[0]) + u256_limbs(T[1]))),
            0,
            num_threads,
            out_c,
            ctypes.byref(ram),
            ctypes.byref(lsz),
            ctypes.byref(rsz),
        )
        dt = time.perf_counter() - t0
        assert ok == 1
        d_rec = sum(int(out_c[j]) * deltas[j] for j in range(D)) % SECP_N
        assert d_rec == d_target and verify_pubkey_both(lib, d_rec, T)
        print(f"           Live Curve-Box-MITM {label}: {dt:.4f}s, RAM={ram.value/(1024*1024):.2f} MB, [d_rec]G==PK OK")
    print("[PASS 4/5] Batch-Montgomery Symmetric-Box Curve-MITM (5D/9D/17D) 100% verified.")


def step5_verify_reference_metrics() -> None:
    m_path = HERE / "reference_metrics.json"
    if not m_path.exists():
        print("[PASS 5/5] reference_metrics.json not present (skipped).")
        return
    data = json.loads(m_path.read_text(encoding="utf-8"))

    a1 = data["scenario_a1_2sig_binary_scattered_phase_transition"]
    ss4_rows = [r for r in a1 if r.get("ss4_recovered") is not None]
    assert len(ss4_rows) == 7
    for r in ss4_rows:
        assert r["ss4_recovered"] is True
        assert r["pubkey_verified_py_and_c"] is True
        assert r["ss4_peak_ram_mb"] < 27.0, f"RAM exceeded 27 MB: {r}"
        assert r["envelope_3b_hnp_lll_hit"] is False
        assert r["ising_lll_delta075_hit"] is False
        assert r["ising_lll_delta099_hit"] is False

    a2 = data["scenario_a2_2sig_mu6_spin_scattered"]
    assert len(a2) == 3
    for r in a2:
        assert r["pubkey_verified_py_and_c"] is True
        assert r["ss4_mu6_peak_ram_mb"] < 27.0

    b1 = data["scenario_b1_multisig_lowbit_hnp_hybrid"]
    below_wall_hits = [r for r in b1 if r["bits_below_256_it_wall"] > 0 and r["hybrid_recovered"]]
    assert len(below_wall_hits) == 9
    for r in below_wall_hits:
        assert r["standalone_lll_hit"] is False
        assert r["standalone_bkz20_hit"] is False
        assert r["pubkey_verified_py_and_c"] is True

    b2 = data["scenario_b2_multisig_scattered_msb_hnp_hybrid"]
    assert len(b2) == 2
    for r in b2:
        assert r["naive_contiguous_hnp_bkz_hit"] is False
        assert r["bit_expanded_hnp_bkz_hit"] is False
        assert r["hybrid_recovered"] is True
        assert r["pubkey_verified_py_and_c"] is True

    print(
        f"[PASS 5/5] reference_metrics.json audited: {len(ss4_rows)} SS4-binary + {len(a2)} SS4-mu6 "
        f"+ {len(below_wall_hits)} below-wall B1 + {len(b2)} scattered-MSB B2 all 100% verified."
    )


if __name__ == "__main__":
    t_all = time.perf_counter()
    threads = min(8, os.cpu_count() or 4)
    step1_compile()
    lib = load_unified_lib()
    step2_arithmetic_tests(lib)
    step3_live_ss4_tests(lib, threads)
    step4_live_curve_mitm_tests(lib, threads)
    step5_verify_reference_metrics()
    print(f"\nALL ARTIFACT VERIFICATION CHECKS PASSED ({time.perf_counter() - t_all:.2f}s).")
