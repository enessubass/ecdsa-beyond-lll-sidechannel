# Artifact: Beyond the Lattice Barrier (`secp256k1` ECDSA Side-Channel Cryptanalysis)

[![CI](https://github.com/enessubass/ecdsa-beyond-lll-sidechannel/actions/workflows/ci.yml/badge.svg)](https://github.com/enessubass/ecdsa-beyond-lll-sidechannel/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25450042.svg)](https://doi.org/10.5281/zenodo.25450042) ![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![C11](https://img.shields.io/badge/C11-ARM64%20NEON%20%2B%20Portable-orange.svg) ![RAM Savings](https://img.shields.io/badge/2%5E68%20RAM-26.33%20MB%20(19%2C914x)-brightgreen.svg) ![HNP](https://img.shields.io/badge/HNP%20Beyond%20LLL-%2B40%20bits-red.svg)

**Author:** [Enes Subas](https://github.com/enessubass) · **DOI:** [`10.5281/zenodo.25450042`](https://doi.org/10.5281/zenodo.25450042) · **Paper:** [`paper.pdf`](paper/paper.pdf) / [`paper.tex`](paper/paper.tex) · **License:** [MIT](LICENSE)


This standalone artifact accompanies the paper **"Beyond the Lattice Barrier: Sub-27 MB 4-List Schroeppel--Shamir and Hybrid HNP-BKZ Curve-MITM Key Recovery on `secp256k1` ECDSA"**.

It provides a single, zero-warning (`-Wall -Wextra -Werror`) 8-core C11/arm64 NEON cryptanalysis library unifying two engines:

1. **Engine 1 (`ecdsa_unified_ss4_solve` / `_binary` / `_mu6`):** Lock-free, carry-complete ($L_0/L_1$ and $R_0/R_1$) 4-list sliced Schroeppel--Shamir solver with 16-deep software prefetch rings, compact 16-byte `hi`-sorted buckets, non-empty bucket indexing, and NEON-cleared generation-tagged L2 hash tables.
   - Cracks 2-signature zero-$d$-leakage scattered binary nonces up to $U=68$ bits ($2^{68} \approx 2.95 \times 10^{20}$) in **41.59 s** and **26.33 MB RAM** (**19,914$\times$** memory savings over naive 512 GB MITM).
   - Cracks 2-signature scattered Eisenstein $\mu_6$-spin blocks up to $6^{24} = 4.74 \times 10^{18}$ in **2.88 s** and **19.45 MB RAM** (**3,416$\times$** memory savings).
2. **Engine 2 (`ecdsa_unified_curve_box_mitm`):** 8-core Batch-Montgomery affine `secp256k1` Curve-MITM solver with automatic symmetric radix-2 splitting and $2\times$ $\pm P$ $x$-symmetry, coupled to 400-bit MPFR HNP-BKZ-20 and completely blind Dual-$\mathbf{R}^{-1}$ uncertainty boxes.
   - Breaks **+40 bits beyond the 256-bit information-theoretic lattice wall** ($M=4, L=54$ in **0.761 s**, 64.08 MB), **+32 bits** ($M=8, L=28$ in **0.070 s**, 16.05 MB), **+16 bits** ($M=16, L=15$ in **0.166 s**, 32.14 MB), and scattered corrupted-MSB windows (**0.032 s** and **0.126 s**).

## Repository Contents

| File | Description |
| :--- | :--- |
| `ecdsa_unified_solver.c` | Self-contained C11/arm64 NEON solver (with automatic scalar fallback on non-NEON CPUs). |
| `Makefile` | Portable build & verification targets (`all`, `verify`, `benchmark`, `clean`). |
| `verify_artifact.py` | Fast (~3 s) standalone verification suite (compilation, arithmetic, live SS4 + Curve-MITM, metrics audit). |
| `hnp_hybrid_benchmark.py` | Full end-to-end benchmark runner covering Scenarios A1, A2, B1, and B2 (requires SageMath with `fpylll`). |
| `reference_metrics.json` | Raw live benchmark measurements collected on Apple M1 Pro (8 performance cores). |
| `LICENSE` | MIT License. |

## Quick Start

### 1. Build and Run Fast Verification (~3 seconds, no SageMath required)

```bash
make verify
```

Or specify a custom Python interpreter (e.g., virtual environment):

```bash
make verify PYTHON=/path/to/python3
```

`verify_artifact.py` will:
1. Compile `ecdsa_unified_solver.c` with `-std=c11 -O3 -pthread -Wall -Wextra -Werror`.
2. Run 1,000 randomized 256-bit CIOS Montgomery $\bmod\,n$ checks, 50 independent `[d]G == PK` checks, and 200 Theorem BB Eisenstein $\mu_6$-129 scalar expansions.
3. Execute live, unseeded 2-signature SS4 key recovery on $U=48$, $U=56$ (binary) and $u=20$ ($6^{20} = 3.66 \times 10^{15}$, $\mu_6$-spin).
4. Execute live, unseeded 5D, 9D, and 17D Batch-Montgomery Curve-Box MITM key recovery.
5. Audit `reference_metrics.json` invariants.

### 2. Reproduce Full Paper Benchmarks (Requires SageMath 10.x + `fpylll`)

```bash
make benchmark
# Or if sage is not on PATH:
SAGE_BIN=/path/to/sage make benchmark
```

This regenerates `metrics.json` from fresh unseeded OS CSPRNG + SHA-256 256-bit `secp256k1` keys across all four scenarios (A1, A2, B1, B2) in ~2 minutes on an 8-core Apple Silicon machine.

## Blind Verification Guarantee

Every recovered secret key $d_{\text{rec}}$ in both `verify_artifact.py` and `hnp_hybrid_benchmark.py` is verified independently via $[d_{\text{rec}}]G = \mathrm{PK}$ in **both** pure Python affine arithmetic and the C11 Solinas $\mathbb{F}_p$ implementation.

## License

Released under the MIT License; see [LICENSE](LICENSE).

---

## Citation

If you use this artifact or build upon these results, please cite:

```bibtex
@misc{subas2026ecdsabeyondlll,
  author       = {Enes Subas},
  title        = {Beyond the LLL/BKZ Barrier on 256-Bit {secp256k1 ECDSA}: Low-Memory 8-Core {Schroeppel--Shamir} and Hybrid {HNP} Key Recovery},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25450042},
  url          = {https://doi.org/10.5281/zenodo.25450042}
}
```
