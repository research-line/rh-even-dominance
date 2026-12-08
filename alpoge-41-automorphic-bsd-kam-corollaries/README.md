# Automorphic, Arithmetic, and Dynamical Corollaries of Alpöge's 41 Statements: Even Icosahedral Maass Automorphy, Sublogarithmic Selmer Bounds, and Explicit KAM Small Divisors — v0.1

[Deutsch](README_de.md)

**Automorphic, Arithmetic, and Dynamical Corollaries of Alpöge's 41 Statements: Even Icosahedral Maass Automorphy, Sublogarithmic Selmer Bounds, and Explicit KAM Small Divisors**, by Lukas Geiger. Version 0.1, 8 December 2026.

- Zenodo record (v0.1): [10.5281/zenodo.24978036](https://doi.org/10.5281/zenodo.24978036)
- Concept DOI (all versions, use for citation): [10.5281/zenodo.24978035](https://doi.org/10.5281/zenodo.24978035)
- Companion forensic audit: [10.5281/zenodo.24977938](https://doi.org/10.5281/zenodo.24977938) ([`../alpoge-41-lean-forensics/`](../alpoge-41-lean-forensics/))
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Conditional on specific Tier-I (pure `Mathlib`) statements in L. Alpöge's December 7, 2026 Lean 4 specification archive (`statements_only.tar.gz`), this paper proves five automorphic, arithmetic, and dynamical corollaries absent from the 41 files—backed by four cold 5-gate `0 sorry` Lean 4 implication certificates (`ResearchProofs.Projects.AlpogeCorollaries`, `3,427` lines, `leanchecker` kernel-replayed):
1. Full Artin-GRH, `Re(s)=1` non-vanishing, and Siegel-zero exclusion (`alpoge_cor1_artin_grh_and_no_siegel_zero`), plus cuspidal Langlands automorphy of all continuous irreducible `GL_2` (including even icosahedral `A_5` Maass cusp forms at `lambda = 1/4`) and `GL_3` Galois representations over `Q` (and solvable base change) from Statement 3 alone.
2. Sublogarithmic algebraic Mordell–Weil & `2`-Selmer bounds `o(log N_E)` without GRH for `L(E,s)` (from Statement 34) and uniform `p`-adic Frattini lifting `Im(rho_{E,p}) >= SL_2(Z_p)` (`alpoge_cor2_serre_padic_frattini_step_mod_psq`, from Statement 33) removing non-Cartan/big-image hypotheses in Kolyvagin's conjecture and `p`-BSD.
3. Effective simultaneous Schmidt theorem of parameter-uniform exponential tower height `<= min(3, d + 1)` and explicit KAM small-divisor & complex-strip Cauchy bounds (`alpoge_cor3_explicit_kam_small_divisor_step`, from Statement 13).
4. Fixed-prime `m`-factor Goursat–Ribet open image (`alpoge_cor4_goursat_sl2_product_surjectivity`, from Statement 33) and effective Frey–Mazur rigidity on Kani–Schanz surfaces (`p >= 17`, with Statements 26/28).
5. Explicit field-uniform `Ack(23, .)` threshold `M_expl(r, d)` for Büchi's higher-powers problem (`r >= 3`, from Statement 28).

## Files

- [English PDF](alpoge_41_corollaries_v0.1_en.pdf), 24 pages, and [source](alpoge_41_corollaries_v0.1_en.tex).
- [German PDF](alpoge_41_corollaries_v0.1_de.pdf), 19 pages, and [source](alpoge_41_corollaries_v0.1_de.tex).
- Frozen `Spec.lean`, `3,427`-line `Proof.lean`, and 4 cold 5-gate certificates: [`supplementary/lean-certificates/`](supplementary/lean-certificates/).
- [manifest.json](manifest.json) with SHA-256 and byte counts of all files.

Copyright © 2026 Lukas Geiger. Licensed under CC BY 4.0.
