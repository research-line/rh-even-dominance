# From Landscape to Atlas: Multi-Route Cartography of an Ongoing Expedition Toward the Riemann Hypothesis

[![Tests & Quality Gate](https://github.com/research-line/rh-even-dominance/actions/workflows/tests.yml/badge.svg)](https://github.com/research-line/rh-even-dominance/actions/workflows/tests.yml)
[![Version](https://img.shields.io/badge/Version-3.1.2-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg)](pyproject.toml)
[![Offline](https://img.shields.io/badge/Atlas-Offline-44546a.svg)](SECURITY.md)
[![Security Policy](https://img.shields.io/badge/Security-Local--First%20%7C%20Non--Elevation-blue.svg)](SECURITY.md)
[![Atlas 3.5](https://img.shields.io/badge/Atlas-3.5-116655.svg)](paper/v3.5/)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19035640.svg)](https://doi.org/10.5281/zenodo.19035640)
[![Latest Record DOI](https://img.shields.io/badge/Zenodo%20Record-10.5281%2Fzenodo.25223490-blue.svg)](https://doi.org/10.5281/zenodo.25223490)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-research--line-purple.svg)](https://github.com/research-line)
[![Umbrella](https://img.shields.io/badge/Umbrella-open--bricks-blueviolet.svg)](https://github.com/open-bricks)
[![LLM Context](https://img.shields.io/badge/LLM%20Context-llms.txt-orange.svg)](llms.txt)

Language / Sprache: **English** | **[Deutsch](README_de.md)**

---

**Research status:** The [15 December 2026 edition](paper/v3.5/) compares three public Lean developments on the Riemann hypothesis. Part IV identifies the inputs used by each conclusion. Our independent proof remains open.

[Ten PDFs on Zenodo](https://doi.org/10.5281/zenodo.25223490) · [Sources and evidence](paper/v3.5/) · [Literature index](paper/v3.5/Literatur/) · [Checksums](paper/v3.5/SHA256.tsv)

**Companion paper.** [Sparse sampling of Laplace transforms and the zeros of zeta functions](paper/sparse-sampling/) gives a sharp sampling theorem and a local criterion in terms of nonreal poles of a series weighted by the square root of the radical. [Zenodo 0.1](https://doi.org/10.5281/zenodo.25239350) · [Reproduce the checks](paper/sparse-sampling/Calculations/README.md).

For an overview start with Part V. To check a specific route, use the arguments in Part IV and the primary sources linked from the literature index. The software version remains 3.1.2.

---

## Quick Navigation

- [1. Overview & Research Status](#from-landscape-to-atlas-multi-route-cartography-of-an-ongoing-expedition-toward-the-riemann-hypothesis)
- [2. Atlas Architecture & Multi-Route Cartography](#atlas-architecture--multi-route-cartography)
- [3. Checking a Claim](#checking-a-claim)
- [4. Discovery and Status Boundaries](#discovery-and-status-boundaries)
- [5. Citation and Machine-Readable Context](#citation-and-machine-readable-context)
- [6. Current Status](#current-status)
- [7. Paper Series (5 Parts, EN + DE)](#paper-series-5-parts-en--de)
- [8. Proof Architecture](#proof-architecture)
- [9. Key Results & Analytical Milestones](#key-results)
- [10. Public Scripts & Curated Results](#scripts)
- [11. Server Computation & Hardware Parameters](#server-computation)
- [12. Sibling Research & Tools Ecosystem](#sibling-research--tools-ecosystem)
- [13. Version History](#version-history)
- [14. Author & Liability](#author)

---

## Atlas Architecture & Multi-Route Cartography

Parts I to III test individual arguments. Part IV connects them with published proofs. Part V locates the next step for each route.

```mermaid
flowchart TD
    A["I · Li coefficients"]
    B["II · Even dominance"]
    C["III · Prime cosine sums"]
    X["External Lean developments"]
    D["IV · Which implications hold?"]
    E["V · Route index"]
    L["Literature and withdrawals"]
    A --> D
    B --> D
    C --> D
    X --> D
    D --> E
    L --> E
```

[Even Dominance of the Weil Quadratic Form as an Open Route toward the Riemann Hypothesis](https://doi.org/10.5281/zenodo.24449282) · [English](paper/even-dominance-2.3/RH_Even_Dominance_Proof_en.pdf) · [German](paper/even-dominance-2.3/RH_Even_Dominance_Proof_ger.pdf) · [Sources](paper/even-dominance-2.3/)

Companion 2.3 describes an open route from Part II as of 22 November 2026. For the updated treatment of the shift matrices see [the new Part II](paper/v3.5/RH_II_Even_Dominance.pdf).

## Checking a Claim

To follow a claim from the index to a computation, first identify the exact file by its checksum. Then compare the conclusion with the argument and hypotheses in the text.

```mermaid
sequenceDiagram
    participant R as Reader
    participant I as Index
    participant T as Part IV
    participant L as Evidence
    R->>I: Find route and version
    I-->>R: Source and scope of review
    R->>T: Compare premises and conclusion
    T-->>R: Lemma or counterexample
    R->>L: Check file and dependencies
    L-->>R: Report and limitations
```

## Discovery and Status Boundaries

To use the [interactive index](paper/v3.5/Literatur/Recherche.html), download the edition, extract it and open the HTML file locally in a browser. GitHub displays the source. The [individual assessments](paper/v3.5/Literatur/Einzelpruefungen.tsv) can also be searched directly on GitHub.

The search covers 13,854 RH records and 1,434 individual assessments, with emphasis on 2024 and 2025. A withdrawal entry reports the reason given by the source. Title screening leaves the validity of the proof open.

## Citation and Machine-Readable Context

- Landscape/Atlas Concept DOI: [10.5281/zenodo.19035640](https://doi.org/10.5281/zenodo.19035640)
- Latest verified Landscape/Atlas record: [10.5281/zenodo.25223490](https://doi.org/10.5281/zenodo.25223490) (v3.5)
- Companion Even-Dominance Concept DOI: [10.5281/zenodo.19764771](https://doi.org/10.5281/zenodo.19764771)
- Latest verified Even-Dominance record: [10.5281/zenodo.24449282](https://doi.org/10.5281/zenodo.24449282) (v2.3)
- Citation metadata: [`CITATION.cff`](CITATION.cff)
- LLM/crawler context: [`llms.txt`](llms.txt)

The 27 March 2026 submission to Communications in Mathematics (cm:17829) concerns the edition current at that time.

## Current Status

Each development has its own verification report. Part IV discusses common analytical ideas separately from shared formal dependencies. The three reports alone do not establish three independent proof ideas.

1. [Alpöge I](https://math.mit.edu/~drew/grh/)
2. [Alpöge, Anonymous & Claude](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/index.html)
3. [OpenAI 384](https://math.mit.edu/~drew/erh/)

The [dependency study](paper/v3.5/Lean/Alpoege/) examines the second development using the released export. [Both of our transfers](paper/v3.5/Lean/Comparison/) use the third.

## Paper Series (5 Parts, EN + DE)

| Part | English | German |
|---|---|---|
| I | [PDF · 19](paper/v3.5/RH_I_Foundations.pdf) · [TeX](paper/v3.5/RH_I_Foundations.tex) | [PDF · 21](paper/v3.5/RH_I_Foundations_DE.pdf) · [TeX](paper/v3.5/RH_I_Foundations_DE.tex) |
| II | [PDF · 16](paper/v3.5/RH_II_Even_Dominance.pdf) · [TeX](paper/v3.5/RH_II_Even_Dominance.tex) | [PDF · 18](paper/v3.5/RH_II_Even_Dominance_DE.pdf) · [TeX](paper/v3.5/RH_II_Even_Dominance_DE.tex) |
| III | [PDF · 29](paper/v3.5/RH_III_SpectralPaths.pdf) · [TeX](paper/v3.5/RH_III_SpectralPaths.tex) | [PDF · 32](paper/v3.5/RH_III_SpectralPaths_DE.pdf) · [TeX](paper/v3.5/RH_III_SpectralPaths_DE.tex) |
| IV | [PDF · 36](paper/v3.5/RH_IV_CrossRoute.pdf) · [TeX](paper/v3.5/RH_IV_CrossRoute.tex) | [PDF · 39](paper/v3.5/RH_IV_CrossRoute_DE.pdf) · [TeX](paper/v3.5/RH_IV_CrossRoute_DE.tex) |
| V | [PDF · 14](paper/v3.5/RH_V_Conclusio.pdf) · [TeX](paper/v3.5/RH_V_Conclusio.tex) | [PDF · 15](paper/v3.5/RH_V_Conclusio_DE.pdf) · [TeX](paper/v3.5/RH_V_Conclusio_DE.tex) |

Numbers give page counts. Earlier files directly under `paper/` remain available as historical editions.

### December 2026 Companion Preprints & Lean 4 Verification Packages (Alpöge 41 Statements)

| Package | Concept DOI | Latest Record | Scope |
|---|---|---|---|
| **[`alpoge-41-lean-forensics/`](alpoge-41-lean-forensics/)** | [10.5281/zenodo.24977938](https://doi.org/10.5281/zenodo.24977938) | [10.5281/zenodo.24977939](https://doi.org/10.5281/zenodo.24977939) (v0.1, EN 19 pp. / DE 19 pp.) | Cold Lean `v4.36.0` kernel audit (`41/41 rc=0`), 4-pillar DAG, `12+j` Ackermann ladder, Mumford–Deligne node cancellation, weight-0 motivic horizon |
| **[`alpoge-41-automorphic-bsd-kam-corollaries/`](alpoge-41-automorphic-bsd-kam-corollaries/)** | [10.5281/zenodo.24978035](https://doi.org/10.5281/zenodo.24978035) | [10.5281/zenodo.24978036](https://doi.org/10.5281/zenodo.24978036) (v0.1, EN 24 pp. / DE 19 pp.) | Five strictly conditional corollaries (even icosahedral Maass & `GL_3` automorphy, sublogarithmic Selmer bounds & `p`-adic Frattini lift, parameter-uniform KAM small divisors, `m`-factor Goursat–Ribet open image, Büchi `r >= 3`) + 4 cold 5-gate `0 sorry` Lean 4 certificates (`3,427` lines) |

---

## Proof Architecture

A finite check, an implication and a deduction from an external theorem answer different questions. Part IV illustrates the difference with a prime criterion. The lower bound along twelfth powers is equivalent to the corresponding assertion about zeros for the fixed number field. A direct proof of this bound remains open.

## Key Results

* **I** · The finite part of the Li coefficient first becomes negative at index 156. The full coefficient remains positive.
* **II** · Three modes suffice to give a negative direction for the specified difference of normalized shift matrices. Both endpoint powers are sharp.
* **III** · The cosine sums approach the Xi function on compact sets yet have nonreal zeros arbitrarily far to the right.
* **IV** · In the stated density class, Fourier values and derivatives determine the density precisely when $a+\pi r/\alpha\ge\pi/4$. Below the threshold the same data allow different zero sets.
* **V** · The index connects withdrawals, counterexamples and open implications to the relevant routes.

---

## Scripts

These tables describe earlier computations. Parts II and IV of edition 3.5 explain which inferences survive. A historical filename containing the word “certificate” indicates the intended check.

### Core (`scripts/`)

| Script | Purpose |
|---|---|
| `certifier_production.py` | Production certifier: lambda 200-10000 |
| `certifier_extended.py` | Extended certifier: lambda 10000-640000 |
| `certifier_gap_closure.py` | Gap-closure certifier: lambda 700K-1.3M |
| `certifier_simplicity.py` | OP2 simplicity certification (interval arithmetic) |
| `euler_maclaurin_certifier.py` | Euler-Maclaurin IA certification (60-digit, 48-pt GL) |
| `certifier_lipschitz_analysis.py` | Gap-continuity / Lipschitz analysis |
| `resolvent_analysis.py` | Dense-grid resolvent energy analysis |
| `resolvent_R0K_test.py` | Neumann series convergence test |
| `partA_bounded_diff.py` | Mode decomposition of E_sin - E_cos |
| `partA_proof_sketch.py` | Overlap convergence analysis |
| `step4_gap_growth.py` | Block-bound gap prediction |
| `shift_parity_cert_v2.py` | Interval certification of Shift Parity |
| `shift_parity_cert_v3_targeted.py` | Targeted shift parity certification |
| `hellmann_feynman_gap.py` | Hellmann-Feynman derivative analysis |
| `endpoint_degeneracy.py` | Endpoint degeneracy analysis |
| `subleading_gap.py` | Subleading spectral gap analysis |
| `verify_H1_schranke.py` | H1 bound verification |
| `verify_lambda_star.py` | Exhaustive check of the lambda* threshold logic |
| `weighted_compactness_test.py` | Weighted compactness test |
| `weighted_compactness_server.py` | Server version of compactness test |

### Results (`results/`)

| File | Content |
|---|---|
| `results/certificates/certificates.json` | 23 rigorous certificates (lambda 100-9201) |
| `results/certificates/certificates_extended.json` | 29 certificates (lambda 10000-320000) |
| `results/certificates/certificates_gap_closure.json` | 3 gap-closure certificates (700K, 1.05M, 1.3M) |
| `results/certificates/euler_maclaurin_results.json` | Euler-Maclaurin interval-arithmetic certification |
| `results/certificates/largeN_results.json` | Large-N certificate output |
| `results/certificates/rigorous_results.json` | Earlier rigorous certificate bundle |
| `results/certificates/rigorous_v3_lam100.json` | v3 lambda=100 certificate |
| `results/certificates/rigorous_v3_results.json` | v3 rigorous certificate summary |
| `results/certificates/rigorous_v4_lam100.json` | v4 lambda=100 certificate |
| `results/certificates/rigorous_v4_lam200.json` | v4 lambda=200 certificate |
| `results/certificates/simplicity_certificates.json` | OP2 simplicity certificates |
| `results/gap_analysis/gap_monotone_results.json` | Gap monotonicity analysis |
| `results/gap_analysis/gap_monotone_v2_results.json` | v2 gap monotonicity analysis |
| `results/gap_analysis/hellmann_feynman_results.json` | Hellmann-Feynman derivative analysis |
| `results/gap_analysis/lipschitz_analysis.json` | Gap-continuity Lipschitz analysis |
| `results/gap_analysis/resolvent_analysis.json` | Dense-grid resolvent energy analysis |

Historical exploration code in `scripts/_exploration/` and raw runtime logs in
`results/**/*.log` stay local-only on purpose; the tracked files are the
curated scripts and reproducible outputs needed for the public package.

### Gemini Verification (`scripts/gemini_verification/`)

Independent full-Galerkin checks at `lambda=100` and `lambda=200` are archived
with scripts, CSV outputs, and recovered server logs. The production run uses
`N=200`, `P_max=10000`, and confirms `1229/1229` tested primes deepen the gap
for both lambda values.

---

## Server Computation

Certificates were computed on a dedicated cloud instance (2 vCPU, 8 GB RAM).
The certifier uses interval arithmetic (mpmath.iv, 50-digit precision) for the
even block and float64 with Cauchy tail bounds for the odd block.

---

## Sibling Research & Tools Ecosystem

This research repository is part of the broader **`research-line`** open-science initiative and interoperates with the **`open-bricks`** ecosystem:

| Repository | Scope / Focus | Primary Topics |
|---|---|---|
| **[`research-line/rh-even-dominance`](https://github.com/research-line/rh-even-dominance)** | Spectral Cartography & RH Atlas | Connes Spectral Program, Weil Quadratic Form, Interval Arithmetic |
| **[`research-line/fst-nash`](https://github.com/research-line/fst-nash)** | Functional Stability & Game Theory | Non-Cooperative Games, Equilibrium Stability, Continuous Dynamics |
| **[`research-line/functional-stability-theory`](https://github.com/research-line/functional-stability-theory)** | Mathematical Stability Foundations | Functional Analysis, Axiomatic Systems, Asymptotic Stability |
| **[`research-line/prompt-archaeology-casestudy2`](https://github.com/research-line/prompt-archaeology-casestudy2)** | Empirical LLM Evolution & Provenance | Prompt Lineage, Artifact Fingerprints, Archaeological Reconstruction |
| **[`research-line/economic-sanctions-coercive-diplomacy`](https://github.com/research-line/economic-sanctions-coercive-diplomacy)** | Quantitative Geopolitical Economics | Sanction Impact Modeling, Bilateral Trade Flows, Econometric Bounds |
| **[`research-line/crm-cosmology`](https://github.com/research-line/crm-cosmology)** | Relativistic Field & Cosmological Models | Field Evolution, Geodesic Integrators, High-Precision Simulations |
| **[`research-line/ai-elite-swr`](https://github.com/research-line/ai-elite-swr)** | Open Science Scientific Workflows | Scientific Workflow Automation, Evidence Tracing, Protocol Verification |
| **[`open201miles/open-compute-mcp`](https://github.com/open201miles/open-compute-mcp)** | High-Performance Math/Compute Engine | Numerical Algorithms, Matrix Decomposition, Scientific Computing |
| **[`open201miles/codecommander-mcp`](https://github.com/open201miles/codecommander-mcp)** | Code Analysis & Structural Refactoring | Static Analysis, Dependency Graphs, Code Quality Assurance |
| **[`open201miles/filecommander-mcp`](https://github.com/open201miles/filecommander-mcp)** | Local-First File & Content Engine | Resilient File Operations, Safe Deletions, Content Hashing |
| **[`doc-bricks/CleanMarkdown`](https://github.com/doc-bricks/CleanMarkdown)** | Markdown Linting & Normalization | Heading Structure, Table Formatting, Document Hygiene |
| **[`doc-bricks/DokuZen`](https://github.com/doc-bricks/DokuZen)** | Multilingual Documentation Engine | Dual-Language Alignment, Technical Documentation, Markdown Synthesis |
| **[`open-bricks`](https://github.com/open-bricks)** | Umbrella Open-Source Ecosystem | Modular Infrastructure, Standards, Open-Science Governance |

---

## Version History

- **Atlas 3.5** (2026-12-15) · Five parts in two languages, literature index and comparison of Lean developments. The entries below describe earlier editions.
- **3.1.2** (2026-08-23): Discoverability & visual architecture release: Interactive Mermaid architectural cartography (`flowchart TD`) and end-to-end verification lifecycle (`sequenceDiagram`), full bilingual documentation (`README_de.md`), structured navigation, sibling research ecosystem matrix, and expanded metadata contract test suite (14/14 tests passed).
- **3.1.1** (2026-08-21): Repository hygiene and CI matrix hardening: GitHub Actions automated CI matrix workflow (`.github/workflows/tests.yml`), PEP 621 metadata standard (`pyproject.toml`), bilingual security policy (`SECURITY.md`), automated test suite (`tests/test_metadata.py`), and metadata contract parity.
- **3.1** (2026-05-31): Repo sync of the Atlas pentalogy; companion Even-Dominance paper updated to v1.9 (`10.5281/zenodo.20479145`); Part I rebuilt for the five-part framing; combined EN PDF regenerated (103 pages); internal strategy/QA files kept private via `.gitignore`.
- **3.0** (2026-05-26): Restructured the three-part Trilogy ("From Landscape to Proof") into the five-part Atlas ("From Landscape to Atlas"): Part III split into Spectral Routes (III), Cross-Route Synthesis (IV), and Conclusio (V); structural reorganization only, conditional-reduction status unchanged.
- **2.5** (2026-05-24): Public repo synced to the Part-III excluded-paths catalog extension; Part III EN/DE and combined PDFs rebuilt; local agent-control files kept private via `.gitignore`.
- **2.4** (2026-05-23): Parallel programme added to Part III; companion Even-Dominance DOI updated to `10.5281/zenodo.20291994`.
- **2.3** (2026-05-15): Conditioning clarified from unconditional closure to conditional reduction; public paper package synced to the variational-gap revision.
- **2.1** (2026-04-30): Robust Direct Frontier-Dominance route, Gemini N=200 server-script archival, repo hygiene audit.
- **1.4** (2026-03-27): Reviewer-driven clarifications (Prop A6 interpolation, M1'' explicit threshold, Lemma B Step 3/4 separation, Lemma L3 superseded, Galerkin safety margins, Connes2026 reference key).
- **1.3** (2026-03-17): Bibliographic corrections (Connes title, Deninger journal, Keiper type).
- **1.2** (2026-03-16): IA certifications (Euler-Maclaurin, OP2 simplicity, Lipschitz), explicit PNT bounds, new scripts.
- **1.1** (2026-03-15): Lemma B/C analytical bounds, status upgrade to "proved".
- **1.0** (2026-03-15): Initial release (A6 closed, 33 certificates).

---

## Author

Lukas Geiger, Bernau, Germany
ORCID: [0009-0005-7296-1534](https://orcid.org/0009-0005-7296-1534)

---

## Haftung / Liability

Dieses Projekt ist eine **unentgeltliche Open-Source-Schenkung** im Sinne der §§ 516 ff. BGB. Die Haftung des Urhebers ist gemäß **§ 521 BGB** auf **Vorsatz und grobe Fahrlässigkeit** beschränkt. Ergänzend gelten die Haftungsausschlüsse aus GPL-3.0 / MIT / Apache-2.0 §§ 15–16 (je nach gewählter Lizenz).

Nutzung auf eigenes Risiko. Keine Wartungszusage, keine Verfügbarkeitsgarantie, keine Gewähr für Fehlerfreiheit oder Eignung für einen bestimmten Zweck.

This project is an unpaid open-source donation. Liability is limited to intent and gross negligence (§ 521 German Civil Code). Use at your own risk. No warranty, no maintenance guarantee, no fitness-for-purpose assumed.
