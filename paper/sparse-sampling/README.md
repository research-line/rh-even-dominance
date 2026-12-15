# Sparse sampling of Laplace transforms and the zeros of zeta functions

Lukas Geiger · [Preprint 0.1, 15 December 2026](https://doi.org/10.5281/zenodo.25239350) · CC BY 4.0

[English paper](SparseSampling_en.pdf) · [Deutsche Fassung](SparseSampling_ger.pdf) · [Supplement](SparseSampling_checks.zip) · [SHA-256](SHA256.tsv)

## The question

How far apart can the samples be if we want to detect a pole of a Laplace transform? In a class with a uniform half-plane growth bound, the critical grid is proportional to `m/log m`. At equality even the next logarithm matters. Section 2 gives the sharp threshold, a function whose samples hide a pole, and a counterexample for bounds that hold on individual vertical lines.

## Results and dependencies

- **Sections 3–6.** A one-sided test using running averages of smoothed prime sums recovers the rightmost extent of the nontrivial zeros of a fixed Dedekind zeta function. The critical-line multiplicity formula assumes the corresponding Riemann hypothesis.
- **Sections 7–9.** Weights on integers with large prime exponents give a different test. A descent handles possible cancellation between factors. The paper specifies which real poles must first be subtracted.
- **Sections 10–13.** The Dirichlet series of the radical has a natural boundary at real part one. With square-root weights, real poles accumulate at one half. Excluding nearby nonreal poles from the right is equivalent to RH.
- **Section 14.** The statement for individual vertical lines uses the simple-zero estimate of Alpöge and Furman. A separate implication uses the zero-free half-plane in OpenAI 003. The rectangle count in Theorem F has a proof using earlier results.
- **Section 15.** Two computations agree at 49 scales within the reported finite bounds. Lean verifies discrete parts of three arguments.

Proving the arithmetic lower bound or the local exclusion of nonreal poles independently remains open in this work. The [RH atlas 3.5](../v3.5/) treats external proof developments separately.

## Reproduction

The two TeX files are self-contained apart from standard LaTeX packages. With pdfLaTeX and the English and German language modules installed, run each command three times in a clean copy of this directory. Build in a separate directory to preserve the published PDFs and their byte checksums.

```text
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode SparseSampling_en.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode SparseSampling_ger.tex
```

The [calculation guide](Calculations/README.md) lists the optional FLINT and Lean dependencies. The following command checks the ten inner checksums with Python alone.

```text
python Calculations/Replay.py check
```

The outer manifest lists sixteen files. The archive has the same eleven files as the expanded calculation directory, including its own manifest. The articles record the role of AI systems and the status of scholarly review.

## Dünne Abtastung von Laplace-Transformationen und Nullstellen von Zetafunktionen

Die Arbeit enthält einen scharfen Abtastsatz, Kriterien anhand arithmetischer Mittel und Sätze über die Fortsetzbarkeit von Dirichletreihen. Beim Quadratwurzelgewicht sind reelle Pole nahe 1/2 unvermeidlich. Die Frage betrifft zusätzliche nichtreelle Pole. Ein eigener unabhängiger Beweis der Riemannschen Vermutung steht aus.

[TeX auf Deutsch](SparseSampling_ger.tex) · [Englische Quelle](SparseSampling_en.tex) · [Rechenanleitung](Calculations/README.md) · [Versionsreihe](https://doi.org/10.5281/zenodo.25239349)
