# Sparse sampling of Laplace transforms and the zeros of zeta functions

Lukas Geiger · 15 December 2026 · supplement to preprint 0.1 · CC BY 4.0  
https://orcid.org/0009-0005-7296-1534

## Run the checks

Unpack the complete archive. Run the following in the Calculations directory with a Python 3 interpreter (tested with Python 3.12). Keep assertions enabled.

- `python Replay.py check` verifies the byte counts and SHA-256 digests.
- `python Replay.py basic` verifies the manifest, then reruns the two exact integer computations with the standard library.
- `python Replay.py trace` requires python-flint 0.9.0. It recomputes Figure 1 and compares every printed row. The same rounded output can depend on the FLINT build. Consult the unrounded interval tests in SparseTraceChecks.py when porting to a new platform.
- `python Replay.py lean` needs the executables lean and leanchecker from Lean 4.36.0 on PATH. It compiles into a fresh temporary directory, compares the axiom lists and runs the checker. The recorded version line includes the build platform.
- `python Replay.py all` runs all three computations and Lean checks. No program fetches prime or zero tables. The low zeros are computed with FLINT.

The archive is distributed with unmodified UTF-8 files and LF line endings. Preserve those bytes when checking the hashes.

## What is checked

- SparseTraceChecks.py uses a wider strip for a visible example. The grid factor is 1/4. The rows contain the index, logarithmic scale, prime-only sum, sum with higher powers, contribution of the first conjugate pair and independent evaluation from nine pairs and four trivial zeros. All decimal table entries are rounded. The program checks strict inequalities using balls at 280 bits. The analytic tail estimates are proved separately in the paper. These 49 evaluations make no inference at unbounded height.
- ArithmeticChecks.py compares direct convolution with the formula on prime powers for 1 through 200000. It checks the Euler factors at rational arguments. It counts ordered-pair orbits fixed by interchange and compares their number with the average number of fixed points of the square of a permutation.
- LocalSeries.py checks the formal two-variable factorization up to total degree 40 for J from 2 through 12, and the ordering and cutoff for the additional real poles for 360 reduced fractions per J. Rational parameters range over the interval (0,1] with denominator at most 34.
- SparseSteps.lean verifies the exclusion of small denominators, the spacing and count of collisions with a given ratio and the final finite descent argument with its step hypothesis explicit. It uses only Std. The analytic hypotheses and number theoretic estimates are supplied by the manuscript. This file does not prove a zeta hypothesis.

## Deutsch

Die Befehle oben sind im entpackten Ordner Calculations auszuführen. `check` prüft die Dateien, `basic` die exakten Rechnungen, `trace` die Primzahl- und Nullstellensummen, `lean` die diskreten Beweisschritte. `all` führt alles zusammen aus. Für die eingeschlossenen Intervalle wird python-flint 0.9.0 benötigt. Für die formale Teilprüfung wird Lean 4.36.0 mit leanchecker benötigt. Das Manuskript begründet die analytischen Abschätzungen und die Annahmen des endlichen Abstiegs. Eine vollständige Formalisierung ist damit nicht verbunden.

AI systems assisted with proofs, source checking, software, analysis, writing and translation. Independent scholarly review is pending.  
https://creativecommons.org/licenses/by/4.0/
