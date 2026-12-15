# Alpöge, Anonymous, Claude · ExtendedRiemannHypothesisProvedB

RH IV · 15.12.2026 · [Prüfbericht, Ziel und Downloads / checks, target and downloads](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/index.html#ExtendedRiemannHypothesisProvedB)

## Deutsch

Diese Auswertung beantwortet die Frage, welche Deklarationen vom Beweisterm aus über Typen und Werte erreichbar sind. Wer nur das Aufgabenarchiv durchsucht, findet einen Platzhalter. Im Lösungsexport ist die Wurzel `w493061.w765667` ein Satz mit demselben Aussagetyp und dem Wert `w920300.w591126.w012975`. Unter den 149 874 erreichten Deklarationen befinden sich genau drei Axiome. Ein Pfad belegt einen syntaktischen Verweis. Er sagt nichts darüber, ob ein anderer Beweis ohne die betreffende Zutat auskäme. Die mathematische Lesart der beiden Eingänge erklärt Teil IV. Maßgeblich für die Gültigkeitsprüfung sind die oben verlinkten Kernel- und Vergleichsberichte.

* `Pfade.tsv` führt vom Endsatz zu 28 ausgewählten Stellen, einschließlich des Ausgangssatzes. `Kanten.tsv` zeigt die dabei benutzten Kanten, `Modulbelege.tsv` die Zeilen- und Modulprüfsummen.
* `Fakten.json` zählt erreichbare Deklarationen und verschiedene gerichtete Verweise. Ein gemeinsames Ziel von Typ und Wert zählt pro Quelle einmal. Die Prüfsummen der beiden Exporte beziehen sich auf die entkomprimierten Daten.
* `Archiv.json` bezieht sich auf das zwölfte komprimierte Quellarchiv. Die 6 525 dort erfassten lokalen Module umfassen auch Dateien außerhalb der gemeinsamen Importhülle der Lösungen. Von der ERH-Lösung aus sind 3 707 lokale Module erreichbar. Die Zeilenzählung umfasst die jeweiligen Quelldateien vollständig.

## English

The computation follows references through declaration types and bodies. The problem archive contains a placeholder. In the solution export the root theorem `w493061.w765667` has the same statement type and the body `w920300.w591126.w012975`. Exactly three axioms occur among the 149,874 reachable declarations. A path records a syntactic dependency. It leaves open whether another proof could dispense with that ingredient. Part IV interprets the two inputs. The kernel and comparison reports linked above address validity.

* `Pfade.tsv` connects the theorem to 28 selected landmarks including the root. `Kanten.tsv` lists the edges on those paths and `Modulbelege.tsv` records line and module digests.
* `Fakten.json` counts reachable declarations and distinct directed references. A target in both type and body counts once per source. Both export digests refer to decompressed bytes.
* `Archiv.json` concerns the twelfth compressed source archive. Its 6,525 local modules also include files outside the joint import closure of the solutions. The ERH solution alone reaches 3,707 local modules. Line counts include every line in each such file.

## Eingaben und Nachrechnung / Inputs and reproduction

Python 3.11+ · zstd · Leeres Arbeitsverzeichnis mit den drei Skripten und vier unveränderten Downloads / Start in an empty directory with the three scripts and four unmodified downloads. Several GB of free RAM are advisable.

* [ExtendedRiemannHypothesisProvedB.challenge.ndjson.zst](https://math.mit.edu/~drew/alpoge-anon-claude/exports/project-zeros/ExtendedRiemannHypothesisProvedB.challenge.ndjson.zst)
* [ExtendedRiemannHypothesisProvedB.solution.ndjson.zst](https://math.mit.edu/~drew/alpoge-anon-claude/exports/project-zeros/ExtendedRiemannHypothesisProvedB.solution.ndjson.zst)
* [Arithmetic_part12of14.tar.gz](https://math.mit.edu/~drew/alpoge-anon-claude/source/Arithmetic_part12of14.tar.gz)
* [statements_only.tar.gz](https://alpo.ge/statements_only.tar.gz)

```sh
python3 -c "import tarfile,hashlib,pathlib; b=pathlib.Path('statements_only.tar.gz').read_bytes(); assert hashlib.sha256(b).hexdigest()=='8320c39d8c43ba74d4ba5d3b2e3bb87a6340764d1c2e5d923d3f99f848636796'; f=tarfile.open('statements_only.tar.gz'); open('ExtendedRiemannHypothesis.lean','xb').write(f.extractfile('statements_only/ExtendedRiemannHypothesis.lean').read())"
python3 Verweise.py ExtendedRiemannHypothesisProvedB.challenge.ndjson.zst Spur challenge
python3 Verweise.py ExtendedRiemannHypothesisProvedB.solution.ndjson.zst Spur solution
python3 Pfade.py Spur
python3 Archivtest.py Arithmetic_part12of14.tar.gz ExtendedRiemannHypothesis.lean
```

Die fünf Ergebnisdateien können byteweise mit dieser Ausgabe verglichen werden. / The five output files can be compared byte for byte with this edition.
