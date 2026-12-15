# The Riemann Hypothesis · Atlas 3.5

15 December 2026 · [Zenodo · series](https://doi.org/10.5281/zenodo.19035640) · [Literatur / Literature](Literatur/Recherche.html) · [SHA-256](SHA256.tsv)

| Teil / Part | Deutsch | English |
|:---:|:---|:---|
| I | [Grundlagen und Li-Koeffizienten](RH_I_Foundations_DE.pdf) | [Foundations and Li coefficients](RH_I_Foundations.pdf) |
| II | [Gerade Dominanz](RH_II_Even_Dominance_DE.pdf) | [Even dominance](RH_II_Even_Dominance.pdf) |
| III | [Spektrale Wege und Sackgassen](RH_III_SpectralPaths_DE.pdf) | [Spectral routes and dead ends](RH_III_SpectralPaths.pdf) |
| IV | [Vergleich der Beweiswege](RH_IV_CrossRoute_DE.pdf) | [Comparing routes](RH_IV_CrossRoute.pdf) |
| V | [Ergebnisse und Routenregister](RH_V_Conclusio_DE.pdf) | [Results and route index](RH_V_Conclusio.pdf) |

## Deutsch

Teil V gibt den Überblick. Teil IV unterscheidet drei öffentlich geprüfte formale Entwicklungen. Er zeigt, welche Aussagen in den Projekten tatsächlich aufgerufen werden. Der Atlas liefert außerdem eigene Äquivalenzen, Abschätzungen und Gegenbeispiele. Ein eigener unabhängiger RH-Beweis bleibt offen.

Das [Quellenregister](Literatur/Recherche.html) funktioniert nach dem Herunterladen lokal im Browser. Den Ordner samt Unterordnern entpacken und die HTML-Datei öffnen. Die Verweise auf die fünf Teile setzen die gezeigte Ordnerstruktur voraus. Für die Textsuche ohne JavaScript stehen [Einzeleinordnungen](Literatur/Einzelpruefungen.tsv), [gesamte Auswahl](Literatur/Titel.tsv) und [Verfahren](Literatur/Methode.md) bereit. Der erste Nachweis auf einer Plattform ist bei Repositorien oft älter als das heute lesbare Argument.

* [Alpöge, Anonymous, Claude](Lean/Alpoege/README.md) dokumentiert den Pfad im veröffentlichten Beweis für Zahlkörper. Die Auswertung des Deklarationsgraphen ergänzt die externen Prüfberichte.
* [Vergleich der Zielaussagen](Lean/Comparison/README.md) enthält zwei Übertragungen unter Verwendung der Entwicklung 384. Die Dateien dokumentieren auch, welche fremden Quellen zum Nachbau benötigt werden.
* [Kugel und Rückkehrabbildung](Lean/Echo/README.md) grenzt die endlichen Rechnungen und den Abstieg vom noch fehlenden Identifikationsschritt ab.
* [Rechenprüfungen](Checks) enthält je ein Python-Skript und seine Ausgabe. Für die Intervallrechnungen wurde python-flint 0.9.0 verwendet. Die ganzzahlige Bernstein-Prüfung und die Rechnung zur Kreisidentität kommen mit der Standardbibliothek aus.

## English

Part V gives an overview. Part IV distinguishes three publicly checked formal developments and traces which statements their proofs use. The atlas also supplies equivalences, estimates and counterexamples. An independent proof of RH along the author's routes remains open.

Download and unpack the folder, keeping the subdirectories intact. Open the [index](Literatur/Recherche.html) in a browser to search offline and follow local links to the five parts. The [individual notes](Literatur/Einzelpruefungen.tsv), [full selection](Literatur/Titel.tsv) and [method](Literatur/Methode.md) can be read without JavaScript. For repositories, the first date on the platform often predates the argument now on display.

* [Alpöge, Anonymous, Claude](Lean/Alpoege/README.md) traces the number-field argument in the released proof. The declaration graph analysis supplements external verification reports.
* [Comparing targets](Lean/Comparison/README.md) contains two transfers using development 384 and documents the sources required for rebuilding.
* [Sphere and return map](Lean/Echo/README.md) distinguishes enumeration and descent from the missing identification step.
* [Checks](Checks) pairs each Python script with its output. The interval computations used python-flint 0.9.0. The integer Bernstein certificate and the circle identity check use only the standard library.

## Nachbau / Reproduction

Python 3.10+ · pdfLaTeX · BibTeX where a bibliography is used. Work in a copy. For example, from this directory run

```sh
python -B Checks/ShiftBernstein.py
python -B Checks/circle.py
python -B Checks/ArbLi.py
pdflatex -no-shell-escape -halt-on-error RH_IV_CrossRoute.tex
bibtex RH_IV_CrossRoute
pdflatex -no-shell-escape -halt-on-error RH_IV_CrossRoute.tex
pdflatex -no-shell-escape -halt-on-error RH_IV_CrossRoute.tex
```

[Quellen- und Lizenzhinweise / Source and licence notices](Lean/Comparison/NOTICE.md) · [MIT checks I](https://math.mit.edu/~drew/grh/) · [MIT checks II](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/index.html) · [MIT checks 384](https://math.mit.edu/~drew/erh/)
