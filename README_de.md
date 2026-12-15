# Vom Landscape zum Atlas: Multi-Routen-Kartographie einer fortlaufenden Expedition zur Riemannschen Vermutung

[![Tests & Quality Gate](https://github.com/research-line/rh-even-dominance/actions/workflows/tests.yml/badge.svg)](https://github.com/research-line/rh-even-dominance/actions/workflows/tests.yml)
[![Version](https://img.shields.io/badge/Version-3.1.2-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Plattform](https://img.shields.io/badge/Plattform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg)](pyproject.toml)
[![Offline](https://img.shields.io/badge/Atlas-Offline-44546a.svg)](SECURITY.md)
[![Sicherheitsrichtlinie](https://img.shields.io/badge/Sicherheit-Local--First%20%7C%20Non--Elevation-blue.svg)](SECURITY.md)
[![Atlas 3.5](https://img.shields.io/badge/Atlas-3.5-116655.svg)](paper/v3.5/)
[![Konzept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19035640.svg)](https://doi.org/10.5281/zenodo.19035640)
[![Aktueller Record DOI](https://img.shields.io/badge/Zenodo%20Record-10.5281%2Fzenodo.25223490-blue.svg)](https://doi.org/10.5281/zenodo.25223490)
[![Lizenz: CC BY 4.0](https://img.shields.io/badge/Lizenz-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Ökosystem](https://img.shields.io/badge/%C3%96kosystem-research--line-purple.svg)](https://github.com/research-line)
[![Dachorganisation](https://img.shields.io/badge/Dachorganisation-open--bricks-blueviolet.svg)](https://github.com/open-bricks)
[![LLM Kontext](https://img.shields.io/badge/LLM%20Kontext-llms.txt-orange.svg)](llms.txt)

Sprache / Language: **[English](README.md)** | **Deutsch**

---

**Forschungsstatus:** Die [Ausgabe 3.5](paper/v3.5/) vom 15. Dezember 2026 vergleicht drei öffentliche Lean-Entwicklungen zur Riemannschen Vermutung. Teil IV legt für jede offen, welche Annahme der jeweilige Schluss verwendet. Unser eigener unabhängiger Beweis bleibt offen.

[Alle zehn PDFs bei Zenodo](https://doi.org/10.5281/zenodo.25223490) · [Quelltexte und Belege](paper/v3.5/) · [Literaturregister](paper/v3.5/Literatur/) · [Prüfsummen](paper/v3.5/SHA256.tsv)

**Ergänzende Arbeit.** [Dünne Abtastung von Laplace-Transformationen und Nullstellen von Zetafunktionen](paper/sparse-sampling/) beweist eine scharfe Abtastschranke und gibt ein lokales RH-Kriterium über nichtreelle Pole der mit der Quadratwurzel des Radikals gewichteten Reihe. [Zenodo 0.1](https://doi.org/10.5281/zenodo.25239350) · [Rechenanleitung](paper/sparse-sampling/Calculations/README.md).

Für den Einstieg empfehlen wir Teil V. Wer einen einzelnen Beweisweg nachprüfen möchte, findet in Teil IV die mathematischen Übergänge und im Literaturregister die Fundstellen. Die Versionsnummer 3.1.2 gehört zur Software.

---

## Schnelle Navigation

- [1. Übersicht & Forschungsstatus](#vom-landscape-zum-atlas-multi-routen-kartographie-einer-fortlaufenden-expedition-zur-riemannschen-vermutung)
- [2. Atlas-Architektur & Multi-Routen-Spektralkartographie](#atlas-architektur--multi-routen-spektralkartographie)
- [3. Eine Aussage prüfen](#eine-aussage-prüfen)
- [4. Entdeckung & Statusgrenzen](#entdeckung--statusgrenzen)
- [5. Zitierung & Maschinenlesbarer Kontext](#zitierung--maschinenlesbarer-kontext)
- [6. Aktueller Status](#aktueller-status)
- [7. Paper-Serie (5 Teile, EN + DE)](#paper-serie-5-teile-en--de)
- [8. Beweisarchitektur](#beweisarchitektur)
- [9. Kernresultate & Analytische Meilensteine](#kernresultate)
- [10. Öffentliche Skripte & Kuratierte Ergebnisse](#skripte)
- [11. Server-Berechnung & Hardware-Parameter](#server-berechnung)
- [12. Geschwister-Forschungs- & Werkzeug-Ökosystem](#geschwister-forschungs---werkzeug-ökosystem)
- [13. Versionsgeschichte](#versionsgeschichte)
- [14. Autor & Haftungsausschluss](#autor)

---

## Atlas-Architektur & Multi-Routen-Spektralkartographie

Die Teile I bis III prüfen einzelne Argumente. Teil IV verbindet sie mit den publizierten Beweisen. Teil V zeigt, wo man im Atlas weiterliest.

```mermaid
flowchart TD
    A["I · Li-Koeffizienten"]
    B["II · Gerade Dominanz"]
    C["III · Primzahl-Kosinussummen"]
    X["Externe Lean-Entwicklungen"]
    D["IV · Welche Schlüsse tragen?"]
    E["V · Routenregister"]
    L["Literatur und Rücknahmen"]
    A --> D
    B --> D
    C --> D
    X --> D
    D --> E
    L --> E
```

[Even Dominance of the Weil Quadratic Form as an Open Route toward the Riemann Hypothesis](https://doi.org/10.5281/zenodo.24449282) · [Deutsch](paper/even-dominance-2.3/RH_Even_Dominance_Proof_ger.pdf) · [Englisch](paper/even-dominance-2.3/RH_Even_Dominance_Proof_en.pdf) · [Quelltexte](paper/even-dominance-2.3/)

Die Begleitarbeit 2.3 beschreibt einen offenen Ansatz aus Teil II mit Stand vom 22. November 2026. Aktuelle Korrekturen zur Frage der Verschiebungsmatrizen stehen in der [Neufassung von Teil II](paper/v3.5/RH_II_Even_Dominance_DE.pdf).

## Eine Aussage prüfen

So lässt sich eine Behauptung vom Register bis zum einzelnen Rechenschritt verfolgen. Die Prüfsumme identifiziert die Datei. Die mathematische Prüfung betrifft den im Text angegebenen Schluss.

```mermaid
sequenceDiagram
    participant R as Leser
    participant I as Register
    participant T as Teil IV
    participant L as Belege
    R->>I: Route und Fassung suchen
    I-->>R: Quelle und Prüftiefe
    R->>T: Annahmen und Schluss vergleichen
    T-->>R: Lemma oder Gegenbeispiel
    R->>L: Datei und Abhängigkeiten prüfen
    L-->>R: Protokoll und Grenzen
```

## Entdeckung & Statusgrenzen

Das [Quellenregister](paper/v3.5/Literatur/Recherche.html) lässt sich lokal durchsuchen. Dazu die ganze Ausgabe herunterladen, entpacken und die HTML-Datei im Browser öffnen. GitHub zeigt die Datei als Quelltext. Für eine direkte Suche auf GitHub eignen sich die [Einzeleinordnungen](paper/v3.5/Literatur/Einzelpruefungen.tsv).

Die Suche umfasst 13 854 Datensätze zu RH und 1 434 Einordnungen, mit Schwerpunkt auf 2024 und 2025. Ein Vermerk zur Rücknahme gibt den Grund der Quelle wieder. Eine Titelprüfung lässt die Gültigkeit des Beweises offen.

## Zitierung & Maschinenlesbarer Kontext

- Landscape/Atlas Konzept-DOI: [10.5281/zenodo.19035640](https://doi.org/10.5281/zenodo.19035640)
- Letzter verifizierter Landscape/Atlas-Record: [10.5281/zenodo.25223490](https://doi.org/10.5281/zenodo.25223490) (v3.5)
- Even-Dominance Begleitpaper Konzept-DOI: [10.5281/zenodo.19764771](https://doi.org/10.5281/zenodo.19764771)
- Letzter verifizierter Even-Dominance-Record: [10.5281/zenodo.24449282](https://doi.org/10.5281/zenodo.24449282) (v2.3)
- Zitationsmetadaten: [`CITATION.cff`](CITATION.cff)
- LLM/Crawler-Kontext: [`llms.txt`](llms.txt)

Die Einreichung bei Communications in Mathematics (cm:17829) vom 27. März 2026 gehört zur damaligen Fassung.

## Aktueller Status

Für jede der folgenden Entwicklungen gibt es einen eigenen Prüfbericht. Gemeinsame analytische Ideen und gemeinsame Abhängigkeiten werden in Teil IV getrennt ausgewiesen. Die drei Berichte allein belegen keine drei unabhängigen Beweisideen.

1. [Alpöge I](https://math.mit.edu/~drew/grh/)
2. [Alpöge, Anonymous & Claude](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/index.html)
3. [OpenAI 384](https://math.mit.edu/~drew/erh/)

Die [Quellenanalyse](paper/v3.5/Lean/Alpoege/) untersucht die zweite Entwicklung anhand des freigegebenen Exports. Die [beiden eigenen Übertragungen](paper/v3.5/Lean/Comparison/) verwenden die dritte.

## Paper-Serie (5 Teile, EN + DE)

| Teil | Englisch | Deutsch |
|---|---|---|
| I | [PDF · 19](paper/v3.5/RH_I_Foundations.pdf) · [TeX](paper/v3.5/RH_I_Foundations.tex) | [PDF · 21](paper/v3.5/RH_I_Foundations_DE.pdf) · [TeX](paper/v3.5/RH_I_Foundations_DE.tex) |
| II | [PDF · 16](paper/v3.5/RH_II_Even_Dominance.pdf) · [TeX](paper/v3.5/RH_II_Even_Dominance.tex) | [PDF · 18](paper/v3.5/RH_II_Even_Dominance_DE.pdf) · [TeX](paper/v3.5/RH_II_Even_Dominance_DE.tex) |
| III | [PDF · 29](paper/v3.5/RH_III_SpectralPaths.pdf) · [TeX](paper/v3.5/RH_III_SpectralPaths.tex) | [PDF · 32](paper/v3.5/RH_III_SpectralPaths_DE.pdf) · [TeX](paper/v3.5/RH_III_SpectralPaths_DE.tex) |
| IV | [PDF · 36](paper/v3.5/RH_IV_CrossRoute.pdf) · [TeX](paper/v3.5/RH_IV_CrossRoute.tex) | [PDF · 39](paper/v3.5/RH_IV_CrossRoute_DE.pdf) · [TeX](paper/v3.5/RH_IV_CrossRoute_DE.tex) |
| V | [PDF · 14](paper/v3.5/RH_V_Conclusio.pdf) · [TeX](paper/v3.5/RH_V_Conclusio.tex) | [PDF · 15](paper/v3.5/RH_V_Conclusio_DE.pdf) · [TeX](paper/v3.5/RH_V_Conclusio_DE.tex) |

Die Zahlen geben die Seitenzahl an. Die älteren Dateien direkt unter `paper/` bleiben als historische Fassungen erhalten.

### Begleit-Preprints & Lean-4-Verifikationspakete Dezember 2026 (Alpöges 41 Statements)

| Paket | Konzept-DOI | Aktueller Record | Umfang |
|---|---|---|---|
| **[`alpoge-41-lean-forensics/`](alpoge-41-lean-forensics/)** | [10.5281/zenodo.24977938](https://doi.org/10.5281/zenodo.24977938) | [10.5281/zenodo.24977939](https://doi.org/10.5281/zenodo.24977939) (v0.1, EN 19 S. / DE 19 S.) | Kaltes Lean-`v4.36.0`-Kernel-Audit (`41/41 rc=0`), 4-Säulen-DAG, `12+j`-Ackermann-Leiter, Mumford–Deligne-Knotenkürzung, Gewicht-0-Horizont |
| **[`alpoge-41-automorphic-bsd-kam-corollaries/`](alpoge-41-automorphic-bsd-kam-corollaries/)** | [10.5281/zenodo.24978035](https://doi.org/10.5281/zenodo.24978035) | [10.5281/zenodo.24978036](https://doi.org/10.5281/zenodo.24978036) (v0.1, EN 24 S. / DE 19 S.) | Fünf strikt konditionale Korollare (gerade ikosaedrische Maaß- & `GL_3`-Automorphie, sublogarithmische Selmer-Schranken & `p`-adischer Frattini-Lift, parameteruniforme kleine KAM-Nenner, `m`-Faktor-Goursat–Ribet-Bild, Büchi `r >= 3`) + 4 kalte 5-Gate-`0 sorry`-Lean-4-Zertifikate (`3.427` Zeilen) |

---

## Beweisarchitektur

Eine endliche Prüfung, eine Implikation und ein Beweis mit externem Eingang beantworten verschiedene Fragen. Teil IV arbeitet das am Beispiel des Primzahlkriteriums aus. Die Untergrenze entlang der zwölften Potenzen ist äquivalent zur entsprechenden Nullstellenaussage für den festen Zahlkörper. Der direkte Beweis dieser Untergrenze bleibt offen.

## Kernresultate

* **I** · Bei Index 156 wird der endliche Anteil des Li-Koeffizienten erstmals negativ. Der vollständige Koeffizient bleibt positiv.
* **II** · Drei Moden genügen für eine negative Richtung der angegebenen Differenz normierter Verschiebungsmatrizen. Die Abschätzung ist an beiden Rändern in der Potenz scharf.
* **III** · Die Kosinussummen nähern sich auf kompakten Mengen der Xi-Funktion. Weit rechts besitzen sie trotzdem nichtreelle Nullstellen.
* **IV** · In der dort definierten Dichteklasse gilt die Eindeutigkeit aus Fourierwerten und Ableitungen genau ab der Grenze $a+\pi r/\alpha\ge\pi/4$. Unterhalb davon lassen sich dieselben Daten mit anderen Nullstellen vereinbaren.
* **V** · Das Register verknüpft Rücknahmen, Gegenbeispiele und offene Übergänge mit den zugehörigen Routen.

---

## Skripte

Die folgenden Tabellen beschreiben ältere Rechenversuche. Ob eine Rechnung die ursprünglich vermutete Aussage trägt, lässt sich an Teil II und IV der Ausgabe 3.5 prüfen. Die Kennzeichnung als Zertifikat in einem historischen Dateinamen besagt nur, welche Prüfung das Programm anstrebt.

### Kernskripte (`scripts/`)

| Skript | Zweck |
|---|---|
| `certifier_production.py` | Produktionszertifizierer: lambda 200-10000 |
| `certifier_extended.py` | Erweiterter Zertifizierer: lambda 10000-640000 |
| `certifier_gap_closure.py` | Lückenschluss-Zertifizierer: lambda 700K-1.3M |
| `certifier_simplicity.py` | OP2 Einfachheitszertifizierung (Intervallarithmetik) |
| `euler_maclaurin_certifier.py` | Euler-Maclaurin IA-Zertifizierung (60-stellig, 48-Punkte GL) |
| `certifier_lipschitz_analysis.py` | Lückenkontinuität / Lipschitz-Analyse |
| `resolvent_analysis.py` | Dichtgitter-Resolventenenergie-Analyse |
| `resolvent_R0K_test.py` | Neumann-Reihen-Konvergenztest |
| `partA_bounded_diff.py` | Modenzerlegung von E_sin - E_cos |
| `partA_proof_sketch.py` | Überlappungskonvergenzanalyse |
| `step4_gap_growth.py` | Blockschranken-Lückenwachstumsprognose |
| `shift_parity_cert_v2.py` | Intervallzertifizierung von Shift Parity |
| `shift_parity_cert_v3_targeted.py` | Zielgerichtete Shift-Parity-Zertifizierung |
| `hellmann_feynman_gap.py` | Hellmann-Feynman Ableitungsanalyse |
| `endpoint_degeneracy.py` | Endpunktentartungsanalyse |
| `subleading_gap.py` | Subleading-Spektrallückenanalyse |
| `verify_H1_schranke.py` | H1-Schrankenverifikation |
| `verify_lambda_star.py` | Vollständige Prüfung der lambda*-Schwellenwertlogik |
| `weighted_compactness_test.py` | Gewichteter Kompaktheitstest |
| `weighted_compactness_server.py` | Serverversion des Kompaktheitstests |

### Ergebnisse (`results/`)

| Datei | Inhalt |
|---|---|
| `results/certificates/certificates.json` | 23 strenge Zertifikate (lambda 100-9201) |
| `results/certificates/certificates_extended.json` | 29 Zertifikate (lambda 10000-320000) |
| `results/certificates/certificates_gap_closure.json` | 3 Lückenschluss-Zertifikate (700K, 1.05M, 1.3M) |
| `results/certificates/euler_maclaurin_results.json` | Euler-Maclaurin Intervallarithmetik-Ergebnisse |
| `results/certificates/largeN_results.json` | Large-N Zertifikatsausgabe |
| `results/certificates/rigorous_results.json` | Früheres strenges Zertifikatsbündel |
| `results/certificates/rigorous_v3_lam100.json` | v3 lambda=100 Zertifikat |
| `results/certificates/rigorous_v3_results.json` | v3 Zusammenfassung strenger Zertifikate |
| `results/certificates/rigorous_v4_lam100.json` | v4 lambda=100 Zertifikat |
| `results/certificates/rigorous_v4_lam200.json` | v4 lambda=200 Zertifikat |
| `results/certificates/simplicity_certificates.json` | OP2 Einfachheitszertifikate |
| `results/gap_analysis/gap_monotone_results.json` | Lückenmonotonieanalyse |
| `results/gap_analysis/gap_monotone_v2_results.json` | v2 Lückenmonotonieanalyse |
| `results/gap_analysis/hellmann_feynman_results.json` | Hellmann-Feynman Ableitungsanalyse |
| `results/gap_analysis/lipschitz_analysis.json` | Lipschitz-Stetigkeitsanalyse der Lücke |
| `results/gap_analysis/resolvent_analysis.json` | Dichtgitter-Resolventenenergie-Analyse |

Historischer Explorationscode in `scripts/_exploration/` und Laufzeitprotokolle in
`results/**/*.log` bleiben bewusst lokal; die versionierten Dateien umfassen die
kuratierten Skripte und reproduzierbaren Ergebnisse.

### Gemini-Verifikation (`scripts/gemini_verification/`)

Unabhängige Galerkin-Gesamtprüfungen bei `lambda=100` und `lambda=200` sind mit Skripten, CSV-Ausgaben und Server-Logs archiviert. Der Produktionslauf nutzt `N=200`, `P_max=10000` und bestätigt für `1229/1229` geprüfte Primzahlen eine Vertiefung der Spektrallücke.

---

## Server-Berechnung

Zertifikate wurden auf einer dedizierten Cloud-Instanz (2 vCPU, 8 GB RAM) berechnet. Der Zertifizierer nutzt Intervallarithmetik (mpmath.iv, 50-stellige Genauigkeit) für den geraden Block und float64 mit Cauchy-Restgliedschranken für den ungeraden Block.

---

## Geschwister-Forschungs- & Werkzeug-Ökosystem

Dieses mathematische Forschungsrepository ist Teil der **`research-line`** Open-Science-Initiative und interagiert mit dem modularen **`open-bricks`**-Ökosystem:

| Repository | Bereich / Fokus | Primäre Themen |
|---|---|---|
| **[`research-line/rh-even-dominance`](https://github.com/research-line/rh-even-dominance)** | Spektralkartographie & RH-Atlas | Connes-Spektralprogramm, Weil-Quadratform, Intervallarithmetik |
| **[`research-line/fst-nash`](https://github.com/research-line/fst-nash)** | Funktionale Stabilität & Spieltheorie | Nicht-kooperative Spiele, Gleichgewichtsstabilität, Dynamik |
| **[`research-line/functional-stability-theory`](https://github.com/research-line/functional-stability-theory)** | Mathematische Stabilitätsgrundlagen | Funktionalanalysis, Axiomensysteme, Asymptotische Stabilität |
| **[`research-line/prompt-archaeology-casestudy2`](https://github.com/research-line/prompt-archaeology-casestudy2)** | Empirische LLM-Evolution & Provenienz | Prompt-Linien, Artefakt-Fingerabdrücke, Rekonstruktion |
| **[`research-line/economic-sanctions-coercive-diplomacy`](https://github.com/research-line/economic-sanctions-coercive-diplomacy)** | Quantitative Geopolitische Ökonomie | Sanktionswirkungsmodellierung, Bilateraler Handel, Ökonometrie |
| **[`research-line/crm-cosmology`](https://github.com/research-line/crm-cosmology)** | Relativistische Felder & Kosmologie | Feldentwicklung, Geodäten-Integratoren, Hochpräzisionssimulation |
| **[`research-line/ai-elite-swr`](https://github.com/research-line/ai-elite-swr)** | Open-Science-Forschungsworkflows | Workflow-Automatisierung, Evidenz-Tracing, Protokollprüfung |
| **[`open201miles/open-compute-mcp`](https://github.com/open201miles/open-compute-mcp)** | Hochleistungs-Mathematik/Compute-Engine | Numerische Algorithmen, Matrixzerlegung, Scientific Computing |
| **[`open201miles/codecommander-mcp`](https://github.com/open201miles/codecommander-mcp)** | Codeanalyse & Strukturelles Refactoring | Statische Analyse, Abhängigkeitsgraphen, Qualitätssicherung |
| **[`open201miles/filecommander-mcp`](https://github.com/open201miles/filecommander-mcp)** | Local-First Datei- & Inhalts-Engine | Resiliente Dateioperationen, Sicheres Löschen, Hashing |
| **[`doc-bricks/CleanMarkdown`](https://github.com/doc-bricks/CleanMarkdown)** | Markdown-Linting & Normalisierung | Überschriftenstrukturen, Tabellenformatierung, Dokumentenhygiene |
| **[`doc-bricks/DokuZen`](https://github.com/doc-bricks/DokuZen)** | Mehrsprachige Dokumentations-Engine | Zweisprachige Ausrichtung, Technische Doku, Markdown-Synthese |
| **[`open-bricks`](https://github.com/open-bricks)** | Open-Source-Dachorganisation | Modulare Infrastruktur, Standards, Open-Science-Governance |

---

## Versionsgeschichte

- **Atlas 3.5** (15.12.2026) · Fünf Teile in zwei Sprachen, Literaturregister und Vergleich der Lean-Entwicklungen. Die folgenden Einträge beschreiben frühere Fassungen.
- **3.1.2** (2026-08-23): Auffindbarkeits- und Visual-Architecture-Release: Interaktive Mermaid-Architekturkartographie (`flowchart TD`) und End-to-End-Verifikationslebenszyklus (`sequenceDiagram`), vollständige zweisprachige Dokumentation (`README_de.md`), strukturierte Schnellnavigation, Geschwister-Ökosystem-Matrix und erweiterte Metadaten-Vertragstestsuite (14/14 Tests bestanden).
- **3.1.1** (2026-08-21): Repository-Hygiene und CI-Matrix-Härtung: GitHub Actions automatisierter CI-Matrix-Workflow (`.github/workflows/tests.yml`), PEP 621 Metadatenstandard (`pyproject.toml`), zweisprachige Sicherheitsrichtlinie (`SECURITY.md`), automatisierte Testsuite (`tests/test_metadata.py`) und Metadaten-Vertragsparität.
- **3.1** (2026-05-31): Repo-Synchronisation der Atlas-Pentalogie; Even-Dominance-Begleitpaper auf v1.9 aktualisiert (`10.5281/zenodo.20479145`); Teil I für fünfteilige Strukturierung neu erstellt; kombiniertes englisches PDF regeneriert (103 Seiten); interne Strategie- und QA-Dateien über `.gitignore` isoliert.
- **3.0** (2026-05-26): Umstrukturierung der dreiteiligen Trilogie ("From Landscape to Proof") in den fünfteiligen Atlas ("From Landscape to Atlas"): Teil III aufgeteilt in Spektralrouten (III), Routenübergreifende Synthese (IV) und Conclusio (V); rein strukturelle Reorganisation, bedingter Reduktionsstatus unverändert.
- **2.5** (2026-05-24): Öffentliches Repository mit dem Katalog ausgeschlossener Pfade aus Teil III synchronisiert; Teil III EN/DE und kombinierte PDFs neu gebaut; lokale Agenten-Steuerdateien über `.gitignore` isoliert.
- **2.4** (2026-05-23): Paralleles Programm zu Teil III hinzugefügt; Begleit-Even-Dominance DOI auf `10.5281/zenodo.20291994` aktualisiert.
- **2.3** (2026-05-15): Konditionierung von bedingungslosem Abschluss auf bedingte Reduktion präzisiert; öffentliches Paper-Paket mit der Variationslücken-Revision synchronisiert.
- **2.1** (2026-04-30): Robuste Direct-Frontier-Dominance-Route, Archivierung der Gemini N=200 Serverskripte, Repository-Hygiene-Audit.
- **1.4** (2026-03-27): Gutachtergetriebene Klarstellungen (Prop A6 Interpolation, M1'' explizite Schwelle, Lemma B Trennung Schritt 3/4, Lemma L3 ersetzt, Galerkin-Sicherheitsmargen, Connes2026 Referenzschlüssel).
- **1.3** (2026-03-17): Bibliographische Korrekturen (Connes-Titel, Deninger-Journal, Keiper-Typ).
- **1.2** (2026-03-16): IA-Zertifizierungen (Euler-Maclaurin, OP2 Einfachheit, Lipschitz), explizite PNT-Schranken, neue Skripte.
- **1.1** (2026-03-15): Lemma B/C analytische Schranken, Status auf bewiesene bedingte Schritte aufgewertet.
- **1.0** (2026-03-15): Initiale Veröffentlichung (A6 im Variationsrahmen geschlossen, 33 numerische Zertifikate).

---

## Autor

Lukas Geiger, Bernau, Deutschland
ORCID: [0009-0005-7296-1534](https://orcid.org/0009-0005-7296-1534)

---

## Haftung

Dieses Projekt ist eine **unentgeltliche Open-Source-Schenkung** im Sinne der §§ 516 ff. BGB. Die Haftung des Urhebers ist gemäß **§ 521 BGB** auf **Vorsatz und grobe Fahrlässigkeit** beschränkt. Ergänzend gelten die Haftungsausschlüsse aus GPL-3.0 / MIT / Apache-2.0 §§ 15–16 (je nach gewählter Lizenz).

Nutzung auf eigenes Risiko. Keine Wartungszusage, keine Verfügbarkeitsgarantie, keine Gewähr für Fehlerfreiheit oder Eignung für einen bestimmten Zweck.

This project is an unpaid open-source donation. Liability is limited to intent and gross negligence (§ 521 German Civil Code). Use at your own risk. No warranty, no maintenance guarantee, no fitness-for-purpose assumed.
