# RH · The Landscape   /   3.5

## Suchverfahren und Leseschlüssel

**14. und 15. Dezember 2026.** Der Schwerpunkt liegt auf 2024 und 2025. Gesucht wurden Beweise, Widerlegungen, bedingte Schlüsse und benannte Defekte zur Riemannschen Vermutung und zur abc-Vermutung. Arbeiten über Folgerungen, Varianten oder einzelne Methoden bleiben zur Abgrenzung sichtbar. Für frühere Jahre wählten wir Stichproben über Titel, Autorverweise, Zitatketten, klassische Kriterien und Rücknahmen. Für 2026 haben wir vor allem Revisionen, neue formale Entwicklungen und ausgewählte Gegenbehauptungen nachverfolgt.

### Auswahl in dieser Studie

| Größe | Zahl |
| --- | ---: |
| Einträge nach Gruppierung | 13854 |
| arXiv | 2817 |
| Zenodo und DataCite | 9118 |
| GitHub | 1919 |
| Erster Nachweis 2024 | 309 |
| Erster Nachweis 2025 | 2571 |
| Einzeleinordnungen aus beiden Schwerpunktjahren | 1370 von 2880 |
| Einzeleinordnungen insgesamt | 1434 |
| Übrige Einträge mit ausschließlich maschineller Vorauswahl | 12420 |
| Davon vorerst aussortiert | 638 |
| Gesondert angebotene Textverweise | 15 |

Die Zählung bezieht sich auf Plattformkennungen. Zahl und Qualität der Beweise lassen sich aus diesen Werten nicht ablesen. Ein Manuskript kann mehrere Kennungen besitzen. Ein Repositorium kann mehrere Manuskripte oder nur Aufgaben enthalten. Die gesonderten Textverweise erschließen zentrale Quellen direkt aus der Studie und können sich mit den Suchtreffern überschneiden.

### Wie sich die Auswahl nachvollziehen lässt

1. **Abfragen.** In [Abfragen.tsv](Abfragen.tsv) stehen Suchausdrücke, Schnittstellen, Parameter, Zeitpunkt in UTC, Anzahl gemeldeter Treffer und Anzahl gelesener Zeilen einschließlich Überschneidungen. 22 Abfragen liefen über arXiv, acht über DataCite mit der Zenodo-Kennung `cern.zenodo`, sechs direkt über Zenodo und 44 über die GitHub-Repositoriumssuche. Dazu gehören die drei gesonderten Suchen bei OpenAI, Anthropic und Google DeepMind. Diese drei Suchen dienten dem Auffinden von Projekten. Treffer kamen nur über die thematische Suche oder über eine gesonderte Auswahl in die Studie. [Fassungen.tsv](Fassungen.tsv) dokumentiert zwölf zusätzlich festgehaltene Dateien mit Commit und Git-Objekt. Weitere feste Verweise stehen in den Artikeln. Die sechs initial gescheiterten Zenodo-Abfragen mit HTTP 400 sind separat markiert. Gezählt werden allein die 80 abgeschlossenen Abfragen. Eine andere Seitengröße und angepasste Suchausdrücke machten den direkten Abgleich möglich. DataCite ergänzt insbesondere die Versionsbeziehungen. Vollständig abgeholt bedeutet, dass die Abfrage die gemeldete Zeilenzahl erreichte. Eine erneute Abfrage kann andere Ergebnisse liefern.
2. **Gruppierung.** Gemeinsame Ausgangsmenge sind 14 824 verschiedene Plattformkennungen. Davon entfallen 9 527 auf Zenodo, 2 993 auf arXiv und 2 304 auf GitHub. Nach Zuordnung entstehen 13 854 RH- und 1 297 abc-Einträge, mit 327 Überschneidungen. Wir gruppieren bei arXiv nach Stammnummer, bei Zenodo nach Konzept und bekannten Versionsbeziehungen und bei GitHub nach numerischer Repositoriumskennung. Die direkte Zenodo-Fassung erhielt bei divergierender Auswahl den Vorrang. Bei 24 Gruppen wurde dabei ein anderer Letztstand als im ursprünglichen DataCite-Abzug gewählt. Verknüpfungen über Plattformgrenzen hinaus nennen wir bei dokumentierter Zuordnung. Ein Textverweis auf eine ältere Fassung bleibt sinnvoll, wenn nur diese Fassung Gegenstand der Kritik war.
3. **Vertiefung.** Von 3 208 Kennungen beider Themen mit Erstnachweis 2024 oder 2025 sind 398 arXiv-Einträge mit separat abgerufener Zusammenfassungsseite, 2 134 Zenodo-Gruppen und 676 GitHub-Repositorien. Zu 1 763 der Zenodo-Gruppen liegen direkte Angaben vor. Bei 371 ergab der Abruf HTTP 410. Für 616 der Repositorien war ein README verfügbar. Bei den übrigen wurde mit den verfügbaren Metadaten gearbeitet. Im gesamten Zeitraum dokumentieren die arXiv-Seiten 49 explizite Rücknahmen, darunter auch Randtreffer. Die Einstellung oder Entfernung eines Zugangs allein begründet weder eine Rücknahme noch einen mathematischen Einwand.
4. **Filter.** [Suchfilter.py](Suchfilter.py) dokumentiert die verwendeten Ausdrücke und die Reihenfolge der automatischen Regeln. Die Eingabe besteht aus UTF-8-JSON-Zeilen mit den öffentlich bezogenen Metadaten. Die Felder nennt der Quelltext. Verwendet wurden je nach Verfügbarkeit Titel, Kurzbeschreibung, Abstract, Kommentare, ein Rücknahmevermerk der Plattform und bei GitHub bis zu 42 000 normalisierte Zeichen einschließlich Beschreibung und README. Das Titelsignal berücksichtigt bei GitHub die Kurzbeschreibung. In einem Textfenster wird beispielsweise zwischen einem Beweiswort neben dem Problemnamen, einem möglichen Einwand und einer Einschränkung unterschieden. Das erste Signal in der Prioritätsfolge ist sichtbar. Hinweise auf Korrektur können auch fremde oder hypothetische Fehler betreffen. Darum brauchen sie eine Einzelprüfung. Impressumsdaten, Volltexte und Abstracts sind in diesen Tabellen nicht erneut verbreitet. Die Suchauswahl lässt sich mit neuen Daten wiederholen, identische Eingaben lassen sich aus den gekürzten Titeln allein nicht rekonstruieren.
5. **Einordnung.** Die Route folgt dem entscheidenden Schritt, soweit er sich aus der angegebenen Grundlage erkennen lässt. Die automatische Zuordnung dient der Orientierung. Für die Einzelfälle wurde sie anhand der Quelle geprüft und bei Bedarf ersetzt. Vorrang hatten direkte Lösungs- und Gegenansprüche, Rücknahme- und Korrekturhinweise, frühe Vorläufer und Texte mit einer konkreten Verbindung zur Studie. Titel und Abstract geben Auskunft über den eigenen Anspruch des jeweiligen Autors. Für zentrale Passagen wurden Herleitungen im Volltext, Gegenrechnungen, festgehaltene Codefassungen oder formale Prüfberichte herangezogen. Für die übrigen Treffer liegt keine systematische Volltextprüfung vor. Die Auswahl ist weder vollständig noch eine statistische Stichprobe. Ergebnisse über Teilprobleme und gescheiterte Wege gehören ausdrücklich zum Register.

### Tabellen und Datumsangaben

* [Titel.tsv](Titel.tsv) enthält sämtliche Treffer dieser Ansicht, auch ausgeschiedene. `id` verbindet die Tabellen. Die Anfangsbuchstaben X, Z und G kennzeichnen arXiv, Zenodo und GitHub. `key` verweist auf die konkrete Fassung oder das Repositorium. `first_seen` ist der früheste gefundene Plattformnachweis, bei GitHub das Anlagedatum. `first_issue` und `issue` geben die früheste ermittelte und die ausgewählte Ausgabedatierung wieder, soweit vorhanden. Diese können von einer Registrierung (`registered`) oder einer Änderung (`edited`) abweichen. Bei GitHub steht `issue` für den letzten erfassten Push mit dem Änderungs- oder Anlagedatum als Ersatz. Diese Daten entscheiden weder die Urheberschaft noch das Datum eines konkreten Beweisschritts.
* `method` beschreibt die zugrunde liegenden Metadaten. `queries` führt zu den Suchschlüsseln. Bei direkt ergänzten Funden kann die Liste leer sein. `signal`, `term` und `suggested` stammen aus der automatischen Vorauswahl. Sie bleiben bei späterer Änderung der Zuordnung sichtbar. Der Filter sortierte zunächst 648 Einträge aus. `status`, `depth` und `route` geben den Stand nach der Durchsicht an. `noted=1` verweist auf [Einzelpruefungen.tsv](Einzelpruefungen.tsv). Dort werden die Kürzel ausgeschrieben. M und U stehen für noch unbewertete bzw. vorerst aussortierte Suchtreffer. `i` bedeutet automatische Auswahl. `item` und `sha256` benennen ein ergänzendes Belegstück aus dem Recherchebestand, etwa ein PDF, die arXiv-Seite oder ein README. Eine Prüfsumme allein belegt keine inhaltliche Prüfung. Zusätzliche Direktprüfungen stehen in den Notizen und Texten.
* [Weitere_Quellen.tsv](Weitere_Quellen.tsv) entspricht der gesonderten Ansicht mit ausgewählten Quellen aus dem Text. Die Routenangabe verweist auf einen oder mehrere Teile der Studie. Sie besagt keine Übereinstimmung der Ergebnisse.
* Die mit Tabulator getrennten Dateien verwenden UTF-8 mit Byte-Reihenfolgezeichen. Spalten mit Kennungen beim Import als Text lesen. Potenziell als Formeln lesbare Zellen erhalten ein führendes Apostroph. Lange Titel und Namenslisten sind gekürzt, Kontaktangaben herausgefiltert. Maßgeblich für Zitate ist die verlinkte Fassung.

Die Durchsicht erfolgte mit Unterstützung von KI-Systemen. Fremde Beurteilungen werden der jeweiligen Quelle zugeordnet. Ein eigenes Urteil zu einem Einzelschritt gilt nur für den bezeichneten Text und die betrachteten Voraussetzungen.

---

## Method and reading guide

**14 and 15 December 2026.** The search focused on 2024 and 2025. We looked for proofs, disproofs, conditional deductions and identified gaps concerning the Riemann hypothesis and the abc conjecture. Papers on consequences, variants and individual methods remain visible to clarify the scope. For earlier years we sampled titles, author references, citation chains, classical criteria and withdrawals. For 2026 we followed revisions, new formal developments and selected counterclaims.

### Selection for this study

| Unit | Count |
| --- | ---: |
| Entries after grouping | 13854 |
| arXiv | 2817 |
| Zenodo and DataCite | 9118 |
| GitHub | 1919 |
| First recorded in 2024 | 309 |
| First recorded in 2025 | 2571 |
| Individual notes from the two focus years | 1370 of 2880 |
| Individual notes overall | 1434 |
| Remaining entries with only automatic screening | 12420 |
| Of these, provisionally excluded | 638 |
| Additional reading links shown separately | 15 |

The counts refer to platform identifiers. They tell us neither the number nor the quality of proofs. One manuscript may have several identifiers. One repository can contain several manuscripts or just challenges. The separate reading links provide direct access to sources discussed in the study and can overlap with the search hits.

### How to trace the selection

1. **Queries.** [Abfragen.tsv](Abfragen.tsv) records expressions, interfaces, parameters, UTC times, reported hits and row counts including overlaps. We ran 22 queries on arXiv, eight through DataCite with the Zenodo identifier `cern.zenodo`, six directly on Zenodo and 44 in GitHub repository search. The last group includes three separate searches at OpenAI, Anthropic and Google DeepMind to locate relevant projects. Those repositories entered the study only through topical searches or separate selection. [Fassungen.tsv](Fassungen.tsv) records twelve additional files with commit and Git object identifiers. The articles contain other pinned references. Six initial Zenodo queries that failed with HTTP 400 are separately marked. We count only the 80 completed searches. A smaller page size and adjusted expressions enabled direct comparison. DataCite supplied additional version links. Completion means reaching the reported row count. The same query can return different records later.
2. **Grouping.** The two studies draw on 14,824 distinct platform identifiers, comprising 9,527 Zenodo entries, 2,993 on arXiv and 2,304 on GitHub. Assignment gives 13,854 RH and 1,297 abc entries, with 327 overlaps. Grouping uses the base arXiv number, the Zenodo concept and known version links, or the numeric GitHub repository ID. We preferred direct Zenodo records where they disagreed with the initial selection. For 24 groups this gave a different latest edition from the initial DataCite extract. We report documented links between platforms. An earlier version is still relevant if it alone was the object of a critique.
3. **Additional checks.** The 3,208 identifiers first seen in the two focus years include 398 arXiv entries with separately retrieved abstract pages, 2,134 Zenodo groups and 676 GitHub repositories. Of the Zenodo groups, 1,763 have direct metadata and 371 returned HTTP 410. README material was available for 616 repositories. We used the available metadata for the remainder. Across the entire period, arXiv pages document 49 explicit withdrawals, including peripheral hits. Removal or loss of access alone establishes neither a withdrawal nor a mathematical objection.
4. **Filter.** [Suchfilter.py](Suchfilter.py) records the expressions and order of automatic rules. Input consists of UTF-8 JSON lines based on public metadata. The script lists the fields. Where available, we used titles, short descriptions, abstracts, comments, explicit platform withdrawal indicators and, for GitHub, up to 42,000 normalized characters including descriptions and README content. For GitHub the title signal includes the short description. Context around a keyword can flag a nearby proof term, potential objection or qualification. The first matching signal in priority order is shown. Corrections can refer to unrelated or hypothetical errors and therefore need individual verification. These tables omit contact details, full texts and abstracts. New records can be screened with the same rules. The shortened titles alone do not suffice to recreate the exact inputs.
5. **Assessment.** We assign a route by the crucial step insofar as the recorded evidence identifies it. The automatic suggestion guides reading. For individual notes we assessed it against the source and replaced it where necessary. Priority went to direct claims of proof and disproof, indications of withdrawal or revision, earlier work and texts with a specific connection to the study. Titles and abstracts establish the author's stated aim. For central passages we consulted the derivation in the text, independent calculations, pinned code or formal check reports. We did not undertake a systematic full-text review of all other hits. The selection is neither exhaustive nor a statistical sample. Partial results and failed approaches are part of the index.

### Tables and dates

* [Titel.tsv](Titel.tsv) includes all hits in this view, even those provisionally excluded. The common `id` joins the tables. Initials X, Z and G identify arXiv, Zenodo and GitHub. The `key` field identifies the edition or repository. The earliest platform record we found is `first_seen`, the creation date for GitHub. The fields `first_issue` and `issue` give the earliest identified and selected publication dates where available. These may differ from registration (`registered`) or modification (`edited`). On GitHub, `issue` denotes the last recorded push, falling back to modification or creation. These dates determine neither authorship nor the date of any specific proof step.
* The `method` field describes the underlying metadata. The `queries` field links to the search keys and may be empty for direct additions. The `signal`, `term` and `suggested` fields come from automatic screening. They remain visible after subsequent changes of route. The initial filter set aside 648 entries. The `status`, `depth` and `route` fields describe the outcome after screening. The value `noted=1` links to [Einzelpruefungen.tsv](Einzelpruefungen.tsv), where the codes are expanded. M denotes hits awaiting assessment and U provisional exclusions. The code `i` denotes automatic selection. Where available, `item` and `sha256` identify additional material such as a PDF, arXiv page or README. A digest alone does not establish that the text was checked. The notes and articles record additional direct checks.
* [Weitere_Quellen.tsv](Weitere_Quellen.tsv) corresponds to the separate reading view. The route points to one or more parts of the study. It implies no agreement about results.
* The tab-separated files use UTF-8 with a byte order mark. Import identifier columns as text. Potential spreadsheet formulas have a leading apostrophe. Long titles and author lists are abbreviated and contact details filtered. Cite the linked edition.

AI systems assisted in the review. Assessments by others are attributed to the respective source. Our findings about an individual step apply only to the text and assumptions identified.
