# Echo und Kugelmodell · Echo and sphere model

Die drei lokalen Lean-Dateien und die letzte Ausgabeliste in [Lean-Pruefung.json](Lean-Pruefung.json) gehören zum Routenvergleich im Teil IV. EchoCheck und EchoAudit betreffen die logische Stärke der Fixierung sowie des Abstiegs. Eine gleichwertige Formulierung der RH ist noch kein unabhängiger Schluss. SphereMoment beweist die angegebene Rekursion. Für die Zählung bis zur Höhe 201 steht [kugeln.py](kugeln.py) mit [Ausgabe](Zaehlergebnis.txt) bereit. [Momente.py](Momente.py) kontrolliert die endlichen Momentenrechnungen.

## Reproduction

The first nine modules in the JSON file come from [K. Tynski's indicated commit](https://github.com/ktynski/apollonian-wave/tree/1d41ebc00abd1ba6769d79b3b7150e8b8707b14c/lean). Retrieve them separately, preserving paths. The last three modules are the checks supplied here. In an isolated Lean 4.34.1 environment with Mathlib at `d13f23b723b8a846827a245b89c10fc7d3f11612`, add the directory of the resulting .olean files to LEAN_PATH, then compile the sources in the order listed. This is a separate test environment from the repository's original Lean 4.30.0-rc2 setup. Compare the output, including the axiom lists. The Python scripts take no dependencies outside the standard library. Run `python kugeln.py 201` and `python Momente.py`.
