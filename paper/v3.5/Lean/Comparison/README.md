# Vergleich der Dezemberaussage · Comparing the December target

[CompareErh](CompareErh.lean) · [ScaleErh](ScaleErh.lean) · [ClassicalErh](ClassicalErh.lean) · [Herkunft / Notices](NOTICE.md)

Zwei eigene Übertragungen liefern dieselbe Lean-Zielaussage wie die ERH-Aufgabe aus dem Dezemberarchiv. Beide verwenden die öffentliche OpenAI-Entwicklung 384. Die Endmodule sind getrennt zu übersetzen. Die formale Gleichheit der Ausgaben erlaubt keinen Rückschluss auf die Identität des Beweises. Die inzwischen zugängliche [andere Herleitung in project-zeros](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/) wird im Atlas IV separat untersucht.

1. [Originalarchiv](https://alpo.ge/statements_only.tar.gz) außerhalb des Prüfordners speichern und in diesen Ordner wechseln.
2. Mit Python ab 3.10 ausführen, dabei den Pfad zum Archiv angeben.

~~~text
python -B check_reference.py --archive /path/to/statements_only.tar.gz
~~~

Das Skript prüft den SHA-256-Wert des einzelnen 452-Byte-Eintrags. Die fehlenden Zeilen von Spec.lean setzt es nur in einem temporären Verzeichnis ein. Die Datei SHA256.tsv bezeichnet diesen zusammengesetzten Zustand. Die vollständige Registrierung der tatsächlichen Dateien steht im übergeordneten Atlasverzeichnis. Die gespeicherten Prüfungen erfassen 1 081 erfolgreich übersetzte Module und zehn ausgewählte Kernel-Wiederholungen. Die Prüfung dieses Pakets führt diese Läufe nicht erneut aus. Die Option `--sources` vergleicht eine lokale Kopie der zugehörigen externen Quellen. Mit `--rebuild` ist in einer eingerichteten, isolierten Lean-Umgebung ein eigener Lauf möglich.

## English

The two final modules derive exactly the same Lean statement as the December ERH challenge, using OpenAI family 384. Compile them separately. Equality of targets does not identify a proof. Part IV studies the now available [project-zeros development](https://math.mit.edu/~drew/alpoge-anon-claude/project-zeros/) separately.

Download the [original archive](https://alpo.ge/statements_only.tar.gz) outside this folder, run the command above in this directory with Python 3.10 or later and supply its path. Only the single 452-byte member is read. The missing prefix of Spec.lean is supplied in a temporary directory after checking its digest. SHA256.tsv describes this reconstructed state. The outer atlas manifest binds the shipped files. The check validates the records for 1,081 successful module builds and ten selected kernel replays. A fresh build requires the additional arguments `--sources` and `--rebuild`, a prepared isolated environment with Lean 4.34.1 and the pinned Mathlib. See `--help`, [reference.json](reference.json) and [NOTICE.md](NOTICE.md).
