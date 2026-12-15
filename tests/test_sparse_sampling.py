"""Integrity checks for the separate sparse-sampling preprint, with no CAS dependencies."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

PAPER = Path(__file__).resolve().parents[1] / "paper" / "sparse-sampling"
CALC = PAPER / "Calculations"


def check_manifest(folder: Path) -> set[str]:
    rows = (folder / "SHA256.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "SHA256\tBytes\tFile"
    paths = set()
    for row in rows[1:]:
        digest, nbytes, name = row.split("\t")
        assert name not in paths
        paths.add(name)
        path = (folder / name).resolve(strict=True)
        assert path.is_relative_to(folder.resolve())
        data = path.read_bytes()
        assert len(data) == int(nbytes)
        assert hashlib.sha256(data).hexdigest() == digest
    return paths


def test_preprint_and_supplement_hashes():
    calculations = check_manifest(CALC)
    assert calculations == {
        "ArithmeticChecks.py", "ArithmeticChecks.txt", "LocalSeries.py", "LocalSeries.txt",
        "SparseTraceChecks.py", "SparseTraceChecks.txt", "SparseSteps.lean", "SparseSteps.txt",
        "Replay.py", "README.md",
    }
    whole = check_manifest(PAPER)
    documents = {
        "SparseSampling_en.pdf", "SparseSampling_en.tex", "SparseSampling_ger.pdf",
        "SparseSampling_ger.tex", "SparseSampling_checks.zip",
    }
    assert whole == documents | {f"Calculations/{name}" for name in calculations | {"SHA256.tsv"}}


def test_archived_and_readable_files_are_identical():
    with ZipFile(PAPER / "SparseSampling_checks.zip") as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 11
        assert set(names) == {f"Calculations/{s}" for s in check_manifest(CALC) | {"SHA256.tsv"}}
        assert archive.testzip() is None
        for name in names:
            assert archive.read(name) == (PAPER / name).read_bytes()


def test_trace_range_and_proof_scope():
    trace = (CALC / "SparseTraceChecks.txt").read_text(encoding="utf-8").splitlines()
    series = [row.split() for row in trace if row.split() and row.split()[0].isdecimal()]
    assert [int(r[0]) for r in series] == list(range(120, 169))
    assert all(len(r) == 6 for r in series)
    lean = (CALC / "SparseSteps.lean").read_text(encoding="utf-8")
    assert "(rank : α → Nat)" in lean
    assert "sorryAx" not in (CALC / "SparseSteps.txt").read_text(encoding="utf-8")
    for theorem in ("remove_small", "collision_count", "termination"):
        assert f"#print axioms {theorem}" in lean
