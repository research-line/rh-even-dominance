"""Verify the supplement and optionally replay Python and Lean checks."""
from pathlib import Path
import csv
import hashlib
import os
import shutil
import subprocess as sp
import sys
import tempfile


HERE = Path(__file__).resolve().parent


def require(test, message):
    if not test:
        raise SystemExit(message)


def verify():
    rows = (HERE / 'SHA256.tsv').read_text(encoding="utf-8").splitlines()
    manifest = list(csv.DictReader(rows, delimiter="\t"))
    for rec in manifest:
        name = rec["File"]
        p = HERE / name
        require(p.parent == HERE and p.resolve() == p, "invalid file " + name)
        data = p.read_bytes()
        require(hashlib.sha256(data).hexdigest() == rec["SHA256"]
                and len(data) == int(rec["Bytes"]), "mismatch " + name)
    print(f"SHA256 OK ({len(manifest)} files)", flush=True)


def transcript(name, command, folder=HERE, env=None):
    child = sp.run(command, cwd=folder, env=env, capture_output=True, check=True)
    require(not child.stderr, child.stderr.decode("utf-8", "replace"))
    observed = child.stdout.decode("utf-8").splitlines()
    wanted = (HERE / (name+".txt")).read_text(encoding="utf-8").splitlines()
    require(observed == wanted, f"{name} produced a different transcript")
    print(name, "OK", flush=True)


def lean_steps():
    lean, checker = shutil.which("lean"), shutil.which("leanchecker")
    require(lean and checker, "put Lean and leanchecker 4.36.0 on PATH")
    version = sp.check_output([lean, "--version"], text=True).strip()
    require("version 4.36.0," in version, "expected Lean 4.36.0")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(HERE / 'SparseSteps.lean', Path(tmp) / 'SparseSteps.lean')
        child = sp.run([lean, "-o", "SparseSteps.olean", "SparseSteps.lean"],
                       cwd=tmp, capture_output=True, text=True, check=True)
        require(not child.stderr, child.stderr)
        lines = (HERE / 'SparseSteps.txt').read_text(encoding='utf-8').splitlines()
        require(child.stdout.splitlines() == lines[1:4], "axiom report differs")
        sp.run([checker, "SparseSteps"], cwd=tmp, check=True,
               env={**os.environ, "LEAN_PATH": tmp})
    print("SparseSteps OK", flush=True)


if __name__ == '__main__':
    mode = sys.argv[1:] or ["check"]
    require(len(mode)==1 and mode[0] in ("check","basic","trace","lean","all"),
            "usage: python Replay.py [check|basic|trace|lean|all]")
    verify()
    if mode[0] in ("basic","all"):
        for stem in ("ArithmeticChecks", "LocalSeries"):
            transcript(stem,[sys.executable, "-B", stem+".py"])
    if mode[0] in ("trace","all"):
        transcript("SparseTraceChecks", [sys.executable, "-B", "SparseTraceChecks.py"])
    if mode[0] in ("lean","all"):
        lean_steps()
