"""Usage: python3 Archivtest.py Arithmetic_part12of14.tar.gz ExtendedRiemannHypothesis.lean
The compressed archive is read in memory, never extracted. Import counts
refer to the internal .lean modules under project-zeros/src/. No kernel run.
"""

import gzip, io, sys, tarfile, hashlib, json, re
from pathlib import Path
from Pfade import ROUTE, save


def digest(b):
    return hashlib.sha256(b).hexdigest()


def need(x, message):
    if not x:
        raise ValueError(message)


def read(p):
    b = Path(p).read_bytes()
    if str(p).endswith(".bin.gz") or str(p).endswith(".txt.gz"):
        b = gzip.decompress(b)
    return b


def getimp(s):
    return re.findall(r"(?m)^\s*(?:public\s+)?import\s+([^ \s-][\w\.\d]+)", s)


def depsAA(d):
    return {k: [v for v in getimp(t) if v in d] for k, t in d.items()}


def closeAA(ds, n):
    todo = [n] if type(n) is str else list(n)
    seen = set()
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo.extend(v for v in ds.get(k, []) if v not in seen)
    return seen


zz = "project-zeros"
zt = "Statements.ExtendedRiemannHypothesisProvedB"


def main():
    b = read(sys.argv[1])
    sha = digest(b)
    need(sha == "824760f2607481c851d00aa8c5c52718ac53d715400694bda23120e6219d9334", "archive SHA-256")
    modules = {}
    with tarfile.open(fileobj=io.BytesIO(b), mode="r:gz") as archive:
        for m in archive:
            prefix = "project-zeros/src/"
            if not m.isfile() or not m.name.endswith(".lean") or prefix not in m.name:
                continue
            name = m.name.split(prefix)[-1].removesuffix(".lean").replace("/", ".")
            need(name not in modules and 0 < m.size < 12000000, name)
            modules[name] = archive.extractfile(m).read().decode("utf-8")
    G = depsAA(modules)
    use = closeAA(G, zt)
    check = read(sys.argv[2]).decode("utf-8")
    stub = "theorem statement : Statement := sorry"
    need(check.count(stub) == 1, "one stub")

    def norm(t):
        return "\n".join(x.rstrip() for x in t.splitlines() if x.strip())

    core = norm(check.replace(stub, ""))
    need(norm(modules["Statements.ExtendedRiemannHypothesis"]) == core, "statement differs")
    need("theorem w765667 : ExtendedRiemannHypothesis.Statement := w920300.w591126.w012975" in modules[zt], "root")
    need("theorem w012975 : w740790 := w551064 v648205.v879065.w797686 w883580.w578280" in modules["P.M80051"], "body")
    rows = []
    for q, m, l, r in ROUTE:
        need(m in use, m)
        ln = modules[m].splitlines()[l - 1]
        need(re.search(r"(?<!\w)" + re.escape(q.split(".")[-1]) + r"(?!\w)", ln), (q, m, l, ln[:90]))
        rows.append([q, m, str(l), digest(modules[m].encode()), digest(ln.encode())])
    info = dict(
        archive=sha,
        challenge=digest(check.encode()),
        statement_normalised=digest(core.encode()),
        landmarks=len(rows),
        modules=len(modules),
        lines=sum(len(x.splitlines()) for x in modules.values()),
        imports_with_root=len(use),
        lines_used=sum(len(modules[m].splitlines()) for m in use),
    )
    need((info["imports_with_root"], info["lines_used"]) == (3707, 513631), info)
    save(
        "Modulbelege.tsv",
        "declaration\tmodule\tline\tsha256_module\tsha256_line\n" + "".join("\t".join(row) + "\n" for row in rows),
    )
    save("Archiv.json", json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
