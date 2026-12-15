"""Read the two verified dependency graphs made by Verweise.py.
Output file names are relative to the working directory.
Run python3 Pfade.py Spur. The source module mapping comes from
Arithmetic_part12of14.tar.gz, checked independently by Archivtest.py.
"""

import json, gzip, sys, hashlib
from pathlib import Path
from collections import Counter
from collections import deque


def solGraph(p):
    G = json.loads(gzip.decompress(Path(p).read_bytes()))
    top = "w493061.w765667"
    tree = {top: None}
    Q = deque([top])
    while Q:
        k = Q.popleft()
        for sub in G[k][2] + G[k][1]:
            if sub not in tree:
                tree[sub] = k
                Q.append(sub)

    def trail(k):
        q = [k]
        while tree[k] is not None:
            k = tree[k]
            q.append(k)
        return list(reversed(q))

    return G, tree, trail


ROUTE = [
    ("w493061.w765667", "Statements.ExtendedRiemannHypothesisProvedB", 10, "ERH target"),
    ("w920300.w591126.w012975", "P.M80051", 11, "compilation of inputs"),
    ("w920300.w551064", "P.M05175", 72, "combines the two inputs"),
    ("w920300.w930170.w012975", "P.M33739", 66, "entire extension and reflection"),
    ("v648205.v879065.w797686", "P.M73338", 36, "functional equation input"),
    ("w920300.w230043", "P.M79029", 55, "completed function"),
    ("w883580.w578280", "P.M26845", 17, "zero-free right half-plane"),
    ("w883580.w697485", "P.M87040", 16, "target for all fields"),
    ("w883580.w937773", "P.M87040", 11, "regularised zeta on a half-plane"),
    ("w883580.Field.v690086.w257672", "P.M26845", 13, "arithmetic package"),
    ("w883580.Field.v690086.w442776", "P.M13249", 34, "local to global"),
    ("w883580.Field.v690086.w991270", "P.M66326", 24, "conversion of the arithmetic package"),
    ("w883580.Field.v690086.w528948", "P.M13249", 24, "moving upper scale"),
    ("w883580.Field.v690086.w525077", "P.M62381", 21, "bound before removal of cutoff"),
    ("w883580.w979540", "P.M98999", 12, "exact upper scale"),
    ("w883580.w085564", "P.M58923", 12, "Galois closure"),
    ("w883580.w645951", "P.M18855", 18, "subfield via fixing subgroup"),
    ("w883580.w510574", "P.M64602", 13, "continuation after removal of a pole"),
    ("w883580.w409637", "P.M42408", 39, "exponential integrability"),
    ("w883580.w458222", "P.M85263", 28, "transform"),
    ("w883580.w238839", "P.M29208", 27, "two-scale estimate"),
    ("w883580.w536640", "P.M29208", 34, "truncated estimate"),
    ("w883580.w761053", "P.M29208", 50, "Frobenius weight"),
    ("w883580.w844987", "P.M29208", 57, "split primes"),
    ("w883580.w812585", "P.M29208", 23, "mass of admissible scales"),
    ("w883580.w924064", "P.M18924", 23, "supply of split primes"),
    ("w883580.w873176", "P.M40988", 15, "integrated weight"),
    ("w883580.w155627", "P.M40988", 12, "quartic cutoff"),
]


def save(f, s):
    p = Path(f)
    if p.is_symlink() or (p.exists() and p.read_text(encoding="utf-8") != s):
        raise ValueError(f)
    if not p.exists():
        with p.open("x", encoding="utf-8") as g:
            g.write(s)


def report(root):
    diag = {}
    targets = []
    for part in ("challenge", "solution"):
        G, tree, trail = solGraph(root / (part + "-graph.json.gz"))
        src = json.loads((root / (part + "-info.json")).read_bytes())
        assert len(tree) == len(G) == src["reachable"] and src["edges"] == sum(
            len(set(a + b)) for _, a, b in G.values()
        )
        diag[part] = dict(
            export_hash=src["sha256"],
            reachable=len(G),
            edges=src["edges"],
            axioms=src["axioms"],
            kind=src["kind"],
            root=src["root"],
        )
        if part == "challenge":
            assert "sorryAx" in src["root"][2]
            continue
        assert src["axioms"] == ["Classical.choice", "Quot.sound", "propext"]
        assert "sorryAx" not in G
        print("root", src["root"])
        used = set()
        for k, m, l, title in ROUTE:
            if k not in tree:
                print("not found", k, [(v, len(trail(v))) for v in G if v.endswith("." + k.split(".")[-1])][:8])
                continue
            t = trail(k)
            arcs = []
            for x, y in zip(t, t[1:]):
                _, ty, v = G[x]
                role = ("type" if y in ty else "") + ("+" if y in ty and y in v else "") + ("value" if y in v else "")
                assert role
                used.add((x, y, role))
                arcs.append(role)
            targets.append([m, str(l), title, k, str(len(t) - 1), " > ".join(t), " > ".join(arcs)])
        print("classified", len(targets), "arcs", len(used))
        for x, y, u in sorted(used):
            if "value" not in u and any(y == t[0] for t in ROUTE):
                print("type only", y)
    print("n targets:", len(ROUTE))
    if len(targets) != len(ROUTE):
        return False
    save(
        "Pfade.tsv",
        "module\tline\tstep\ttarget\tdistance\tpath\treference\n" + "".join("\t".join(row) + "\n" for row in targets),
    )
    save("Kanten.tsv", "from\tto\treference\n" + "".join("\t".join(row) + "\n" for row in sorted(used)))
    save("Fakten.json", json.dumps(diag, ensure_ascii=False, indent=2) + "\n")
    return True


if __name__ == "__main__":
    if not report(Path(sys.argv[1])):
        raise SystemExit(2)
