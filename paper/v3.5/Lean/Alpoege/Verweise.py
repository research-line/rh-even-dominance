"""Read the MIT Lean 4 JSON export. Do not run any code in the archive.
Save direct type and body references, keeping the auxiliary Lean declarations.
Usage: python3 Verweise.py file.ndjson.zst output-directory [solution|challenge].
A zstd CLI is required. The source hash is checked before any report is saved.
"""

from pathlib import Path
import array, hashlib, collections, gzip, sys, time, json, re, os, subprocess, shutil

HASHES = {
    "solution": ("80629ca378de3b63431d9389963e94ec3d02d6961e0f14ce0c086116c596857e", 49312512),
    "challenge": ("a207cbac397741b3e05fc68e50bd84bda10002d6fac9ecd43dad0923cac82213", 3817973),
}
TARGET = "w493061.w765667"


def parse(path, which):
    if which not in HASHES:
        raise ValueError(which)
    sha = hashlib.sha256()
    cnt = collections.Counter()
    names = [""]
    defs = {}
    l = array.array("i")
    r = array.array("i")
    w = array.array("i")
    z = shutil.which("zstd") or "/opt/homebrew/bin/zstd"
    loads = json.loads
    started = time.monotonic()
    with subprocess.Popen([z, "-dc", str(path)], stdout=subprocess.PIPE, bufsize=2**20) as t:
        for i, line in enumerate(t.stdout, 1):
            sha.update(line)
            obj = loads(line)
            if "ie" in obj:
                j = obj["ie"]
                if j != len(l):
                    raise ValueError((j, len(l)))
                a = b = c = 0
                if "app" in obj:
                    v = obj["app"]
                    a = v["fn"] + 1
                    b = v["arg"] + 1
                elif "const" in obj:
                    a = -obj["const"]["name"]
                elif "lam" in obj:
                    v = obj["lam"]
                    a = v["type"] + 1
                    b = v["body"] + 1
                elif "forallE" in obj:
                    v = obj["forallE"]
                    a = v["type"] + 1
                    b = v["body"] + 1
                elif "letE" in obj:
                    v = obj["letE"]
                    a = v["type"] + 1
                    b = v["body"] + 1
                    c = v["value"] + 1
                elif "proj" in obj:
                    v = obj["proj"]
                    a = -v["typeName"]
                    b = v["struct"] + 1
                elif not any(k in obj for k in ("sort", "natVal", "bvar", "strVal")):
                    raise ValueError((i, obj))
                l.append(a)
                r.append(b)
                w.append(c)
                continue
            if "in" in obj:
                if obj["in"] != len(names):
                    raise ValueError("name ID")
                if "num" in obj:
                    p = obj["num"]
                    ss = str(p["i"])
                else:
                    p = obj["str"]
                    ss = p["str"]
                names.append((names[p["pre"]] + "." if p["pre"] else "") + ss)
                continue
            if "il" in obj:
                continue
            if "meta" in obj:
                meta = obj["meta"]
                continue
            if len(obj) != 1:
                raise ValueError(obj)
            k, v = next(iter(obj.items()))
            cnt[k] += 1
            if k in ("def", "thm", "axiom", "opaque", "quot"):
                n = v["name"]
                defs[n] = (k, [v["type"]], [v["value"]] if "value" in v else [], [])
            elif k == "inductive":
                for kind in ("types", "ctors", "recs"):
                    for x in v[kind]:
                        n = x["name"]
                        defs[n] = (
                            kind,
                            [x["type"]],
                            [z["rhs"] for z in x.get("rules", [])],
                            [z["ctor"] for z in x.get("rules", [])],
                        )
            else:
                raise ValueError(k)
        if t.wait():
            raise ValueError("zstd")
    if (sha.hexdigest(), i) != HASHES[which]:
        raise ValueError("Wrong export")
    print(which, sha.hexdigest(), i, len(l), len(names), len(defs), round(time.monotonic() - started), flush=True)

    def reach(roots):
        todo = list(roots)
        seen = set()
        out = set()
        while todo:
            u = todo.pop()
            if u in seen:
                continue
            seen.add(u)
            for x in (l[u], r[u], w[u]):
                if x < 0:
                    out.add(-x)
                if x > 0:
                    todo.append(x - 1)
        return out

    ind = [n for n in defs if names[n] == TARGET]
    if len(ind) != 1:
        raise ValueError(ind)
    todo = ind[:]
    D = {}
    mis = set()
    while todo:
        n = todo.pop()
        if n in D:
            continue
        if n not in defs:
            mis.add(n)
            continue
        k, ty, pr, extra = defs[n]
        tp = reach(ty)
        va = reach(pr).union(extra)
        D[n] = (k, tp, va)
        todo.extend([u for u in tp | va if u not in D])
    if mis:
        raise ValueError([names[n] for n in list(mis)[:20]])
    named = {n: names[n] for n in D}
    if len(set(named.values())) != len(named):
        raise ValueError("ambiguous dotted identifiers")
    graph = {named[n]: [k, sorted(named[u] for u in tp), sorted(named[u] for u in va)] for n, (k, tp, va) in D.items()}
    info = dict(
        export=which,
        meta=meta,
        sha256=sha.hexdigest(),
        rows=i,
        expressions=len(l),
        names=len(names) - 1,
        declarations=len(defs),
        kind=dict(cnt),
        target=TARGET,
        root=graph[TARGET],
        reachable=len(D),
        edges=sum(len(set(b + c)) for a, b, c in graph.values()),
        axioms=sorted(n for n, v in graph.items() if v[0] == "axiom"),
        usesQuot=any(x[0] == "quot" for x in graph.values()),
        absent=len(mis),
    )
    print(
        info["root"],
        info["reachable"],
        info["edges"],
        info["axioms"][:10],
        round(time.monotonic() - started),
        flush=True,
    )
    return graph, info


def save(p, graph, info):
    p.mkdir(exist_ok=True)
    if p.is_symlink():
        raise ValueError("output")
    for suf, data in [
        (
            "graph.json.gz",
            gzip.compress(
                json.dumps(graph, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(),
                compresslevel=2,
                mtime=0,
            ),
        ),
        ("info.json", (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode()),
    ]:
        to = p / (info["export"] + "-" + suf)
        if to.is_symlink() or (to.exists() and to.read_bytes() != data):
            raise ValueError(to)
        if not to.exists():
            with to.open("xb") as f:
                f.write(data)


if __name__ == "__main__":
    save(Path(sys.argv[2]), *parse(Path(sys.argv[1]), sys.argv[3]))
