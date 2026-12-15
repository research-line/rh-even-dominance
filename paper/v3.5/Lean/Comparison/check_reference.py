#!/usr/bin/env python3
"""Read the build evidence. Optional independent rebuild, using preinstalled sources."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import tarfile

if not __debug__:
    sys.exit("Run without -O")
BASE = Path(__file__).resolve().parent
REV = "0a7d702ba75db81ba09de7600adeefcd637588c1"
ML = "d13f23b723b8a846827a245b89c10fc7d3f11612"
ARC = "babfb014ca22748a77c0146d93eb6f8bcc41b66f978052f0078a31bb8d8c477f"
MAN = "502c7068ab048da12e2074f0328b2e151a7ab761d87f1cadd4acd96788147eed"
LOG = "be2168895f786838f19d68bc14a308f4c8a848f120b478dc0b0dfa75881db129"
MAIN = "OAI.NumberTheory.ExtendedRiemannHypothesis.Main"
CRIT = MAIN[:-4]+"Comparison.CriticalLine"
TARGET = "ExtendedRiemannHypothesis.statement"
TYP = TARGET+" : ExtendedRiemannHypothesis.Statement"
LOCAL = ["ResearchProofs/Projects/"+k+"/"+u+".lean"
         for k in ("RhArtin","RhArtinProduct","RhErh") for u in ("Spec","Proof")]
END = ["CompareErh", "ScaleErh"]
QEND = "ClassicalErh"
def sha(x):
    return hashlib.sha256(x).hexdigest()
def get(n):
    p=BASE/n
    assert p.resolve().is_relative_to(BASE) and not p.is_symlink()
    return p.read_bytes()
def txt(n):
    return get(n).decode("utf-8")
def doc(n):
    return json.loads(get(n))
def raw(n):
    return n.replace(".","/")+".lean"
def inspect(name,s):
    normalized = " ".join(s.split())
    if name==QEND:
        assert "DecemberAtQ.classicalRH : RiemannHypothesis" in normalized
        for q in ["DecemberAtQ.ofDecember","DecemberAtQ.classicalRH"]:
            assert "'"+q+"' depends on axioms: [propext, Classical.choice, Quot.sound]" in normalized
        assert not re.search(r"\bsorry(Ax)?\b|declaration uses|error:",s)
        return
    assert TYP in normalized
    decls = [TARGET]+(["ErhComparison.internal_iff",MAIN[:-4]+"dedekindZeta_criticalLine"]
                       if name==END[0] else ["ScaleExclusion.uniform"])
    for q in decls:
        assert "'"+q+"' depends on axioms: [propext, Classical.choice, Quot.sound]" in normalized,q
    assert not re.search(r"\bsorry(Ax)?\b|declaration uses|error:",s)
def packet():
    lines=txt("SHA256.tsv").splitlines()
    assert lines[0]=="SHA256\tBytes\tPfad"
    checked=set()
    for l in lines[1:]:
        h,b,p=l.split("\t")
        assert p not in checked and len(get(p))==int(b) and sha(get(p))==h,p
        checked.add(p)
    actual={x.relative_to(BASE).as_posix() for x in BASE.rglob("*")
            if x.is_file() and x.name!="SHA256.tsv" and "__pycache__" not in x.parts}
    assert checked==actual,(actual-checked,checked-actual)
    assert sha(get("oa1081.json"))==MAN and sha(get("progress.jsonl"))==LOG
    a=doc("reference.json")
    v=doc("verdict.json")
    g=doc("oa1081.json")
    assert a["queue"]["status"]=="success" and a["queue"]["exit_code"]==0
    assert v["status"]=="done" and g["main"]==MAIN
    assert v["ref"]==a["git"]==g["ref"]==REV and a["mathlib"]==v["mathrev"]==ML
    assert a["archive"]==ARC and v["progress"]==LOG and v["source"]==MAN
    assert v["lean"]=="4.34.1" and "5045d0056413266e57c625dcd7c365b10e377c52" in a["lean"]
    assert txt("lean-toolchain").strip()=="leanprover/lean4:v4.34.1"
    assert {x["name"]:x.get("rev") for x in doc("oa-manifest.json")["packages"]}["mathlib"]==ML
    assert sha(get("mathlib-manifest.json"))=="8f67b2cf24143ac091cdb425e886c2164b2fc2d6fbccd6db9454b697f9541a67"
    assert v["warnings"]==v["reused"]==0
    files=g["files"]
    built=[]
    for line in txt("progress.jsonl").splitlines():
        p=json.loads(line)
        n=p["name"]
        assert p["job"]==v["job"] and not p["reused"] and p["warnings"]==0
        assert p["logsha"]==sha(b"") and p["source"]==files[n]["sha256"],n
        assert p["olean"]==p["products"][n.split(".")[-1]+".olean"]
        assert n not in built and set(files[n]["deps"]).issubset(built),n
        built.append(n)
    assert set(built)==set(files) and len(built)==v["modules"]==1081
    assert files[MAIN]["git"]=="647e16bc70d89ee5466093b564b7050b7d869db9"
    for f in LOCAL+[n+".lean" for n in END]:
        assert sha(get(f))==a["local"][f]["source"]
        assert not re.search(r"\b(sorry(Ax)?|admit|axiom|unsafe|implemented_by)\b",txt(f)),f
    for f in LOCAL:
        tag=f.split("Projects/")[1]
        old=a["frozen_hashes"][tag]
        if tag in ("RhArtin/Proof.lean","RhArtinProduct/Proof.lean"):
            backup="original/"+tag+".txt"
            assert sha(get(backup))==old
            s=txt(backup).replace("mul_apply_eq_comp","Module.End.mul_apply")
            if tag.startswith("RhArtinProduct/"):
                s=s.replace("Ring.HasFiniteQuotients.finite_absNorm_eq","Ideal.finite_setOfPred_absNorm_eq")
                s=s.replace("absNorm I = 0} by simp,","absNorm I = 0} by simp [Ideal.absNorm_eq_zero_iff],")
            assert s==txt(f),f
        else:
            assert sha(get(f))==old
    s=get(LOCAL[-2]).split(b"end ExtendedRiemannHypothesis")[0]
    restored=s+b"theorem statement : Statement := sorry\n\nend ExtendedRiemannHypothesis\n"
    assert len(restored)==452 and sha(restored)==ARC
    seen={}
    for n in END:
        src=txt(n+".lean")
        assert src.count("theorem statement : Statement :=")==1
        inspect(n,txt(n+".txt"))
        todo=re.findall(r"^import (OAI\.[\w.]+)$",src,re.M)
        cone=set()
        while todo:
            mod=todo.pop()
            if mod in cone: continue
            cone.add(mod)
            todo.extend(files[mod]["deps"])
        seen[n]=cone
        mods={x.removeprefix("replaying ") for x in txt("kernel-"+n+".txt").splitlines() if x}
        expected={n}
        if n==END[0]:
            expected.add(MAIN)
            expected.update(f[:-5].replace("/",".") for f in LOCAL)
        assert mods==expected,(mods,expected)
    assert list(map(len,seen.values()))==[1080,1015] and seen[END[1]]<seen[END[0]]
    assert {MAIN,CRIT}<=seen[END[0]]-seen[END[1]]
    c=doc("classical.json")
    assert c["source"]==sha(get(QEND+".lean"))
    assert txt(QEND+".lean").startswith("import ScaleErh\n")
    assert not re.search(r"\b(sorry(Ax)?|admit|axiom|unsafe|implemented_by)\b",txt(QEND+".lean"))
    assert txt("kernel-"+QEND+".txt").strip()=="replaying "+QEND
    inspect(QEND,txt(QEND+".txt"))
    print("Packet OK. 1081 builds, cones 1080/1015, exact December statement twice, classical RH, ten module replays recorded.")
    return files,built,restored
def original(src,files):
    root=src.resolve()
    assert get("oa-manifest.json")== (root/"lake-manifest.json").read_bytes()
    assert get("lean-toolchain")== (root/"lean-toolchain").read_bytes()
    for mod,x in files.items():
        p=root/raw(mod)
        assert p.resolve().is_relative_to(root)
        data=p.read_bytes()
        oid=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        assert oid==x["git"] and sha(data)==x["sha256"],mod
    print("All 1081 Git blobs and SHA-256 digests match.")
def build(src,order,dest):
    """Run inside a pinned Mathlib environment. Use a fresh directory on a local disk."""
    dest=dest.resolve()
    assert not dest.exists() and not dest.is_relative_to(BASE)
    assert not dest.is_relative_to(src.resolve())
    assert "LEAN_PATH" in os.environ
    paths=[str(Path(s).resolve()) for s in os.environ["LEAN_PATH"].split(os.pathsep) if s]
    assert paths and all(not (Path(s)/"OAI").exists() for s in paths)
    assert "5045d0056413266e57c625dcd7c365b10e377c52" in sp.check_output(["lean","--version"],text=True)
    lib=[Path(s) for s in paths if Path(s,"Mathlib.olean").is_file()]
    assert len(lib)==1
    assert (lib[0].parents[2]/"lake-manifest.json").read_bytes()==get("mathlib-manifest.json")
    assert sp.check_output(["git","rev-parse","HEAD"],cwd=lib[0].parents[2],text=True).strip()==ML
    dest.mkdir()
    env=dict(os.environ,LEAN_PATH=os.pathsep.join([str(dest)]+paths),LEAN_NUM_THREADS="1")
    for j,f in enumerate([raw(n) for n in order]+LOCAL+[n+".lean" for n in END+[QEND]],1):
        wd=src if f.startswith("OAI/") else BASE
        out=(dest/f).with_suffix(".olean")
        assert out.resolve().is_relative_to(dest)
        out.parent.mkdir(parents=True,exist_ok=True)
        s=sp.check_output(["lean","-j1","-DautoImplicit=false","-o",str(out),f],
                          cwd=wd,env=env,text=True,encoding="utf-8")
        assert out.is_file() and "sorryAx" not in s and "declaration uses" not in s
        if f[:-5] in END+[QEND]:
            inspect(f[:-5],s)
            print(s)
        if j%50==0: print(j,flush=True)
    # The two top-level modules define the same declaration. Never import both together.
    for mod in ([END[0],"ResearchProofs.Projects",MAIN],[END[1]],[QEND]):
        s=sp.check_output(["leanchecker","-v",*mod],cwd=BASE,env=env,text=True,encoding="utf-8")
        assert sorted(s.splitlines())==sorted(txt("kernel-"+mod[0]+".txt").splitlines())
        print(s)
    print("Rebuild and selected kernel replays OK.")
def validate(args):
    files,order,restored=packet()
    if args.sources: original(args.sources,files)
    if args.rebuild:
        build(args.sources,order,args.rebuild)
def main():
    global BASE
    import tempfile
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--archive",required=True,type=Path,help="local statements_only.tar.gz, kept outside this directory")
    arg.add_argument("--sources",type=Path,help="openai/math lean directory containing OAI")
    arg.add_argument("--rebuild",type=Path,help="new output directory outside this folder, requires --sources and a pinned Mathlib environment")
    args=arg.parse_args()
    if args.rebuild and (not args.sources or args.rebuild.resolve().is_relative_to(BASE)):
        arg.error("--rebuild requires --sources and a new directory outside the package")
    # Read a single regular member. Never extract any archive names on disk.
    with tarfile.open(args.archive,"r:gz") as t:
        members=[f for f in t if f.name.removeprefix("./")=="statements_only/ExtendedRiemannHypothesis.lean"]
        assert len(members)==1 and members[0].isfile() and members[0].size==452
        challenge=t.extractfile(members[0]).read()
        assert sha(challenge)==ARC
    print("The 452 bytes of the December challenge match the reference.")
    # Reconstitute the exact source used in the verification, only in a private temporary directory.
    original_base=BASE
    with tempfile.TemporaryDirectory(prefix="rh35-") as sandbox:
        temp=Path(sandbox).resolve()
        listed=set()
        manifest=txt("SHA256.tsv")
        for line in manifest.splitlines()[1:]:
            h,n,name=line.split("\t")
            assert name not in listed and Path(name).as_posix()==name
            dest=temp/name
            assert dest.resolve().is_relative_to(temp) and ".." not in Path(name).parts
            if name==LOCAL[-2]:
                assert sha(get(name+".tail"))=="83c49cae7ab1f55358fb2181627da6becafff7b4e9457bf2bac7b659c04cdb89"
                prefix,sep,rest=challenge.partition(b"theorem statement : Statement := sorry\n\n")
                assert sep and rest==b"end ExtendedRiemannHypothesis\n"
                block=prefix+get(name+".tail")
            else:
                block=get(name)
            assert sha(block)==h and len(block)==int(n), name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("xb") as f: f.write(block)
            listed.add(name)
        (temp/"SHA256.tsv").write_bytes(get("SHA256.tsv"))
        BASE=temp
        try:validate(args)
        finally:BASE=original_base
if __name__=="__main__":
    main()
