"""Nachrechnung zur Kugelgeometrie. Python 3.10 oder neuer, ohne weitere Pakete.
Eine eigenständige Rekonstruktion zur Matrix im Video, kein Quelltext der Autorin.
Aufruf: python kugeln.py 201
"""
from itertools import product, combinations, permutations
from collections import Counter, deque
from math import gcd, isqrt, prod
import sys

def B(a,b):
    return sum(i*j for i,j in zip(a[1:],b[1:]))-a[0]*b[0]

def mirror(x,r):
    a=B(x,r)
    return tuple(i-a*j for i,j in zip(x,r))

caps=[(1,)+s for s in product((1,-1),repeat=3) if prod(s)==1]
dual=[(1,)+tuple(-i for i in v[1:]) for v in caps]
roots=caps+dual
origins={tuple((a+b)//2 for a,b in zip(u,v))for u,v in combinations(caps,2)}

def check_seed():
    assert len(origins)==6
    for i,r in enumerate(roots):
        for j,s in enumerate(roots):
            expected=(1 if i==j else -1)if i//4==j//4 else(-2 if i%4==j%4 else 0)
            assert B(r,s)==2*expected
    for a,b in combinations(caps,2):
        assert sum((i-j)**2 for i,j in zip(a[1:],b[1:]))==8
    for x in origins:
        assert B(x,x)==0 and x[0]==1
        assert sum(B(x,r)==0 for r in caps)==2

def reduced(x):
    return x[0]>0 and B(x,x)==0 and gcd(*x)==1

def descend(x):
    assert reduced(x)
    while x[0]>1:
        s=(1,)+tuple(1 if i>=0 else -1 for i in x[1:])
        y=mirror(x,s)
        assert reduced(y) and 0<y[0]<x[0] and mirror(y,s)==x
        x=y
    assert x in origins

def orbit(h):
    seen=set(origins)
    queue=deque(seen)
    while queue:
        x=queue.popleft()
        for r in roots:
            a=B(x,r)
            if a>=0 or x[0]-a>h:continue
            y=tuple(i-a*j for i,j in zip(x,r))
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return seen

def enumerate_height(d):
    # Sortiere 0 <= a <= b <= c, dann füge alle Vorzeichen und Permutationen hinzu.
    sol=set()
    for a in range(d+1):
        for b in range(a,isqrt(d*d-a*a)+1):
            t=d*d-a*a-b*b
            c=isqrt(t)
            if c<b:break
            if c*c==t and gcd(a,b,c)==1:
                for x,y,z in set(permutations((a,b,c))):
                    for i,j,k in product((-1,1),repeat=3):
                        sol.add((d,x*i,y*j,z*k))
    return sol

def arithmetic(d):
    if d%2==0:return 0
    count=6*d
    m=d
    for p in range(3,d+1,2):
        if m%p==0:
            while m%p==0:m//=p
            count=count//p*(p-1 if p%4==1 else p+1)
        if m==1:break
    return count

def generations():
    seen=set(origins)
    front=seen.copy()
    for j in range(4):
        print('Spiegelschritt',j,'neue Punkte',len(front),'Höhen',dict(sorted(Counter(x[0]for x in front).items())))
        front={mirror(x,r)for x in front for r in roots}-seen
        seen.update(front)

def packing(level):
    total=set(caps)
    edges=set()
    def put(v,last,step):
        for a,b in combinations(v,2):
            assert B(a,a)==B(b,b)==2 and B(a,b)==-2
            x=tuple((u+w)//2 for u,w in zip(a,b))
            assert reduced(x)
            edges.add(x)
        if step==level:return
        for j in range(4):
            if last==j:continue
            nv=tuple(2*sum(col)-3*col[j] for col in zip(*v))
            assert nv[0]>v[j][0] and nv not in total
            total.add(nv)
            put(v[:j]+[nv]+v[j+1:],j,step+1)
    put(caps,-1,0)
    assert len(total)==2*3**level+2 and len(edges)==6*3**level
    print('Eine Packung, Tiefe',level,'Kugeln',len(total),'Berührungen',len(edges))
    return total,edges

if __name__=='__main__':
    if not __debug__:raise SystemExit('Bitte ohne -O starten.')
    h=int(sys.argv[1])if len(sys.argv)>1 else 201
    if not 1<=h<=501:raise SystemExit('Höhe 1 bis 501')
    check_seed()
    generations()
    for j in (0,1,2,6):packing(j)
    xyz=set()
    for d in range(1,h+1):
        s=enumerate_height(d)
        assert len(s)==arithmetic(d)
        xyz.update(s)
        if d%2 and d<=25:print('Nenner',d,'Punkte',len(s))
    assert orbit(h)==xyz
    for x in xyz:descend(x)
    print('Übereinstimmung bis Höhe',h,'für',len(xyz),'verschiedene Punkte.')
