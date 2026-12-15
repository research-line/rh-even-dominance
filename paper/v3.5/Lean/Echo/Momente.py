"""Mittel der Quadrate der neu eingesetzten Koordinate im Descartes-Baum.
Eigenständige Gegenrechnung zum Größenvergleich mit φ⁴, Python 3.10+.
Gezählt werden reduzierte Wörter, mit Vielfachheiten. Kein Zufall, keine Pakete.
"""
from fractions import Fraction as Q
from itertools import permutations
from math import sqrt, log, prod

def invariant(v):
    return 2*sum(x*x for x in v)-sum(v)**2

def next_step(v,j):
    b=list(v)
    b[j]=2*sum(v)-3*v[j]
    return tuple(b)

def matrix(A,x):
    return tuple(Q(sum(i*j for i,j in zip(row,x)),6) for row in A)

B=((22,48,-32,16),(14,34,-24,12),(9,24,-18,9),(0,0,0,6))

def det(A):
    return sum((-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p))) *
               prod(A[i][p[i]] for i in range(len(p))) for p in permutations(range(len(A))))

def characteristic():
    # Gleichheit von Polynomen vom Grad höchstens 4 an fünf verschiedenen Argumenten.
    for x in [-2,-1,0,1,2]:
        A=[[Q(int(i==j)*x)-Q(t,6) for j,t in enumerate(row)] for i,row in enumerate(B)]
        assert det(A)==Q((x-1)*(3*x+1)*(3*x*x-20*x+1),9)

def start(v):
    s=sum(v)
    return (s*s, Q(s*s,4), Q(sum(j*j for j in v),4), invariant(v))

def verify(v,nmax=10):
    print('Start',v,'K =',invariant(v))
    m=start(v)
    vals2=[m[2]]
    layer=[(v,-1)]
    for n in range(1,nmax+1):
        m=matrix(B,m)
        layer=[(next_step(w,j),j) for w,last in layer for j in range(4) if j!=last]
        assert len(layer)==4*3**(n-1)
        vals=[0,0,0,0]
        for w,j in layer:
            s=sum(w)
            a=w[j]
            k=invariant(w)
            assert k==m[3]
            vals[0]+=s*s
            vals[1]+=s*a
            vals[2]+=a*a
            vals[3]+=k
        assert tuple(Q(x,len(layer)) for x in vals)==m
        vals2.append(m[2])
        if n>=2:assert 3*vals2[n]==20*vals2[n-1]-vals2[n-2]-m[3]
        if n<=7 and m[3]==0:
            assert m[2]*len(layer)/(4*vals2[0])==[1,17,339,6729,133563,2651073,52620771,1044462201][n]
        print(n,len(layer),'Mittel von a²',m[2])
    for n in range(nmax+1,61):
        old=m[2]
        m=matrix(B,m)
        vals2.append(m[2])
        assert 3*vals2[n]==20*vals2[n-1]-vals2[n-2]-m[3]
    print('Quotient bei 60',format(float(m[2]/old),'.12f'))
    assert abs(float(m[2]/old)-(10+sqrt(97))/3)<1e-12

if __name__=="__main__":
    if not __debug__:raise SystemExit('Bitte ohne -O starten.')
    characteristic()
    for v in [(1,1,1,1),(-1,2,2,3),(-6,11,14,15)]:
        verify(v)
    phi=(1+sqrt(5))/2
    r=(10+sqrt(97))/3
    print('Wachstum',r,'φ⁴',phi**4,'log_φ',log(r,phi),'Abstand in Prozent',100*(1-r/phi**4))
