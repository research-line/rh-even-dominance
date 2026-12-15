"""Sign certificate for F = AB - P(C+D) on the real axis sigma>1.
All input is rational. Run with python -B Gauge.py, python-flint 0.9.0.
No data files are needed. Do not disable assertions.
"""
import flint
from flint import fmpz, arb, arb_series, ctx
from fractions import Fraction as Q
from functools import lru_cache

if not __debug__:
    raise RuntimeError('Assertions must be enabled')
ctx.cap = 4
K = 80
def value(q):
    return arb(q.numerator)/q.denominator
mob = [(k,int(fmpz(k).moebius_mu())) for k in range(1, K+1)]
assert mob[:5] == [(1,1),(2,-1),(3,-1),(4,0),(5,-1)]

@lru_cache(None)
def jets(q):
    P = B = E = A = H = I = arb(0)
    for k,m in mob:
        if not m:
            continue
        L = arb_series([value(k*q),1]).zeta().log()
        P += m*L[0]/k
        B -= m*L[1]
        E += m*k*2*L[2]
        if k != 1:
            A += m*L[1]
            H -= m*k*2*L[2]
            I += m*k*k*6*L[3]
    # |L^(j)(k*sigma)| <= 2^(3-k), j=0,1,2,3 for k>=81.
    # sum_{k>K} k^2*2^(3-k) = 8*(K*K+4*K+6)*2^(-K).
    z = arb(0,arb(8*(K*K+4*K+6))/2**K)
    r = tuple(a+z for a in (P,B,E,A,H,I))
    assert all(a > 0 for a in r)
    return r

def exact(q):
    P,B,E,A,H,I = jets(q)
    return A*B-P*H, P*I-A*E

def cover(x,y,mode,depth=0):
    assert x < y and depth<42
    P,B,E,A,H,I=jets(x)
    p,b,e,a,h,i=jets(y)
    # P,B,E,A,H,I are positive decreasing sums.
    slack={'+':a*b-P*H,'-':p*h-A*B,'d':a*e-P*I}[mode]
    if slack > 0:
        leaves.append((mode,x,y,slack))
    else:
        z=(x+y)/2
        cover(x,z,mode,depth+1)
        cover(z,y,mode,depth+1)

for bits in (128,224):
    ctx.prec=bits
    jets.cache_clear()
    print('flint',flint.__version__,'bits',bits)
    X,Y=Q(1001,1000),Q(3)
    P,B,*_=jets(Y)
    assert B/P < 2*arb(2).log()
    assert exact(X)[0]>0 and exact(Y)[0]<0
    lo,hi = X,Y
    for _ in range(38):
        q=(lo+hi)/2
        F,der=exact(q)
        if F>0:
            lo=q
        else:
            assert F<0
            hi=q
    print('root bracket',lo,hi,value(lo).str(14),value(hi).str(14),flush=True)
    left,right=Q(119,100),Q(122,100)
    lo,hi=Q(120686126624,10**11),Q(120686126626,10**11)
    assert left < lo < hi < right
    assert exact(lo)[0] > 0 and exact(hi)[0] < 0
    print('left/right',left,right,flush=True)
    leaves=[]
    for a,b,mode in ((X,left,'+'),(left,right,'d'),(right,Y,'-')):
        pos=len(leaves)
        cover(a,b,mode)
        part=leaves[pos:]
        assert part[0][1]==a and part[-1][2]==b
        assert all(m[2]==n[1] for m,n in zip(part,part[1:]))
        assert len(part)=={'+':11,'d':1,'-':28}[mode]
        if bits==128:
            for k,lb,ub,margin in part:
                print(k,lb,ub,margin.lower().str(8))
        print(mode,len(part),min(v[3].lower() for v in part).str(8),flush=True)
    print('F(1.20686126624), F(1.20686126626)',exact(lo)[0].str(8),exact(hi)[0].str(8))
    print('B/P(3)',(B/P).str(22))
