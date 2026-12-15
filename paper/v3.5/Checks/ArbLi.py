"""Independent local checks for RH I, III and V. Needs python-flint 0.9.0.
Run with python -B ArbLi.py. No external files or floating-point inputs.
With n*z^n denoting n times coefficient extraction, D_n(f) =
n [z^n] f(1+z/(1-z)) = n [t^n] (1+t)^(n-1) f(1+t).
"""
import math
import flint
from flint import arb, arb_series as series, ctx
if not __debug__:
    raise RuntimeError('Assertions must be enabled')
print('python-flint', flint.__version__)
for bits in (512, 1024):
    ctx.prec = bits
    N = 156
    ctx.cap = N + 2
    z = series([0, 1])
    s = 1 + z
    # z zeta(1+z) = 1 + z (zeta(1+z)-1/z)
    L = (1 + z*s.zeta(deflate=True)).log()
    assert abs(L[1]-arb.const_euler()) < arb('1e-80')
    A = (1 + s/2).lgamma() - s*arb.pi().log()/2
    def coeff(f, j):
        return j*sum(math.comb(j-1,k-1)*f[k] for k in range(1,j+1))
    li = [None] + [coeff(L,j) for j in range(1,N+1)]
    # Second evaluation in the Möbius coordinate, including series composition.
    Q = z/(1-z)
    W = (1+Q*(1+Q).zeta(deflate=True)).log()
    assert all(li[j].overlaps(j*W[j]) and abs(li[j]-j*W[j]) < arb('1e-39') for j in range(1,N+1))
    assert all(li[j] > 0 for j in range(1,156)) and li[156] < 0
    assert all(coeff(A,j) < 0 for j in range(1,8)) and coeff(A,8)>0
    assert arb(-21703)/10**6 < li[156] < arb(-21701)/10**6
    assert arb(21828)/100 < li[156]+coeff(A,156) < arb(21829)/100
    assert arb(-35574)/100000 < coeff(A,7) < arb(-35572)/100000
    assert arb(2089)/100000 < coeff(A,8) < arb(2091)/100000
    print('bits', bits, 'positive finite parts 1..155, sign change at 156')
    for n in (1,2,7,8,24,35,155,156):
        print('n',n,'finite',li[n].str(30),'arch',coeff(A,n).str(30),'full',(li[n]+coeff(A,n)).str(30))
    ctx.cap = 5
    u = series([arb(1)/2,1])
    # xi(u)=Gamma(1+u/2)*pi^(-u/2)*(u-1)*zeta(u)
    X = (1+u/2).gamma()*(-u*arb.pi().log()/2).exp()*(u-1)*u.zeta()
    assert X[0] > 0 and X[1].contains(0) and X[3].contains(0)
    B = 1/(2*X[0])
    c = X.log()[2]
    endpoint = B*(arb(18)/40000).exp()
    assert endpoint < arb(10063)/10000 and c > 0
    assert arb(1005791795350)/10**12 < B < arb(1005791795351)/10**12
    assert arb(231049931154)/10**13 < c < arb(231049931155)/10**13
    assert arb(1006244503509)/10**12 < endpoint < arb(1006244503510)/10**12
    print('B',B.str(32),'c',c.str(32),'B*exp(0.0018/4)',endpoint.str(32))
