"""Bounds in D. Liu, arXiv:2404.06306v3, PDF pp. 9-11, 14-15.
Python 3 + python-flint. Decimal inputs parsed from strings.
The proof of strict ordering uses interval comparisons, not displayed digits.
"""
import flint
from flint import arb,ctx
def test(bits):
    ctx.prec=bits
    pi=arb.pi()
    slope=1+arb.const_euler()/2-(4*pi).log()/2
    def psi(z):
        s=(1+(1+4*z).sqrt())/2
        return (z*(-s/2*pi.log()).exp()*(s/2).gamma()*s.zeta()).log()
    z=arb(1)/10**10
    p=psi(z)
    m=psi(-z)
    lower=2*(slope*z-p)/z**2
    upper=-(p+m)/z**2
    upper2=-2*(slope*z+m)/z**2
    x=arb(5025)/1000000
    cor=slope/x**2-(psi(x)-psi(-x))/(2*x**3)
    print("python-flint",flint.__version__,"bits",bits)
    for k,v in [("lower_4.26",lower),("upper_4.22",upper),("upper_4.23",upper2),("U-L",upper-lower),("U2-U",upper2-upper),("rhs_5.15",cor)]:
        print(k,v.str(32))
    assert 0<lower<upper<upper2
    assert cor<0
    assert (2*upper-lower-upper2).contains(0)
    return (lower,upper,upper2,upper-lower,cor)
if __name__=="__main__":
    a=test(256)
    b=test(512)
    assert all(v.overlaps(w)for v,w in zip(a,b))
