"""A rational interval test for a 2025 circle identity.

Sources: https://zenodo.org/records/16905837 p.7 and
https://zenodo.org/records/16910053 pp.11-16. No third-party code.
Run with standard Python 3.10 or later.
"""
from fractions import Fraction as F
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING

def atan_bounds(x, n):
    """For even n, alternate starting with a positive term."""
    assert 0 < x < 1 and n % 2 == 0
    s = sum((-1)**k*x**(2*k+1)/(2*k+1) for k in range(n))
    return s, s+x**(2*n+1)/(2*n+1)

def log_bounds(q, n):
    x = (q-1)/(q+1)
    assert 0 < x < 1
    s = 2*sum(x**(2*k+1)/(2*k+1) for k in range(n))
    return s, s+2*x**(2*n+1)/((2*n+1)*(1-x*x))

def bound(n):
    a,b = atan_bounds(F(1,5), n)
    c,d = atan_bounds(F(1,239), n)
    # Machin's identity follows from tan(4 atan(1/5)) = 120/119.
    low,high = 16*a-4*d,16*b-4*c
    e,f = log_bounds(F(2), n)
    g,h = log_bounds(F(13,8), n)
    r = F(52378158,42764081)
    return low-r*(3*f+h),high-r*(3*e+g)

def outward(q,mode):
    with localcontext() as ctx:
        ctx.prec,ctx.rounding=18,mode
        return D(q.numerator)/D(q.denominator)

if __name__ == "__main__":
    print("pi - (52378158/42764081) log(13)")
    for n in [32,64,100]:
        x,y = bound(n)
        assert x<y and (x>0 or y<0)
        print(n,outward(x,ROUND_FLOOR),outward(y,ROUND_CEILING))
