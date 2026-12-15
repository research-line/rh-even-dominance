"""Finite formal-series tests for the two zeta factorizations.

Pairs (j,k) represent X**j Z**k. All arithmetic is over the integers.
"""
from fractions import Fraction


def mul(left, right, order):
    out = {}
    for (a,b),c in left.items():
        for (u,v),d in right.items():
            i, k = a+u, b+v
            if i+k <= order:
                out[i,k] = out.get((i,k),0) + c*d
    return {pair:c for pair,c in out.items() if c}


def binomial(j,k,power,order):
    """Truncated (1-X**j Z**k)**power, including negative powers."""
    count = order//(j+k)
    out = {(0,0):1}
    c = 1
    for m in range(1,count+1):
        a = -c*(power-m+1)
        assert a % m == 0
        c = a//m
        if not c:
            break
        out[j*m,k*m] = c
    return out


def check(J, order):
    unit = {(0,0):1}
    # R(X,Z) from the local polynomial, independently of the
    # derivative and the Taylor coefficients in the manuscript.
    poly = dict(unit)
    for k in range(1,J):
        poly[0,k], poly[1,k] = 1,-1
    local = mul(poly,binomial(0,1,1,order),order)
    local = mul(local,binomial(0,J,-1,order),order)
    local = mul(local,binomial(1,1,-1,order),order)
    assert all((i and k) or i+k == 0 for i,k in local)
    # Reconstruct the factor of D_b by a direct, independent
    # expression with its tail beginning at the J-th power.
    direct = mul({(0,J):-1,(1,J):1},binomial(1,1,-1,order),order)
    direct[0,0] = 1
    assert direct == mul(local,binomial(0,J,1,order),order)
    # Recover the cyclotomic exponents E[j,k] up to total degree order.
    cur = dict(local)
    E = {}
    for degree in range(2,order+1):
        for j in range(1,degree):
            k = degree-j
            c = cur.get((j,k),0)
            if c:
                E[j,k] = c
                cur = mul(cur,binomial(j,k,c,order),order)
    assert cur == unit
    for k in range(1,order):
        assert E.get((1,k),0) == ((k % J == 0) - (k>1 and k % J == 1))
    # In the strip from Theorem C all terms of Z-degree below 2J
    # have a particularly short factorization.
    low = {(k+1,J+k):1 for k in range(J)}
    low.update({(k,J+k):-1 for k in range(1,J)})
    assert {pair:c for pair,c in E.items() if pair[1]<2*J} == low
    cases = 0
    for den in range(1,35):
        for num in range(1,den+1):
            alpha = Fraction(num,den)
            if alpha.denominator != den:
                continue
            cases += 1
            L = [(1-k*alpha)/(J+k) for k in range(J+1)]
            for k in range(J):
                u = (1-(k+1)*alpha)/(J+k)
                if u>0:
                    assert L[k]>u>L[k+1]
                assert (u>Fraction(1,2*J)) == (alpha<Fraction(J-k,2*J*(k+1)))
    print(J,order,len(E),max(map(abs,E.values())),cases)


if __name__ == "__main__":
    print("J total_degree nonzero_exponents maximum_absolute_exponent rational_parameters")
    for J in range(2,13):
        check(J,40)
