"""Independent coefficient checks for the truncated power map and square bias.

Uses only the Python standard library. All comparisons are exact.
Convolution is computed over every divisor. Separate local formulas and
support criteria are then evaluated by trial division with a prime sieve.
"""
import itertools as it
import math
from fractions import Fraction


def make_factors(n):
    factors = [[] for _ in range(n+1)]
    for p in range(2, n+1):
        if not factors[p]:
            for m in range(p, n+1, p):
                k, e = m, 0
                while k % p == 0:
                    k //= p
                    e += 1
                factors[m].append((p, e))
    return factors


def compare_coefficients(n=200000):
    f = make_factors(n)
    mu = [0]+[(-1)**len(row) if all(e == 1 for p, e in row) else 0
              for row in f[1:]]
    print("N J sigma support signed_sum max_abs")
    for j in (2, 3, 4):
        # Direct truncated power map by eliminating full powers in
        # successive levels of the exponent, using the list of primes.
        r = list(range(n+1))
        for p in range(2, n+1):
            if mu[p] != -1 or len(f[p]) != 1:
                continue
            d = p**j
            while d <= n:
                for m in range(d,n+1,d):
                    r[m] //= p
                d *= p
        for alpha in (1, 2):
            base = [x**alpha for x in r]
            h = [0]*(n+1)
            for d in range(1,n+1):
                if not mu[d]:
                    continue
                sign = mu[d] * d**alpha
                for m in range(1, n//d+1):
                    h[d*m] += sign*base[m]
            supported = 0
            for m in range(1,n+1):
                assert bool(h[m]) == all(e>=j for p, e in f[m])
                assert h[m] == math.prod(0 if e<j else
                    -(p**alpha-1)*p**((j-1)*alpha) for p,e in f[m])
                supported += int(h[m] != 0)
            print(n,j,alpha,supported,sum(h),max(map(abs,h)))
            for p in (2,3,7,53):
                x = Fraction(1, p**(alpha+2))
                z = p**alpha * x
                # A finite prefix followed by an exact geometric tail.
                assert p**(j-1) <= n
                direct = sum(base[p**i]*x**i for i in range(j))
                direct += p**((j-1)*alpha)*x**j/(1-x)
                S = sum(z**i for i in range(j))
                assert direct == (1+(1-Fraction(1,p**alpha))*(S-1))/(1-x)
                assert direct*(1-z) == (1-z**j)*(1+x*z**(j-1)/((1-x)*S))


def compare_square_bias():
    print("group degree order pairs fixed_under_swap nu")
    for n in range(2,8):
        for name, grp in (("cyclic", [tuple((i+r)%n for i in range(n)) for r in range(n)]),
                          ("dihedral", sorted({tuple((a*i+r)%n for i in range(n))
                            for a in (-1,1) for r in range(n)})),
                          ("symmetric", list(it.permutations(range(n))))):
            orbits = {min((g[i],g[j]) for g in grp) for i in range(n) for j in range(n)}
            fixed = sum(min((g[j],g[i]) for g in grp)==(i,j) for i,j in orbits)
            nu = Fraction(sum(g[g[i]]==i for i in range(n) for g in grp),len(grp))
            assert fixed == nu
            print(name,n,len(grp),len(orbits),fixed,nu)


if __name__ == "__main__":
    compare_coefficients()
    compare_square_bias()
