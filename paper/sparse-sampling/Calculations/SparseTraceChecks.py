"""Two independent evaluations of a normalized prime-power trace.

Python >=3.10, python-flint 0.9.0. No external files.
The manuscript supplies absolute analytic truncation bounds. All assertions
involving the finite sums below use balls; printed plot coordinates are
rounded decimals, not directed interval endpoints.
"""
from math import isqrt
from flint import acb, arb, ctx

N, K, L = 400000, 192, 24
ctx.prec = 280
pi = arb.pi()
d = 2*pi/L
half = arb(1)/2

def primes(u):
    v = bytearray(b'\x01')*(u+1)
    for k in range(2, isqrt(u)+1):
        if v[k]:
            v[k*k::k] = b'\x00'*((u-k*k)//k+1)
    return (p for p in range(2,u+1) if v[p])

def character(x):
    sn, cs = x.sin_cos()
    return acb(cs, sn)

def kernel(x):
    # H(1/2+ix)
    t = x/8
    return (-(t.cosh()+t.sinh()/t)).exp() if not t.is_zero() else arb(-2).exp()

def analytic_estimates():
    a, b = arb('6.25'), arb('8.2')
    assert arb('1.5').cos() > arb('0.07')
    assert (arb('0.07')*(-1)).exp()*(128*pi/arb('0.07')).sqrt()/(2*pi)<20
    h = arb(23)/2
    tail = 20*(12*b).exp()*arb(N)**(-h)*(arb(N).log()+1/h)/h
    assert tail < arb('5e-21')
    alias = 40*(-12*(L-b)).exp()/(1-arb(-288).exp())
    q0 = K*d/8
    assert q0.cosh()>267 and (q0+d/8).cosh()-q0.cosh()>arb(2).log()
    quadrature = 4*arb(-267).exp()/L
    sampling = 2*arb(N).sqrt()*arb(N).log()*(alias+quadrature)
    assert sampling < arb('1e-75')
    assert (arb(9)/8).cos()>arb('0.4')
    r = arb('0.4')/128
    assert (20*(pi/r).sqrt()+10/r)/(2*pi)<1000
    rest = 1000*(-9*a).exp()
    assert rest < arb('4e-22')
    assert (arb(1)/16).cos()>arb('0.99')
    zeros = (b/2).exp()*(1+49**2)*(-arb('0.99')*(arb(49)/8).cosh()).exp()
    assert zeros < arb('1e-93')
    print('prime-power tail majorant', tail.str(12))
    print('periodization and Fourier majorant', sampling.str(12))
    print('left contour majorant', rest.str(12))
    print('remaining zeros majorant', zeros.str(12))


def main():
    pools = [[acb(0) for _ in range(K+1)] for j in range(2)]
    count = [0,0]
    for p in primes(N):
        n = p
        lp = arb(p).log()
        while n<=N:
            kind = int(n!=p)
            count[kind] += 1
            base = character(-d*arb(n).log())
            term = acb(lp/arb(n).sqrt())
            line = pools[kind]
            for k in range(K+1):
                line[k] += term
                term *= base
            n *= p
    weights = [kernel(d*k)*(2 if k else 1)/L for k in range(K+1)]
    H1 = (-((half/8).cos()+(half/8).sinc())).exp()
    zeros = [acb.zeta_zero(k) for k in range(1,11)]
    assert all(z.real==half for z in zeros)
    assert zeros[-1].imag>49
    amplitudes = [2*kernel(z.imag) for z in zeros[:-1]]
    assert count == [33860,174]
    print('primes, higher prime powers',*count)
    print('first amplitude',amplitudes[0].str(30))
    print('second amplitude',amplitudes[1].str(30))
    print('square bias for degree-one primes',(-kernel(arb(0))/2).str(30))
    print('m v degree_one prime_powers first_zero oscillatory_plus_trivial')
    max_discrepancy, max_radius = arb(0), arb(0)
    # Choose the grid c=1/4, tau=0 of the paper.
    for m in range(120,169):
        v = arb(m)/(4*arb(m).log())
        assert arb(625)/100<v and v<arb(82)/10
        base = character(d*v)
        power = acb(1)
        vals = [arb(0),arb(0)]
        for k,w in enumerate(weights):
            for j in range(2):
                vals[j] += (pools[j][k]*power).real*w
            power *= base
        prime = vals[0]-H1*(v/2).exp()
        whole = prime+vals[1]
        parts = [-amp*(z.imag*v).cos() for amp,z in zip(amplitudes,zeros)]
        trivial = arb(0)
        for j in range(1,5):
            arg = arb(2*j)+half
            h = (-((arg/8).cos()+(arg/8).sinc())).exp()
            trivial -= h*(-arg*v).exp()
        target = sum(parts,trivial)
        diff = abs(whole-target)
        assert diff<arb('2e-26') and whole.rad()<arb('1e-50')
        if diff.upper()>max_discrepancy:
            max_discrepancy = diff.upper()
        if whole.rad()>max_radius:
            max_radius = whole.rad()
        print(m,*[x.mid().str(17,radius=False) for x in (v,prime,whole,parts[0],target)])
    print('maximum of upper endpoints, rounded', max_discrepancy.str(9))
    print('maximum ball radius',max_radius.str(8))

if __name__=='__main__':
    analytic_estimates()
    main()
