"""Exact integer Bernstein certificate for the three-mode shift comparison.
Python 3.10+ standard library. Run without -O. No input files or floats.
"""
from math import comb as C, factorial as f
if not __debug__:
    raise RuntimeError("Enable assertions")
m=40
D=60*f(2*m+1)
# A coefficient is u+v*sqrt(2). Matrix polynomials are scaled by D.
def mul(a,b):
    return a[0]*b[0]+2*a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def neg(a):
    u,v=a
    if u<0:
        return v<=0 or u*u>2*v*v
    return v<0 and u*u<2*v*v
def plus(P,Q):
    assert len(P)==len(Q)
    return [(u+x,v+y) for (u,v),(x,y) in zip(P,Q)]
def smul(P,u=1,v=0,t=1):
    out=[]
    for c in P:
        x,y=mul(c,(u,v))
        assert x%t==0 and y%t==0
        out.append((x//t,y//t))
    return out
def product(P,Q):
    a=[(0,0)]*(len(P)+len(Q)-1)
    for i,c in enumerate(P):
        for j,d in enumerate(Q):
            u,v=mul(c,d)
            x,y=a[i+j]
            a[i+j]=x+u,y+v
    return a
def total(*args):
    out=args[0]
    for q in args[1:]:
        out=plus(out,q)
    return out
def series(j,h):
    return [((-1)**i*j**(2*i+h)*(D//f(2*i+h)),0) for i in range(m+1)]
o,c,d,e=[series(j,0) for j in range(4)]
x,y,z=[series(j,1) for j in range(1,4)]
A=total(o,smul(c,-1),x)
B=total(c,smul(d,-1),x,smul(y,1,0,2))
G=total(d,smul(e,-1),smul(y,1,0,2),smul(z,1,0,3))
U=total(smul(x,0,-1),smul(y,2,0,3),smul(x,-4,0,3))
V=total(smul(y,0,1,2),smul(x,3,0,4),smul(z,-1,0,4))
W=total(smul(y,-4,0,3),smul(x,2,0,3),smul(z,4,0,5),smul(y,-6,0,5))
def triple(p,q,r):
    return product(p,product(q,r))
def bern(P,a,b):
    n=len(P)-1
    def column(k):
        q=[(b-a)**i*sum(C(j,i)*a**(j-i)*P[j][k] for j in range(i,n+1))
           *f(i)*f(n-i) for i in range(n+1)]
        return [sum(C(r,i)*q[i] for i in range(r+1)) for r in range(n+1)]
    # Each entry is n! times the Bernstein coefficient.
    return list(zip(column(0),column(1)))
def test(P,scale,a,b,label,power):
    t=bern(P,a,b)
    s=f(len(P)-1)*scale
    assert all(neg((x*10**power+s,y*10**power)) for x,y in t)
    print(label,a,b,len(t),"all < -10^-"+str(power))

# Shift by q^2(40-q)/150000 before the determinant test.
def shift(P):
    u=P[:]
    assert D%150000==0
    u[2]=(u[2][0]+40*D//150000,u[2][1])
    u[3]=(u[3][0]-D//150000,u[3][1])
    return u
a,b,g=map(shift,(A,B,G))
det=total(triple(a,b,g),smul(triple(U,V,W),2),smul(triple(a,W,W),-1),
          smul(triple(b,V,V),-1),smul(triple(g,U,U),-1))
assert det[:3]==[(0,0)]*3
assert len(det)==121
test(det[3:],D**3,0,15,"shifted determinant/q^3",4)
test(g,D,15,20,"shifted last diagonal",1)
test(det[3:],D**3,20,37,"shifted determinant/q^3",8)
# Taylor error, including determinant telescoping majorant.
assert 11000*3**82*40**41*10**13 < f(82)
assert 11000*3**82*40**38*10**18 < f(82)
print("PASS: exact zero coefficients 0,1,2. Scaled error bounds < 10^-13 and 10^-18.")
