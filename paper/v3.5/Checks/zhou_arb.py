"""Audit of the brackets on pp. 4-6 of X. Zhou, Zenodo 11239860.
The interval contains the complete segment between each pair of endpoints.
Only the direct zeta function is used for the nonvanishing test.
"""
from flint import acb, arb, ctx
import flint
def run(bits):
    ctx.prec=bits
    t=2*arb.pi()/arb(2).log()
    print("python-flint",flint.__version__,"bits",bits,"height",t.str(43))
    e=arb("0.999999999999999999999999999999999999")
    a=arb("9.06472028365438761925536589143333535")
    b=arb("9.06472028365438761925536589143333135")
    for sign in (-1,1):
        radius=arb(1)/10**12
        z=acb(arb(1,radius),arb(sign*t,radius))
        assert z.contains(acb(e,sign*a)) and z.contains(acb(e,sign*b))
        v=z.zeta()
        print("input",z.str(30),"zeta",v.str(30),"abs",abs(v).str(28))
        assert abs(v)>arb(1)/2
if __name__=="__main__":
    for d in (192,384): run(d)
