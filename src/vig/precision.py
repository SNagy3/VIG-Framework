"""Separate mpmath metric definitions and high precision roots/integrals."""
import mpmath as mp
from .geometry import critical
def metric(name,u):
    if u==0 or name=="schwarzschild":return lambda r:1-2/r,lambda r:r
    if name=="hayward":return lambda r:1-2*r*r/(r**3+2*u*u),lambda r:r
    if name=="bardeen":return lambda r:1-2*r*r/(r*r+u*u)**mp.mpf("1.5"),lambda r:r
    if name=="dymnikova":return lambda r:1+2*mp.expm1(-r**3/(2*u*u))/r,lambda r:r
    if name=="simpson_visser":return lambda r:1-2/mp.sqrt(r*r+u*u),lambda r:mp.sqrt(r*r+u*u)
    if name=="reissner_nordstrom":return lambda r:1-2/r+u*u/r**2,lambda r:r
    raise ValueError("no independent definition")
def replicate(name,u,digits=70):
    ref=critical(name,float(u))
    with mp.workdps(digits):
        p=mp.mpf(str(u));A,R=metric(name,p);W=lambda r:-A(r)*R(r)**4
        if name=="simpson_visser" and p>=mp.mpf("1.5"):x=mp.mpf(0)
        else:
            z=mp.mpf(str(ref["r_star"]));x=mp.findroot(lambda r:mp.diff(W,r),(z*.999,z*1.001))
        k=mp.sqrt(W(x)*16/27)
        return dict(model=name,u=float(u),digits=digits,C_norm=mp.nstr(k,40),
            r_star=mp.nstr(x,40),delta_C=abs(float(k)-ref["C_norm"]))
