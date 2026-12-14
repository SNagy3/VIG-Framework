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

def replicate_branch(name,u,delta,digits=60):
    """High-precision adaptive integration with separate definitions.
    Root seeds select the branch; no double-precision integrands imported.
    """
    ref=critical(name,float(u))
    with mp.workdps(digits):
        p=mp.mpf(str(u));d=mp.mpf(str(delta));A,R=metric(name,p)
        W=lambda x:-A(x)*R(x)**4
        if name=="simpson_visser" and p>=mp.mpf("1.5"):star=mp.mpf(0)
        else:
            z=mp.mpf(str(ref["r_star"]));star=mp.findroot(lambda x:mp.diff(W,x),(z*.999,z*1.001))
        z=mp.mpf(str(ref["r_outer"]));hi=mp.findroot(A,(z*.999,z*1.001))
        c=mp.sqrt(W(star))*(1-d)
        a,b=star,hi
        for _ in range(4*digits):
            x=(a+b)/2
            if W(x)>c*c:a=x
            else:b=x
        turn=(a+b)/2;span=hi-turn;wt=W(turn);wp=mp.diff(W,turn)
        def integrand(s,volume):
            dx=span*s*s;r=turn+dx
            if s==0:
                common=2*span*R(turn)**4/mp.sqrt(-wp*span)
                return common*4*mp.pi if volume else common/c
            q=-wp*dx if dx<mp.mpf(10)**(-digits//3) else wt-W(r)
            sq=mp.sqrt(q);common=2*span*s*R(r)**4/sq
            return common*4*mp.pi if volume else common/(sq+c)
        v=mp.quad(lambda s:integrand(s,False),[0,mp.mpf(".01"),mp.mpf(".1"),mp.mpf(".5"),1])
        V=mp.quad(lambda s:integrand(s,True),[0,mp.mpf(".01"),mp.mpf(".1"),mp.mpf(".5"),1])
        return dict(model=name,u=float(u),delta=float(delta),digits=digits,v=float(v),V=float(V))
