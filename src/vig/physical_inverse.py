"""Conditional NEC inverse bounds and local strict-NEC equivalence.
Areal gauge, M=1. No claim of a globally admissible spacetime."""
import math
import numpy as np
import sympy as sp
from functools import lru_cache
from scipy.integrate import quad
from scipy.optimize import brentq
from .inverse import matrix,reconstruct
def radius_bounds(I,rh,Dmin,Dmax=1.):
    """I=int J dw, Dmin<=D<=Dmax; NEC implies D<=D_h.
    Return allowed areal radii (not a unique solution)."""
    I=np.asarray(I,float)
    if rh<=0 or not 0<Dmin<=Dmax or np.any(I<0):raise ValueError("domain")
    lo=np.maximum(0,rh**5-5*I/Dmin)**.2
    hi=rh**5-5*I/Dmax
    if np.any(hi<=0):raise ValueError("incompatible cumulative measure")
    return lo,hi**.2
def conditional_branch(edges,volume,known_contribution,lam=0.):
    """Subtract known completed path contributions; invert residual
    on a shifted physical w grid whose first edge is zero."""
    return reconstruct(edges,np.asarray(volume)-np.asarray(known_contribution),lam,True)
def density_error_bound(eta,h,L,wmax):
    """Forward difference of cumulative inverse, Lipschitz J with bound L.
    Cumulative error <=2 sqrt(wmax) eta/pi, derivative truncation <=Lh/2."""
    if min(eta,L,wmax)<0 or h<=0:raise ValueError("domain")
    return 4*math.sqrt(wmax)*eta/(math.pi*h)+L*h/2
Q=.6
RH=1+math.sqrt(1-Q*Q)
RS=(3+math.sqrt(9-8*Q*Q))/4
LO,HI=1.45,1.65
def W(r):return 2*r**3-r**4-Q*Q*r*r
@lru_cache(None)
def expressions(e):
    r=sp.symbols("r",positive=True)
    t=(r-sp.Rational(145,100))/sp.Rational(20,100)
    phi=r+sp.Float(e)*256*t**4*(1-t)**4
    w=2*phi**3-phi**4-sp.Rational(36,100)*phi**2
    A=-w/r**4
    D=sp.exp(sp.Rational(1,100)*(phi-RH))*sp.diff(phi,r)*(phi/r)**4
    ap=sp.diff(A,r);app=sp.diff(ap,r);dlog=sp.diff(D,r)/D
    F=A/D**2;Gt=(F-1)/r**2+sp.diff(F,r)/r
    Gr=(F-1)/r**2+ap/(r*D**2)
    Gth=(app/2+ap/r-(ap/2+A/r)*dlog)/D**2
    return sp.lambdify(r,(A,D,Gt-Gr,Gth-Gr,r*(1-F)/2),"numpy")
def local_audit(e):
    r=np.linspace(LO,HI,1001)
    A,D,rad,tan,m=expressions(e)(r)
    _,_,_,_,m0=expressions(0.)(r)
    return dict(e=e,min_radial=float(np.min(rad)),min_tangential=float(np.min(tan)),max_mass_difference=float(np.max(abs(m-m0))),min_D=float(np.min(D)),max_A=float(np.max(A)))
def phi(r,e):
    t=np.clip((r-LO)/(HI-LO),0,1)
    return r+e*256*t**4*(1-t)**4
def dphi(r,e):
    t=np.clip((r-LO)/(HI-LO),0,1)
    return 1+e*1024*t**3*(1-t)**3*(1-2*t)/(HI-LO)
def curve(z,e):
    rt=brentq(lambda r:W(phi(r,e))-z,RS,RH)
    span=RH-rt;c=math.sqrt(z);p0=phi(rt,e)
    def f(s,time):
        r=rt+span*s*s;p=phi(r,e)
        # factor W(p0)-W(p) in p-p0
        gap=(p-p0)*(p**3+p*p*p0+p*p0*p0+p0**3-2*(p*p+p*p0+p0*p0)+Q*Q*(p+p0))
        common=2*span*s*math.exp(.01*(p-RH))*dphi(r,e)*p**4/math.sqrt(gap)
        return common/(math.sqrt(gap)+c) if time else common
    cuts=[0.]+[math.sqrt((r-rt)/span) for r in (LO,HI) if rt<r<RH]+[1.]
    return np.array([sum(quad(lambda s:f(s,t),a,b,epsabs=1e-9)[0] for a,b in zip(cuts[:-1],cuts[1:])) for t in [False,True]])
