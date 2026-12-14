"""Dimensionless M=G=c=1. A,R,D in ingoing EF gauge.
Positive radial branch; critical rate is restricted stationary tube rate.
No inference about global maximal hypersurface or event horizon.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.optimize import brentq
from scipy.optimize import minimize_scalar

C0=3*math.sqrt(3)*math.pi
U0=4/(3*math.sqrt(3))
Z_D=brentq(lambda z:np.expm1(z)-3*z,1,3)
XD=2*(-np.expm1(-Z_D))
UD=math.sqrt(XD**3/(2*Z_D))

@dataclass(frozen=True)
class Model:
    name:str
    u_ext:float
    regular:bool

MODELS={m.name:m for m in [
    Model("schwarzschild",0.,False),Model("hayward",U0,True),
    Model("bardeen",U0,True),Model("dymnikova",UD,True),
    Model("simpson_visser",2.,True),Model("reissner_nordstrom",1.,False),
    Model("compact_core",1.5,True)]}
# compact_core uses matching-radius cap, NOT an extremal parameter.

def check(name,u):
    m=MODELS[name]
    if not np.isfinite(u) or u<0 or (u!=0 and (m.u_ext==0 or u>=m.u_ext)):
        raise ValueError("outside subextremal/model domain")

def jets(name,r,u):
    """A,A',R,R',D; accepts scalar or ndarray. Center excluded except SV."""
    r=np.asarray(r,dtype=float)
    if u==0 or name=="schwarzschild":
        return 1-2/r,2/r**2,r,np.ones_like(r),np.ones_like(r)
    R=r;Rp=np.ones_like(r);D=np.ones_like(r)
    if name=="hayward":
        den=r**3+2*u*u;A=1-2*r*r/den;Ap=2*r*(r**3-4*u*u)/den**2
    elif name=="bardeen":
        den=r*r+u*u;A=1-2*r*r/den**1.5;Ap=2*r*(r*r-2*u*u)/den**2.5
    elif name=="dymnikova":
        z=r**3/(2*u*u);A=1+2*np.expm1(-z)/r
        Ap=-2*np.expm1(-z)/r**2-3*r*np.exp(-z)/u**2
    elif name=="simpson_visser":
        R=np.hypot(r,u);Rp=r/R;A=1-2/R;Ap=2*r/R**3
    elif name=="reissner_nordstrom":
        A=1-2/r+u*u/r**2;Ap=2/r**2-2*u*u/r**3
    elif name=="compact_core":
        x=np.minimum(r/u,1.);m=315/16*(x**3/3-3*x**5/5+3*x**7/7-x**9/9)
        m=np.where(r>=u,1.,m)
        mp=np.where(r<u,315/(16*u)*x*x*(1-x*x)**3,0.)
        A=1-2*m/r;Ap=2*m/r**2-2*mp/r
    else:raise KeyError(name)
    return A,Ap,R,Rp,D

def objective(name,r,u):
    A,_,R,_,_=jets(name,r,u)
    return -A*R**4

def objective_prime(name,r,u):
    A,Ap,R,Rp,_=jets(name,r,u)
    return -Ap*R**4-4*A*R**3*Rp

@lru_cache(maxsize=4096)
def horizons(name,u):
    check(name,u)
    if u==0:return 0.,2.
    if name=="simpson_visser":return 0.,math.sqrt(4-u*u) # lower domain boundary, not a horizon
    if name=="reissner_nordstrom":
        d=math.sqrt(1-u*u);return u*u/(1+d),1+d
    if name=="compact_core":
        return brentq(lambda r:float(jets(name,r,u)[0]),max(1e-30,u*1e-12),u,xtol=1e-15),2.
    minimum={"hayward":(4*u*u)**(1/3),"bardeen":math.sqrt(2)*u,
             "dymnikova":(2*u*u*Z_D)**(1/3)}[name]
    A=lambda r:float(jets(name,r,u)[0])
    if A(minimum)>=0:raise ValueError("no numerically resolved trapped region")
    return brentq(A,max(1e-30,minimum*1e-12),minimum,xtol=1e-15),brentq(A,minimum,3.,xtol=1e-15)

@lru_cache(maxsize=4096)
def critical(name,u):
    lo,hi=horizons(name,u)
    if u==0 or name=="compact_core":x=1.5
    elif name=="simpson_visser":x=math.sqrt(max(0.,2.25-u*u))
    elif name=="bardeen":
        y=brentq(lambda y:2*y**5-3*y**4+3*u**4,4/3,1.5,xtol=1e-14)
        x=math.sqrt(y*y-u*u)
    else:
        x=brentq(lambda r:float(objective_prime(name,r,u)),max(lo,1e-16),hi,xtol=1e-14)
    W=float(objective(name,x,u))
    if W<=0:raise ValueError("nonpositive objective")
    R=float(jets(name,x,u)[2])
    return dict(model=name,u=u,r_lower=lo,r_outer=hi,r_star=x,R_star=R,
                W=W,Ccrit=4*math.pi*math.sqrt(W),C_norm=math.sqrt(W*16/27),
                domain_lower_kind="throat" if name=="simpson_visser" and u>0 else ("singular_center" if u==0 else "inner_horizon"))

def independent_max(name,u):
    lo,hi=horizons(name,u)
    fit=minimize_scalar(lambda x:-float(objective(name,x,u)),bounds=(lo,hi),method="bounded",options={"xatol":1e-13})
    candidates=[(-fit.fun,fit.x)]
    if name=="simpson_visser" and u>0:candidates.append((float(objective(name,0.,u)),0.))
    W,x=max(candidates)
    return math.sqrt(W*16/27),x
