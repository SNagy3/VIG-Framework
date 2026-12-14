"""Dimensionless M=1 descriptors for the declared outer turning branch.
w=-A R^4, c=C/(4pi), delta=1-C/Ccrit. Null amplitudes are intentional.
The offset uses the same outer endpoint and turning convention as slices.py.
"""
import math
from functools import lru_cache
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import beta
from .geometry import critical,objective,jets
L0=3*math.sqrt(6)/8

@lru_cache(None)
def w2_function(name):
    r,u=sp.symbols("r u",positive=True)
    if name in ("schwarzschild","compact_core"):w=2*r**3-r**4
    elif name=="hayward":w=-r**4*(1-2*r*r/(r**3+2*u*u))
    elif name=="bardeen":w=-r**4*(1-2*r*r/(r*r+u*u)**sp.Rational(3,2))
    elif name=="dymnikova":w=-r**4*(1+2*(sp.exp(-r**3/(2*u*u))-1)/r)
    elif name=="reissner_nordstrom":w=2*r**3-r**4-u*u*r*r
    elif name=="simpson_visser":
        R=sp.sqrt(r*r+u*u);w=2*R**3-R**4
    else:raise ValueError(name)
    return sp.lambdify((r,u),sp.diff(w,r,2),"numpy")

def offset(name,u):
    f=critical(name,u);w=f["W"];c=math.sqrt(w)
    def fun(r):
        _,_,R,_,D=jets(name,r,u)
        gap=max(0.,w-float(objective(name,r,u)))
        return 4*math.pi*float(D*R**4)/(math.sqrt(gap)+c)
    return quad(fun,f["r_star"],f["r_outer"],epsabs=1e-11,epsrel=1e-11)[0]

@lru_cache(maxsize=8192)
def descriptor(name,u):
    f=critical(name,u);r=f["r_star"];R=f["R_star"];w=f["W"];c=math.sqrt(w)
    _,_,_,_,D=jets(name,r,u);D=float(D)
    m=2 if name=="simpson_visser" and u==1.5 else 1
    if m==1:
        k=-float(w2_function("schwarzschild" if u==0 else name)(r,u))/2
        if k<=0:raise ValueError("unresolved quadratic maximum")
        L=D*R**4/(2*c*math.sqrt(k))
        if u==0 or name=="compact_core":L=L0
        elif name=="simpson_visser" and u<1.5:L=L0/math.sqrt((1-2*u/3)*(1+2*u/3))
        power=None;exp=0.
        cls="logarithmic"
    else:
        k=.5;exp=1/(2*m)-.5
        power=D*R**4/c*k**(-1/(2*m))*(2*w)**exp*beta((m-1)/(2*m),.5)/(2*m)
        L=None;cls="power_law"
    return dict(model=name,u=u,C_norm=f["C_norm"],R_star_over_M=R,
        R_star_norm=R/1.5,asymptotic_class=cls,maximum_order=2*m,
        log_coefficient=L,log_coefficient_norm=None if L is None else L/L0,
        deficit_exponent=exp,power_amplitude=power,finite_offset_over_M3=offset(name,u),
        prescription="outer_turn_to_outer_horizon; delta=1-C/Ccrit; normalized Killing time")

def sv_inverse(Lnorm):
    if not math.isfinite(Lnorm) or Lnorm<1:raise ValueError("finite logarithmic coefficient >=1 required")
    return 1.5*math.sqrt((1-1/Lnorm)*(1+1/Lnorm))

def crossover_kernel(lam,side):
    """Leading simultaneous delta->0,u->1.5 scaling integral.
    Uses y=y_turn+s² and cancellation-free polynomial factors.
    """
    if lam<0 or side not in ("below","above"):raise ValueError("invalid crossover parameters")
    if side=="below":y0=math.sqrt(lam+1);other=lam-1
    else:y0=math.sqrt(1/(math.hypot(lam,1)+lam));other=-math.hypot(lam,1)-lam
    def integrand(s):
        # (y²-y0²)(y²-other) = s²(2*y0+s²)(y²-other).
        y=y0+s*s
        return 2/math.sqrt((2*y0+s*s)*(y*y-other))
    return quad(integrand,0,np.inf,epsabs=1e-11,epsrel=1e-11)[0]

def crossover_prediction(lam,side,delta):
    w=27/16;k=.5;e=w*(2*delta-delta*delta)
    gap=lam*math.sqrt(e/k)
    u=math.sqrt(2.25+(-gap if side=="below" else gap))
    # e defined with reference w0. Above-transition actual deficit differs by O(e).
    v=1.5**4/math.sqrt(w)*k**(-.25)*e**(-.25)*crossover_kernel(lam,side)
    return u,v
