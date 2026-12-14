"""Exact volume/time-equivalent Schwarzschild profiles in areal gauge.
Smooth compact bump inside the sampled interval. Not physically admissible
under radial NEC for nontrivial compact deformation with D=1 at both ends.
"""
import numpy as np
import sympy as s
from scipy.integrate import quad
from scipy.optimize import brentq
from .general import EFGeometry
from .inverse import matrix
from .slices import branch
from functools import lru_cache
L,H=1.6,1.9
@lru_cache(None)
def bump_functions():
    t=s.symbols("t");p=256*t**4*(1-t)**4
    return [s.lambdify(t,s.diff(p,t,i),"numpy") for i in range(3)]
def profile(r,e):
    r=np.asarray(r,float);t=(r-L)/(H-L);inside=(t>0)&(t<1)
    f,fp,fpp=bump_functions();t=np.clip(t,0,1)
    phi=r+e*np.where(inside,f(t),0)
    p=1+e*np.where(inside,fp(t)/(H-L),0)
    pp=e*np.where(inside,fpp(t)/(H-L)**2,0)
    if np.any(p<=0):raise ValueError("nonmonotone phi")
    w=2*phi**3-phi**4;wp=(6*phi**2-4*phi**3)*p
    A=-w/r**4;Ap=-wp/r**4+4*w/r**5
    D=p*(phi/r)**4
    logDp=pp/p+4*(p/phi-1/r)
    # In EF gauge k=partial_r is null: 8pi T_rr=R_rr=2 D'/(rD).
    nec=2*logDp/r
    mass=r*(1-A/D**2)/2
    return A,Ap,r,np.ones_like(r),D,nec,mass

def geometry(e):
    return EFGeometry(lambda r:profile(r,e)[:5],1.5,2.,1.5)

def audit(e):
    x=np.linspace(1.5,2,1001);f=profile(x,e)
    return dict(e=e,min_radial_nec=float(f[5].min()),max_radial_nec=float(f[5].max()),
        max_mass_difference=float(abs(f[6]-1).max()),
        max_D_difference=float(abs(f[4]-1).max()))

def compare(e,delta):
    # direct transformed radial integration (not just variable substitution).
    f=geometry(e).solve(delta,1024);g=branch("schwarzschild",0.,delta,1024)
    return dict(e=e,delta=delta,delta_v=abs(f["v"]-g["v"]),delta_V=abs(f["V"]-g["V"]))
