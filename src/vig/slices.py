"""Outer turning branch with no fixed radial endpoint cutoffs.
Integrate M=1, c=C/(4pi); v scales as M, V scales as M^3.
For these smooth single-maximum branches Q is nonnegative from turn to horizon.
Use positive Gauss nodes and integrated W' to avoid subtraction at the turn.
"""
import math
import numpy as np
from functools import lru_cache
from scipy.special import roots_legendre
from scipy.optimize import brentq
from .geometry import critical,objective,objective_prime,jets

@lru_cache(None)
def gauss(n):
    z,w=roots_legendre(n)
    return (z+1)/2,w/2

def branch(name,u,delta,n=256):
    if not 0<delta<1:raise ValueError("delta must be in (0,1)")
    c0=critical(name,u);w0=c0["W"];c=math.sqrt(w0)*(1-delta)
    turn=brentq(lambda x:float(objective(name,x,u))-c*c,c0["r_star"],c0["r_outer"],xtol=1e-14)
    s,w=gauss(n);span=c0["r_outer"]-turn;dx=span*s*s;r=turn+dx
    # c²-W(r)=W(turn)-W(r); integrate -W' between the two radii.
    z,ww=gauss(16)
    q=-dx*(objective_prime(name,turn+dx[:,None]*z[None,:],u)@ww)
    if np.any(q<=0):raise ValueError("unresolved physical Q")
    sq=np.sqrt(q);_,_,R,_,D=jets(name,r,u)
    jac=2*span*s
    dv=D*R**4/(sq*(sq+c))*jac
    dV=4*math.pi*D*R**4/sq*jac
    v=float(w@dv);V=float(w@dV)
    return dict(model=name,u=u,delta=delta,n=n,r_turn=turn,v=v,V=V,V_over_v=V/v,
                Ccrit=c0["Ccrit"],ratio=V/v/c0["Ccrit"],
                finite_offset=V-c0["Ccrit"]*v)

def convergence(name,u,delta,n=256):
    a=branch(name,u,delta,n);b=branch(name,u,delta,2*n)
    return dict(**b,quad_error=max(abs(a[k]-b[k])/(1+abs(b[k])) for k in ("v","V")))

def family(name,u,deltas=None,n=256):
    if deltas is None:deltas=np.geomspace(1e-2,1e-9,15)
    rows=[convergence(name,u,float(d),n) for d in deltas]
    for a,b in zip(rows,rows[1:]):
        b["secant_over_Ccrit"]=(b["V"]-a["V"])/(b["v"]-a["v"])/b["Ccrit"]
    return rows
