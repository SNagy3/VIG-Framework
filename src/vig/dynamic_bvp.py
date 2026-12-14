"""Fixed-endpoint Vaidya stationary spacelike radial graphs.
Not a collapse-anchored global maximizer or semiclassical evaporation model.
Use S=2 dr/dv-A>0 and z=log(S) to retain spacelikeness.
"""
import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from .dynamics import linear_mass

def solve(M0=1.,rate=0.,duration=1.,left=None,right=None,tol=1e-8):
    if duration<=0 or min(M0,M0+rate*duration)<=0:raise ValueError("mass history")
    left=1.5*M0 if left is None else left
    right=1.5*(M0+rate*duration) if right is None else right
    if min(left,right)<=0:raise ValueError("endpoints")
    def ode(v,y):
        r,z=y;M=M0+rate*v;S=np.exp(np.clip(z,-50,50));A=1-2*M/r;Ar=2*M/r**2
        return np.vstack(((S+A)/2,Ar+2*(A-S)/r))
    def bc(a,b):return np.array([a[0]-left,b[0]-right])
    v=np.linspace(0,duration,101)
    y=np.vstack((left+(right-left)*v/duration,np.full_like(v,np.log(max(.01,1/3+3*rate)))))
    sol=solve_bvp(ode,bc,v,y,tol=tol,max_nodes=10000)
    v=np.linspace(0,duration,4001);r,z=sol.sol(v);S=np.exp(z)
    if not sol.success or min(r)<=0 or not np.isfinite(S).all():raise ValueError(sol.message)
    V=4*np.pi*trapezoid(r*r*np.sqrt(S),v)
    return dict(M0=M0,rate=rate,duration=duration,V=float(V),prescribed_V=linear_mass(M0,rate,duration) if left==1.5*M0 and right==1.5*(M0+rate*duration) else None,
        margin=float(S.min()),residual=float(sol.rms_residuals.max()),status="fixed-endpoint stationary graph")
