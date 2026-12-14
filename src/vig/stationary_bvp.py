"""Generalized stationary axisymmetric BVP; finite pole cutoff.
Adapted from author's BHCodex RC2 euler_lagrange.py with model-specific delta.
"""
import numpy as np
from scipy.integrate import solve_bvp,trapezoid
from scipy.optimize import minimize_scalar
from .rotating import delta,stationary
from .geometry import C0

def solve(a,u=0.,model="kerr",edge=1e-4,tol=1e-7):
    ref=stationary(a,u,model)
    d=lambda r:delta(r,a,u,model)
    fit=minimize_scalar(lambda r:d(r)[0],bounds=(max(1e-6,1-np.sqrt(1-a*a)),2),method="bounded")
    def ode(x,y):
        r,q=y;t=1-x*x;tp=-2*x
        D,Dp=d(r);S=r*r+a*a*x*x;Sd=2*r*q+2*a*a*x
        W=np.maximum(-D-t*q*q,1e-14);S=np.maximum(S,1e-14)
        num=-(2*r*W-S*Dp)/(2*t*S)-q*(tp/t+Sd/(2*S)+(Dp*q+tp*q*q)/(2*W))
        return np.vstack((q,num/(1+t*q*q/W)))
    def bc(left,right):
        r,q=right;D,Dp=d(r);S=r*r+a*a
        return np.array([left[1],q-(2*r*(-D)-S*Dp)/(4*S)])
    # Optimize constant rate over the trapped interval; invalid points penalized.
    def neg(r):
        D,_=d(r)
        if D>=0:return 1e3+D
        F=2*r if a==0 else np.hypot(r,a)+r*r/a*np.arcsinh(a/r)
        return -2*np.pi*np.sqrt(-D)*F
    from scipy.optimize import brentq
    hi=brentq(lambda r:d(r)[0],fit.x,2.1)
    lo=brentq(lambda r:d(r)[0],1e-12,fit.x) if d(1e-12)[0]>0 else 0.
    x=np.linspace(0,1-edge,100);r0=minimize_scalar(neg,bounds=(lo+1e-10,hi-1e-10),method="bounded").x
    sol=solve_bvp(ode,bc,x,np.vstack((np.full_like(x,r0),np.zeros_like(x))),tol=tol,max_nodes=10000)
    x=np.linspace(0,1-edge,4001);r,q=sol.sol(x);W=-d(r)[0]-(1-x*x)*q*q
    rp=r[-1]+edge*q[-1];wp=-d(rp)[0]
    if not sol.success or min(np.min(W),wp,np.min(r),rp)<=0:raise ValueError(sol.message)
    f=np.sqrt((r*r+a*a*x*x)*W)
    rate=4*np.pi*(trapezoid(f,x)+edge*(f[-1]+np.sqrt((rp*rp+a*a)*wp))/2)
    return dict(model=model,a=a,u=u,edge=edge,C_norm=rate/C0,trial_C_norm=ref["C_norm"],
        difference=abs(rate/C0-ref["C_norm"]),margin=float(min(W.min(),wp)),
        residual=float(sol.rms_residuals.max()),nodes=len(sol.x),status="sampled stationary BVP")
