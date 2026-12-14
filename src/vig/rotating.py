"""Constant-radius rotating tube benchmark, plus stationary trial family.
Kerr, Kerr-Newman and radial Kerr-Hayward; no global maximality claim.
"""
import math
import numpy as np
from scipy.optimize import minimize_scalar,brentq,minimize
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander,legval,legder
from .geometry import C0
def delta(r,a,u,model):
    if model=="kerr":m=1.
    elif model=="kerr_newman":return r*r-2*r+a*a+u*u,2*r-2
    elif model=="kerr_hayward":m=r**3/(r**3+2*u*u)
    else:raise ValueError("unknown rotating metric")
    mp=6*u*u*r*r/(r**3+2*u*u)**2 if model=="kerr_hayward" else 0.
    return r*r-2*m*r+a*a,2*r-2*m-2*r*mp

def cap(a):
    if not 0<=a<1:raise ValueError("spin domain")
    fit=minimize_scalar(lambda r:-(r**4/(r*r+a*a)-r**3/2),bounds=(1e-9,2),method="bounded")
    return math.sqrt(max(0.,-fit.fun))

def stationary(a,u=0.,model="kerr",modes=6,nodes=128):
    if not 0<=a<1 or u<0 or (model=="kerr" and u!=0) or modes<1:raise ValueError("domain")
    if model=="kerr_newman" and a*a+u*u>=1:raise ValueError("extremal or naked")
    if model=="kerr_hayward" and u>=cap(a):raise ValueError("extremal or naked")
    d=lambda r:delta(r,a,u,model)[0]
    dmin=minimize_scalar(d,bounds=(max(1e-6,1-math.sqrt(1-a*a)),2),method="bounded")
    if dmin.fun>=0:raise ValueError("no trapped interval")
    hi=brentq(d,dmin.x,2.1);lo=brentq(d,1e-12,dmin.x) if d(1e-12)>0 else 0.
    x,w=roots_legendre(nodes);t=1-x*x
    P=legvander(x,2*(modes-1))[:,::2]
    D=np.column_stack([legval(x,legder(np.eye(2*modes-1)[2*i])) for i in range(modes)])
    def action(c):
        r=P@c;q=D@c;S=r*r+a*a*x*x;d,dp=delta(r,a,u,model);W=-d-t*q*q
        if np.min(r)<=0 or np.min(W)<=0:return 1e5+np.dot(c,c),2*c
        F=np.sqrt(S*W)
        fr=(2*r*W-S*dp)/(2*F);fq=-S*t*q/F
        return -2*math.pi*(w@F),-2*math.pi*(P.T@(w*fr)+D.T@(w*fq))
    start=np.zeros(modes)
    start[0]=minimize_scalar(lambda r:action(np.r_[r,np.zeros(modes-1)])[0],bounds=(lo+1e-10,hi-1e-10),method="bounded").x
    constant=-action(start)[0]
    res=minimize(action,start,jac=True,method="BFGS",options={"gtol":1e-8,"maxiter":400})
    value,grad=action(res.x)
    if np.max(abs(grad))>1e-5:raise ValueError("trial optimizer residual")
    r=P@res.x;q=D@res.x;W=-delta(r,a,u,model)[0]-t*q*q
    return dict(model=model,a=a,u=u,modes=modes,C_norm=-value/C0,constant_C_norm=constant/C0,
        gradient=float(np.max(abs(grad))),sampled_margin=float(np.min(W)),
        status="finite even-mode stationary trial, no global theorem")
