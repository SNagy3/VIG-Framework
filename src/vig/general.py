"""Custom EF geometry: explicit single-maximum branch contract.
The caller must establish the declared trapped interval and uniqueness.
Radial transformations must preserve orientation and normalized time.
"""
from dataclasses import dataclass
from typing import Callable
import math
import numpy as np
from scipy.optimize import brentq
from .slices import gauss,branch

@dataclass(frozen=True)
class EFGeometry:
    jets:Callable  # returns A,A',R,R',D, vectorized
    lower:float
    outer:float
    star:float # a supplied candidate; not a general global optimizer
    def W(self,r):
        A,_,R,_,_=self.jets(r)
        return -A*R**4
    def Wprime(self,r):
        A,Ap,R,Rp,_=self.jets(r)
        return -Ap*R**4-4*A*R**3*Rp
    def solve(self,delta,n=512):
        if not self.lower<=self.star<self.outer or not 0<delta<1:
            raise ValueError("invalid branch domain")
        # A numerical single-maximum check, not a theorem for arbitrary callables.
        grid=np.linspace(self.star,self.outer,129)
        if self.W(self.star)<=0 or np.max(self.Wprime(grid))>1e-8 or abs(self.W(self.outer))>1e-7:
            raise ValueError("invalid sampled branch")
        c0=math.sqrt(float(self.W(self.star)));c=c0*(1-delta)
        rt=brentq(lambda x:float(self.W(x))-c*c,self.star,self.outer,xtol=1e-14)
        s,w=gauss(n);span=self.outer-rt;dx=span*s*s;r=rt+dx
        z,ww=gauss(16)
        Q=-dx*(self.Wprime(rt+dx[:,None]*z[None,:])@ww)
        _,_,R,_,D=self.jets(r)
        if np.any(Q<=0) or np.any(D<=0) or np.any(R<=0):raise ValueError("unresolved or invalid branch")
        q=np.sqrt(Q);common=2*span*s*D*R**4/q
        return dict(Ccrit=4*math.pi*c0,v=float(w@(common/(q+c))),V=float(4*math.pi*(w@common)))

def schwarzschild_pullback(e):
    """r=x+e*x², D=dr/dx, R=r, e>=0."""
    if e<0:raise ValueError("orientation contract")
    inv=lambda r:2*r/(1+math.sqrt(1+4*e*r))
    def jets(x):
        r=x+e*x*x;D=1+2*e*x
        return 1-2/r,2*D/r**2,r,D,D
    return EFGeometry(jets,0.,inv(2.),inv(1.5))

def gauge_audit():
    rows=[]
    for e in [.01,.1,.5,1.]:
        for d in [1e-3,1e-6,1e-9]:
            a=schwarzschild_pullback(e).solve(d);b=branch("schwarzschild",0.,d,512)
            rows.append(dict(e=e,delta=d,error=max(abs(a[k]-b[k])/(1+abs(b[k])) for k in ("Ccrit","v","V"))))
    return rows

def asymptotic_audit():
    """Fit local secants in log delta, compare to analytic coefficients."""
    rows=[]
    coefficient=3*math.sqrt(6)/8
    for d in [1e-3,1e-4,1e-5,1e-6,1e-7,1e-8]:
        v1=branch("schwarzschild",0.,d,512)["v"]
        v2=branch("schwarzschild",0.,d/10,512)["v"]
        slope=(v2-v1)/math.log(10)
        q1=branch("simpson_visser",1.5,d,512)["v"]
        q2=branch("simpson_visser",1.5,d/10,512)["v"]
        rows.append(dict(delta=d,log_coefficient=slope,analytic_log_coefficient=coefficient,
                         log_coefficient_error=abs(slope/coefficient-1),
                         quartic_exponent=math.log(q2/q1)/math.log(.1)))
    return rows
