"""Asymptotically RN, singular-center NEC example in areal EF gauge.
Exact baseline inequalities in docs; finite deformation certificate via
conservative analytic bounds on phi jets. Effective Einstein stress only.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from .physical_inverse import W,RS,RH,LO,HI,phi,dphi
Q=.6;E=.001;L=1.4;H=1.7
def ref(r):
    t=np.clip((r-L)/(H-L),0,1)
    s=t**3*(10-15*t+6*t*t)
    sp=30*t*t*(1-t)**2/(H-L)
    spp=60*t*(1-t)*(1-2*t)/(H-L)**2
    return np.exp(-E*(1-s)),E*sp,E*spp
def jets(r,e=0.):
    r=np.asarray(r,float);p=phi(r,e);dp=dphi(r,e)
    t=np.clip((r-LO)/(HI-LO),0,1)
    ddp=e*3072*t*t*(1-t)**2*(1-2*t)**2/(HI-LO)**2-e*2048*t**3*(1-t)**3/(HI-LO)**2
    w=W(p);wp=6*p*p-4*p**3-2*Q*Q*p;wpp=12*p-12*p*p-2*Q*Q
    A=-w/r**4;Ap=-wp*dp/r**4+4*w/r**5
    App=-(wpp*dp**2+wp*ddp)/r**4+8*wp*dp/r**5-20*w/r**6
    D0,l0,_=ref(p);D=D0*dp*(p/r)**4
    logDprime=l0*dp+ddp/dp+4*(dp/p-1/r)
    return A,Ap,App,D,logDprime
def stress(r,e=0.):
    A,Ap,App,D,l=jets(r,e)
    # 8pi times null contractions, orthonormal away from horizons.
    radial=2*abs(A)*l/(r*D**2)
    tang=(App/2+(D**2-A)/r**2-(Ap/2+A/r)*l+np.where(A>0,2*A*l/r,0))/D**2
    return radial,tang
def baseline_bounds():
    # D constant below L, RN beyond H; transition strictly trapped.
    # A'/2+A/r=(r-1)/r² for RN. D²>=1-2E.
    inner=2*Q*Q-2*E*L**2 # coefficient of r^-4 below L
    transition=2*Q*Q/H**4-2*E/L**2-E*(1.875/(H-L))/4
    # lower L' on compact support, t in [1/6,5/6].
    t=(LO-L)/(H-L);smin=30*t*t*(1-t)**2/(H-L)
    return dict(inner_coefficient=inner,transition_tangential_numerator=transition,
                support_logDprime_lower=E*smin)
def curve(z,e=0.):
    rt=brentq(lambda r:W(phi(r,e))-z,RS,RH);p0=phi(rt,e);c=math.sqrt(z);span=RH-rt
    def f(s,time):
        r=rt+span*s*s;p=phi(r,e)
        gap=(p-p0)*(p**3+p*p*p0+p*p0*p0+p0**3-2*(p*p+p*p0+p0*p0)+Q*Q*(p+p0))
        common=2*span*s*ref(p)[0]*dphi(r,e)*p**4/math.sqrt(gap)
        return common/(math.sqrt(gap)+c) if time else common
    cuts=[0.]+[math.sqrt((r-rt)/span) for r in (L,LO,HI,H) if rt<r<RH]+[1.]
    return np.array([sum(quad(lambda s:f(s,t),a,b,epsabs=1e-9)[0] for a,b in zip(cuts[:-1],cuts[1:])) for t in [False,True]])
def audit(e):
    r=np.unique(np.r_[np.geomspace(.01,100,2000),np.linspace(L,H,1001)])
    rad,tan=stress(r,e);a,_,_,d,_=jets(r,e);a0,_,_,d0,_=jets(r,0.)
    return dict(e=e,min_radial=float(rad.min()),min_tangential=float(tan.min()),
        max_lapse_difference=float(abs(a-a0).max()),max_radial_metric_difference=float(abs(d-d0).max()))
