"""Area entropy and Killing temperature in units G=c=hbar=kB=1.
Do not identify thermodynamic volume with VIG restricted tube volume.
"""
import math
from .geometry import critical,jets
def horizon_thermo(name,u,M=1.):
    if M<=0:raise ValueError("positive mass required")
    r=critical(name,u)["r_outer"];_,Ap,R,_,D=jets(name,r,u)
    k=abs(float(Ap))/(2*float(D)*M)
    return dict(model=name,u=u,M=M,entropy=math.pi*(float(R)*M)**2,
                kappa=k,temperature=k/(2*math.pi),Ccrit=critical(name,u)["Ccrit"]*M*M)
def clock(M,coefficient=4*math.pi):
    """Conjectural Schwarzschild ansatz; identity is not a test."""
    if M<=0 or coefficient<=0:raise ValueError("positive inputs")
    S=4*math.pi*M*M;T=1/(8*math.pi*M)
    return dict(M_planck=M,S=S,T=T,coefficient=coefficient,
        log10_tau=math.log10(coefficient)+math.log10(M)+S/math.log(10),
        I=coefficient/(8*math.pi),status="assumed Schwarzschild clock, not derived")
