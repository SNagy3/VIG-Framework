"""Regular-center completion of the certified outer NEC family.
Matching radius 1 in M=1 units. Selected outer turning graphs unchanged.
No claim about global maximal slices or dynamical stability.
"""
import math
import numpy as np
from .global_nec import jets as outer_jets
K=math.exp(.002)
D0=math.exp(-.001)
a=1077*K/200+4.5
b=-231*K/20-7.5
c=1169*K/200+3.5
def core(r):
    r=np.asarray(r,dtype=float)
    F=1-2*(a*r**2/3+b*r**4/5+c*r**6/7)
    Fp=-4*a*r/3-8*b*r**3/5-12*c*r**5/7
    Fpp=-4*a/3-24*b*r**2/5-60*c*r**4/7
    return D0**2*F,D0**2*Fp,D0**2*Fpp,np.full_like(r,D0),np.zeros_like(r)
def jets(r,e=0.):
    r=np.asarray(r,dtype=float)
    if np.any(r<0):raise ValueError("nonnegative radius")
    x=core(r);y=outer_jets(np.maximum(r,1.),e)
    return tuple(np.where(r<=1,u,v) for u,v in zip(x,y))
def core_nec(r):
    r=np.asarray(r,dtype=float)
    return -2*r*r*(b+2*c*r*r)
def central_kretschmann():
    return 24*(2*a/3)**2
