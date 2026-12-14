"""First-accessible-root rule and segmented pushforward on a prescribed toy EF channel.
Not an arbitrary-metric global solver. x=2-r increases inward; D=1, R=r.
"""
import numpy as np
import math
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scipy.integrate import quad
from .slices import gauss
# Synthetic smooth two-maxima objective on x in [0,1]; W(0)=0.
KNOTS=(0.,.25,.5,.85,1.)
def W(x):
    return 100*(-x**4/4+1.6*x**3/3-.7625*x*x/2+.10625*x)
def Wp(x):
    return -100*(x-.25)*(x-.5)*(x-.85)
def first_turn(z):
    if not np.isfinite(z) or z<=0 or z>=W(.85):raise ValueError("outside selected turning domain")
    if abs(z-W(.25))<1e-12:raise ValueError("critical barrier, divergent traversal")
    for a,b in zip(KNOTS[:-1],KNOTS[1:]):
        if W(a)<z<W(b):return brentq(lambda x:W(x)-z,a,b,xtol=1e-14)
    raise ValueError("no connected turning root")
def radial(z,n=512):
    turn=first_turn(z);c=math.sqrt(z);g,w=gauss(n)
    cuts=[0.]+[x for x in KNOTS[1:-1] if x<turn]+[turn]
    V=v=0.
    for a,b in zip(cuts[:-1],cuts[1:]):
        if b==turn:
            x=b-(b-a)*g*g;jac=2*(b-a)*g
            # exact polynomial integral of W' from x to turn
            q=jac*g/2*(Wp((x[:,None]+(b-x)[:,None]*gauss(4)[0]))@gauss(4)[1])
        else:
            x=a+(b-a)*g;jac=np.full_like(x,b-a);q=z-W(x)
        if np.any(q<=0):raise ValueError("unresolved spacelike interval")
        root=np.sqrt(q);common=(2-x)**4*jac/root
        V+=w@common;v+=w@(common/(root+c))
    return float(V),float(v),turn
def pushforward(z):
    """Separate inverse roots per monotonic piece; integrate via sine squared w.
    Returns y=V/(4pi), v. Endpoints of a piece are open quadrature nodes.
    """
    turn=first_turn(z);c=math.sqrt(z);V=v=0.;g,weights=gauss(384)
    cuts=[0.]+[x for x in KNOTS[1:-1] if x<turn]+[turn]
    for a,b in zip(cuts[:-1],cuts[1:]):
        lo,hi=sorted((W(a),W(b)));theta=np.pi*g/2
        w=lo+(hi-lo)*np.sin(theta)**2
        jac=(hi-lo)*np.pi*np.sin(theta)*np.cos(theta)
        x=np.array([brentq(lambda x:W(x)-q,a,b,xtol=1e-14) for q in w])
        J=(2-x)**4/abs(Wp(x));root=np.sqrt(z-w)
        V+=weights@(J*jac/root);v+=weights@(J*jac/(root*(root+c)))
    return float(V),float(v)
def stability_bound(w,dy,rmin):
    """Uniform exact-data perturbation bound on reciprocal accessible radius,
    given both reconstructions >=rmin and same known outer radius."""
    if min(w,dy)<0 or rmin<=0:raise ValueError("domain")
    return 2*math.sqrt(w)*dy/(math.pi*rmin**4)
