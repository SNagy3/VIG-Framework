"""Abel inversion on a single strictly decreasing outer turning branch.
M=1; w=-A R^4, z=(C/4pi)^2; y=V/(4pi).
The operator reconstructs J, not a general metric. No observed data.
"""
import math
import numpy as np
from scipy.optimize import brentq,lsq_linear
from scipy.linalg import solve_triangular
from scipy.special import roots_legendre
from .geometry import critical,jets,objective,objective_prime
from .slices import branch

def density(name,u,w):
    f=critical(name,u)
    if not 0<=w<f["W"]:raise ValueError("w outside open accessible branch")
    r=brentq(lambda r:float(objective(name,r,u))-w,f["r_star"],f["r_outer"],xtol=1e-14) if w else f["r_outer"]
    _,_,R,_,D=jets(name,r,u)
    return float(D*R**4/abs(objective_prime(name,r,u))),r,float(jets(name,r,u)[0])

def matrix(edges):
    """Piecewise constant density on physical w cells; y at right edges."""
    e=np.asarray(edges,float)
    if e.ndim!=1 or len(e)<3 or e[0]!=0 or np.any(np.diff(e)<=0):raise ValueError("grid")
    z=e[1:,None]
    return 2*(np.sqrt(np.maximum(z-e[:-1],0))-np.sqrt(np.maximum(z-e[1:],0)))

def forward(name,u,z,n=256):
    f=critical(name,u)
    if not 0<z<f["W"]:raise ValueError("z outside open branch")
    d=1-math.sqrt(z/f["W"])
    a=branch(name,u,d,n)
    return a["V"]/(4*math.pi),a["v"]

def abel_forward_density(J,z,n=128):
    """Endpoint substitution w=z(1-t²), independent of radial integrator."""
    x,wt=roots_legendre(n);t=(x+1)/2;wt=wt/2
    return 2*math.sqrt(z)*np.dot(wt,[J(z*(1-v*v)) for v in t])

def reconstruct(edges,y,lam=0.,positive=False):
    A=matrix(edges);y=np.asarray(y,float);n=len(A)
    if y.shape!=(n,) or not np.isfinite(y).all() or lam<0:raise ValueError("input")
    if lam==0 and not positive:return solve_triangular(A,y,lower=True)
    L=np.diff(np.eye(n),n=2,axis=0)
    B=np.vstack((A,lam*L));b=np.r_[y,np.zeros(n-2)]
    return lsq_linear(B,b,bounds=(0,np.inf),lsmr_tol="auto").x if positive else np.linalg.lstsq(B,b,rcond=None)[0]

def reciprocal_metric(edges,J,rh):
    """Cell-center reconstruction assumes R=r,D=1. Positive density required."""
    e=np.asarray(edges,float);J=np.asarray(J,float)
    if rh<=0 or len(J)!=len(e)-1 or np.any(J<0):raise ValueError("physical input")
    masses=J*np.diff(e);integral=np.cumsum(masses)-masses/2
    fifth=rh**5-5*integral
    if np.any(fifth<=0):raise ValueError("nonpositive reconstructed r^5")
    r=fifth**.2;w=(e[1:]+e[:-1])/2
    return r,-w/r**4

def cumulative_from_linear_data(z,y,rh):
    """Direct cumulative Abel inverse using linear interpolant through (0,0).
    Integral I(w)=int_0^w y(z)/sqrt(w-z) dz; int J=I/pi.
    Piecewise linear integration exact; not a derivative of noisy samples.
    """
    z=np.r_[0.,np.asarray(z,float)];y=np.r_[0.,np.asarray(y,float)]
    if np.any(np.diff(z)<=0) or len(z)!=len(y) or rh<=0:raise ValueError("data")
    out=[]
    for i,w in enumerate(z[1:],1):
        a=z[:i];b=z[1:i+1];slope=np.diff(y[:i+1])/(b-a)
        sa=np.sqrt(w-a);sb=np.sqrt(w-b)
        val=np.sum(2*(y[:i]+slope*(w-a))*(sa-sb)-2/3*slope*(sa**3-sb**3))/math.pi
        fifth=rh**5-5*val
        out.append(fifth**.2 if fifth>0 else np.nan)
    r=np.array(out)
    return r,-z[1:]/r**4

def gcv(edges,y,grid=None):
    """Unconstrained generalized cross-validation for second-difference Tikhonov.
    Positive solve uses same chosen lambda; GCV does not model that constraint.
    """
    A=matrix(edges);n=len(A);L=np.diff(np.eye(n),n=2,axis=0)
    y=np.asarray(y,float);ata=A.T@A;ltl=L.T@L
    best=None
    for lam in (np.geomspace(1e-4,10,25) if grid is None else grid):
        X=np.linalg.solve(ata+lam*lam*ltl,A.T)
        residual=y-A@(X@y);d=n-np.sum(A*X.T)
        score=n*np.dot(residual,residual)/max(d*d,1e-30)
        if best is None or score<best[0]:best=(score,float(lam))
    return best[1]
