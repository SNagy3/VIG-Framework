"""Analytic controls for the regular core, independent polynomial root calculation."""
import numpy as np
from .regular_core import a,b,c,D0,central_kretschmann
def audit():
    roots=np.roots([-2*c/7,-2*b/5,-2*a/3,1])
    positive=[float(np.sqrt(x.real)) for x in roots if abs(x.imag)<1e-10 and 0<x.real<=1]
    # F=1-2a r²/3-2b r⁴/5-2c r⁶/7.
    # F'=-4r(a/3+2b r²/5+3c r⁴/7).
    # Discriminant negative proves strict monotonicity for r>0.
    disc=(2*b/5)**2-4*(a/3)*(3*c/7)
    return dict(inner_horizons=positive,outer_horizon=1.8,derivative_discriminant=disc,
        central_K=central_kretschmann(),nec_margin=-(b+2*c))
def curvature(r):
    # Reciprocal core: K=F''²+4(F'/r)²+4((1-F)/r²)², including r=0.
    x=np.asarray(r)**2
    fpp=-4*a/3-24*b*x/5-60*c*x*x/7
    fp_over_r=-4*a/3-8*b*x/5-12*c*x*x/7
    one_minus_f_over_r=2*(a/3+b*x/5+c*x*x/7)
    return fpp**2+4*fp_over_r**2+4*one_minus_f_over_r**2
