import numpy as np
import pytest
from vig.physical_inverse import *
def test_bounds():
    I=np.array([.2,.4]);lo,hi=radius_bounds(I,2.,.8,1.)
    r=(32-5*I/.9)**.2
    assert np.all(lo<=r) and np.all(r<=hi)
def test_conditional_branch():
    e=np.linspace(0,1,51);y=2*np.sqrt(e[1:]);known=.2*y
    assert np.max(abs(conditional_branch(e,y+known,known)-1))<1e-10
def test_density_bound():
    assert density_error_bound(.001,.1,1.,1.)>0
@pytest.mark.parametrize("e",[-1e-6,1e-6])
def test_strict_nec_equivalence(e):
    a=local_audit(e)
    assert min(a["min_radial"],a["min_tangential"],a["min_D"])>0
    assert a["max_A"]<0 and a["max_mass_difference"]>1e-8
    for f in [.2,.6,.9]:
        z=f*W(RS)
        assert np.allclose(curve(z,e),curve(z,0.),rtol=1e-7,atol=1e-8)
