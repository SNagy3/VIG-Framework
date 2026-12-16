import numpy as np
from vig.regular_core import *
from vig.global_nec import jets as original
def test_matching():
    np.testing.assert_allclose(core(1.),original(1.),rtol=0,atol=1e-13)
def test_core_nec():
    assert c>0 and b+2*c<0
    assert np.min(core_nec(np.linspace(0,1,1001)))>=0
def test_center():
    A,Ap,App,D,l=jets(0.)
    assert A==D**2 and Ap==0 and l==0
    assert np.isfinite(central_kretschmann())
def test_outer_unchanged():
    r=np.linspace(1.01,3,1000)
    for e in [-1e-7,0,1e-7]:
        np.testing.assert_array_equal(jets(r,e),original(r,e))
