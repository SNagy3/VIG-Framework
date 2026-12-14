import numpy as np
import pytest
from vig.global_nec import *
def test_bounds():
    assert min(baseline_bounds().values())>0
def test_baseline_and_small_perturbations():
    for e in [0.,-1e-7,1e-7]:
        a=audit(e)
        assert a["min_radial"]>=-1e-12 and a["min_tangential"]>0
        if e:assert a["max_lapse_difference"]>1e-9
@pytest.mark.parametrize("e",[-1e-7,1e-7])
def test_global_curves(e):
    for x in [.2,.6,.9]:
        z=x*W(RS)
        assert np.allclose(curve(z,e),curve(z),rtol=1e-7)
