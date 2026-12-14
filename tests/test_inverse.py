import numpy as np
import pytest
from vig.inverse import matrix,reconstruct,reciprocal_metric,forward,density,abel_forward_density,cumulative_from_linear_data
from vig.equivalence import compare,audit
from vig.inverse_precision import monomial
from vig.geometry import critical

def test_abel_constant():
    e=np.linspace(0,1,101);y=2*np.sqrt(e[1:])
    assert np.max(abs(reconstruct(e,y)-1))<1e-12
    r,A=reciprocal_metric(e,np.ones(100),2.)
    assert np.max(abs(r-(32-5*(e[:-1]+e[1:])/2)**.2))<1e-12

@pytest.mark.parametrize("name,u",[("schwarzschild",0.),("hayward",.5),("bardeen",.5),("simpson_visser",1.5)])
def test_independent_forward(name,u):
    z=.8*critical(name,u)["W"]
    y,v=forward(name,u,z)
    assert y==pytest.approx(abel_forward_density(lambda w:density(name,u,w)[0],z),rel=1e-8)

def test_metric_recovery():
    f=critical("schwarzschild",0.)
    z=np.linspace(0,.95*f["W"],129)[1:]
    y=[forward("schwarzschild",0.,x)[0] for x in z]
    r,A=cumulative_from_linear_data(z,y,2.)
    truth=np.array([density("schwarzschild",0.,x)[1] for x in z])
    assert np.max(abs(r-truth))<.003

@pytest.mark.parametrize("e",[-.01,.01])
def test_equivalence(e):
    a=compare(e,.01)
    assert max(a["delta_V"],a["delta_v"])<1e-7
    f=audit(e)
    assert f["min_radial_nec"]<0<f["max_radial_nec"]
    assert f["max_mass_difference"]>1e-4

def test_precision():
    assert float(monomial(4,50)["error"])<1e-40
