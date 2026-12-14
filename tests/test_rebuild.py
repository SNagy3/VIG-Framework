import math
import pytest
from vig.geometry import critical,U0
from vig.precision import replicate_branch
from vig.slices import convergence
from vig.interop import record
@pytest.mark.parametrize("name,u",[("schwarzschild",0.),("hayward",.6),("simpson_visser",1.5)])
def test_independent_quadrature(name,u):
    a=replicate_branch(name,u,1e-7);b=convergence(name,u,1e-7)
    for k in ["v","V"]:assert a[k]==pytest.approx(b[k],rel=1e-6)
def test_interop():
    a=record("schwarzschild",0.,10.,"test")
    assert a["Ccrit_over_CR"]==pytest.approx(1)
    assert a["K_norm"] is None and a["status"]=="partial_VIG_record"
def test_fold_scaling():
    t=1e-7;u=math.sqrt(U0**2-t)
    a=critical("hayward",u)
    assert a["Ccrit"]/math.sqrt(t)==pytest.approx(16*math.pi/3,rel=1e-6)
    b=critical("bardeen",u)
    assert b["Ccrit"]/math.sqrt(t)==pytest.approx(16*math.sqrt(6)*math.pi/9,rel=1e-6)
