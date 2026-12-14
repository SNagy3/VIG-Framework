import math
import pytest
from vig.asymptotic import descriptor,sv_inverse,crossover_kernel,L0
from vig.slices import branch
from vig.dynamic_bvp import solve as dynamic
from vig.stationary_bvp import solve as rotating

@pytest.mark.parametrize("u",[0.,.5,1.,1.4,1.49])
def test_sv_log(u):
    f=descriptor("simpson_visser",u)
    assert f["log_coefficient_norm"]==pytest.approx(1/math.sqrt(1-4*u*u/9))
    assert sv_inverse(f["log_coefficient_norm"])==pytest.approx(u,abs=1e-8)
def test_quartic():
    f=descriptor("simpson_visser",1.5)
    assert f["log_coefficient"] is None and f["deficit_exponent"]==-.25
    a=branch("simpson_visser",1.5,1e-9,1024)
    assert a["v"]/(f["power_amplitude"]*1e-9**(-.25))==pytest.approx(1,rel=.01)
    assert crossover_kernel(0.,"below")==pytest.approx(crossover_kernel(0.,"above"))
def test_offset_and_core():
    a=descriptor("schwarzschild",0.)
    assert a["log_coefficient"]==pytest.approx(L0)
    for b in [.3,.8,1.4]:
        c=descriptor("compact_core",b)
        assert c["finite_offset_over_M3"]==pytest.approx(a["finite_offset_over_M3"])
        assert c["log_coefficient"]==pytest.approx(a["log_coefficient"])
    # Leading missing-interval term is O(sqrt(delta)), not O(delta).
    errors=[]
    for d in [1e-6,1e-8,1e-10]:
        z=branch("schwarzschild",0.,d,1024)
        error=abs(z["finite_offset"]-a["finite_offset_over_M3"])
        assert error<100*math.sqrt(d)
        errors.append(error)
    assert errors[2]<errors[1]<errors[0]
def test_dynamic_anchor():
    from vig.geometry import C0
    assert dynamic(M0=2.,duration=3.)["V"]==pytest.approx(C0*4*3)
def test_rotating_anchor():
    assert rotating(0.)["C_norm"]==pytest.approx(1)
