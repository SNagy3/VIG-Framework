import numpy as np
from vig.core_audit import audit,curvature
from vig.regular_core import central_kretschmann
def test_horizons():
    a=audit()
    assert len(a["inner_horizons"])==1
    assert .43<a["inner_horizons"][0]<.45
    # Count is polynomial-root based; no monotonicity assumption.
def test_curvature():
    assert np.isclose(curvature(0),central_kretschmann())
    assert np.all(np.isfinite(curvature(np.linspace(0,1,1001))))
