from vig.general import gauge_audit,asymptotic_audit
def test_finite_radial_reparameterization():
    assert max(a["error"] for a in gauge_audit())<1e-7
def test_asymptotic_coefficients():
    a=asymptotic_audit()[-1]
    assert a["log_coefficient_error"]<.01
    assert abs(a["quartic_exponent"]+.25)<.01
