from vig.nec_certificate import certify
def test_closed_interval_certificate():
    d=certify()
    assert d["cells"]==512
    assert d["certified_floors"]["logD_prime"]>0
    assert d["certified_floors"]["tangential_numerator"]>0
