from vig.core_certificate import certify
def test_certificate():
    r=certify()
    assert r["core_horizon_count"]==1 and r["simple"]
    assert r["core_NEC"] and r["core_WEC"]
    assert not r["core_SEC"] and not r["core_DEC"]
