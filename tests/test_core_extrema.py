from vig.core_extrema import certify
def test_core_extrema():
    assert certify()["trapped_core_w_increasing"]
