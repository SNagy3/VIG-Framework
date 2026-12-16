from vig.function_space_certificate import certify
def test_uniform_jet_box():
    assert certify()["cells"]==512
