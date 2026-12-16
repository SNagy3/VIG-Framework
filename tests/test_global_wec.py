from vig.function_space_certificate import certify
def test_uniform_density():
    assert certify()["density_numerator_floor"]==.10
