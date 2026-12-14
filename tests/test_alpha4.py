import pytest
from vig.multibranch import W,first_turn,radial,pushforward,stability_bound
def test_connected_root():
    assert W(.85)>W(.25)>W(.5)
    assert first_turn(.9*W(.25))<.25
    assert first_turn(1.01*W(.25))>.5
    with pytest.raises(ValueError):first_turn(W(.25))
@pytest.mark.parametrize("z",[.1,.8,1.02,1.12])
def test_pushforward(z):
    y,v,t=radial(z);a,b=pushforward(z)
    assert y==pytest.approx(a,rel=1e-6)
    assert v==pytest.approx(b,rel=1e-6)
