from pathlib import Path
import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
@pytest.mark.parametrize("panel",["Static geometry","Turning families","Rotating geometry","Thermodynamics","Time-dependent trials","Universal Clock","Scientific documentation"])
def test_workspace(panel):
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/"research_ui.py",default_timeout=30).run()
    assert not a.exception
    a.sidebar.radio[0].set_value(panel).run()
    assert not a.exception
