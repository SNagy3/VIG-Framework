import math
import numpy as np
import pytest
import sympy as s
from vig.geometry import MODELS,critical,independent_max,C0,U0
from vig.precision import replicate
from vig.slices import convergence,family
from vig.rotating import stationary
from vig.thermodynamics import horizon_thermo,clock
from vig.dynamics import linear_mass

@pytest.mark.parametrize("name",MODELS)
def test_anchor(name):
    a=critical(name,0.)
    assert a["Ccrit"]==pytest.approx(C0) and a["r_star"]==1.5

@pytest.mark.parametrize("name",["hayward","bardeen","dymnikova","simpson_visser","reissner_nordstrom","compact_core"])
@pytest.mark.parametrize("fraction",[.1,.5,.9,.99])
def test_two_solvers(name,fraction):
    p=fraction*MODELS[name].u_ext
    a=critical(name,p);c,x=independent_max(name,p)
    assert a["C_norm"]==pytest.approx(c,abs=1e-8)
    assert a["r_star"]==pytest.approx(x,abs=1e-6)

@pytest.mark.parametrize("name",["hayward","bardeen","dymnikova","simpson_visser","reissner_nordstrom"])
def test_precision(name):
    a=replicate(name,.9*MODELS[name].u_ext)
    assert a["delta_C"]<1e-12

def test_order():
    for p in np.linspace(.001,U0*(1-1e-7),200):
        assert critical("bardeen",p)["C_norm"]<critical("hayward",p)["C_norm"]
    p=U0*(1-1e-7)
    assert critical("bardeen",p)["C_norm"]/critical("hayward",p)["C_norm"]==pytest.approx(math.sqrt(2/3),rel=1e-6)

@pytest.mark.parametrize("name,p",[("schwarzschild",0.),("hayward",.5),("bardeen",.5),("simpson_visser",1.5),("simpson_visser",1.8)])
def test_family(name,p):
    rows=family(name,p,[1e-3,1e-5,1e-7,1e-9])
    assert max(a["quad_error"] for a in rows)<1e-5
    assert all(b["v"]>a["v"] for a,b in zip(rows,rows[1:]))
    assert abs(rows[-1]["secant_over_Ccrit"]-1)<.01

def test_sv():
    assert critical("simpson_visser",1.5)["C_norm"]==pytest.approx(1)
    assert critical("simpson_visser",1.8)["r_star"]==0
    assert critical("simpson_visser",1.8)["C_norm"]==pytest.approx(4*1.8**2*math.sqrt(2/1.8-1)/(3*math.sqrt(3)))
def test_thermo():
    a=horizon_thermo("schwarzschild",0.,3.)
    assert a["entropy"]==pytest.approx(36*math.pi)
    assert a["temperature"]==pytest.approx(1/(24*math.pi))
    assert clock(100)["I"]==.5
    assert linear_mass(3.,0.,5.)==pytest.approx(C0*9*5)
def test_rotating():
    assert stationary(0.)["C_norm"]==pytest.approx(1)
    a=.03
    assert stationary(a)["C_norm"]==pytest.approx(1-16*a*a/27,abs=a**4)
    assert stationary(.5,.3,"kerr_newman")["sampled_margin"]>0
    assert stationary(.5,.3,"kerr_hayward")["sampled_margin"]>0

def test_symbolic_original():
    x,y,p,t,z=s.symbols("x y p t z", positive=True)
    H=x**4*(2*x*x-x**3-2*p)/(x**3+2*p)
    B=(y*y-p)**2*(2*y*y-y**3-2*p)/y**3
    assert s.factor(s.diff(H,x))==-2*x**3*(2*x**6-3*x**5+8*p*x**3-12*p*x*x+8*p*p)/(x**3+2*p)**2
    assert s.simplify(s.diff(B,y)+2*(y*y-p)*(2*y**5-3*y**4+3*p*p)/y**4)==0
    for W,v,v0,a,b,c in [(H,x,s.Rational(4,3),s.Rational(3,4),-s.Rational(135,64),[s.Rational(4,3),s.Rational(3,4),-s.Rational(99,128)]),
        (B,y,s.Rational(4,3),s.Rational(9,8),-s.Rational(3645,512),[4*s.sqrt(6)/9,21*s.sqrt(6)/32,-13689*s.sqrt(6)/8192])]:
        Wt=W.subs({p:s.Rational(16,27)-t,v:v0+a*t+b*t*t})
        rate=sum(c[i]*t**(s.Rational(1,2)+i) for i in range(3))
        assert s.series(Wt-rate**2,t,0,4).removeO().expand()==0
