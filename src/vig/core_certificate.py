"""Independent interval root exclusion and energy-condition controls."""
from mpmath import iv
def certify():
    old=iv.dps;iv.dps=40
    try:
        k=iv.exp(iv.mpf(".002"))
        a=1077*k/200+iv.mpf("4.5");b=-231*k/20-iv.mpf("7.5");c=1169*k/200+iv.mpf("3.5")
        def F(x):return 1-2*x*(a/3+x*(b/5+x*c/7))
        def dF(x):return -2*(a/3+2*b*x/5+3*c*x*x/7)
        assert F(iv.mpf(0)).a>0 and F(iv.mpf(".25")).b<0
        for i in range(128):
            x=iv.mpf([i,i+1])/512
            assert dF(x).b<0
        for i in range(128,512):
            x=iv.mpf([i,i+1])/512
            assert F(x).b<0
        assert c.a>0 and (b+2*c).b<0 and (a+b+c).a>0
        # rho=2(a+b*x+c*x²), pr=-rho, pt=-2(a+2*b*x+3*c*x²)
        assert (-2*a).b<0
        assert (-2*(a+2*b+3*c)-2*(a+b+c)).a>0
        return dict(core_horizon_count=1,simple=True,radial_cells=512,
                    core_NEC=True,core_WEC=True,core_SEC=False,core_DEC=False)
    finally:iv.dps=old
