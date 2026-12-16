"""Exclude additional trapped volume extrema in the polynomial core."""
from mpmath import iv
def certify():
    old=iv.dps;iv.dps=40
    try:
        k=iv.exp(iv.mpf(".002"))
        a=1077*k/200+iv.mpf("4.5");b=-231*k/20-iv.mpf("7.5");c=1169*k/200+iv.mpf("3.5")
        # w=-D0² x² F(x); dw/dx=-D0² x (2F+xF')
        # On the trapped core x>=.19, certify 2F+xF'<0.
        for i in range(190,1000):
            x=iv.mpf([i,i+1])/1000
            q=2-2*x*(a+x*(4*b/5+x*5*c/7))
            assert q.b<0
        x=iv.mpf(".19")
        assert (1-2*x*(a/3+x*(b/5+x*c/7))).a>0
        return {"cells":810,"trapped_core_w_increasing":True}
    finally:iv.dps=old
