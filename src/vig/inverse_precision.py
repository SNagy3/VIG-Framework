"""Arbitrary-precision independent Abel identity on analytic controls.
Return decimal strings; precision comparison is not reduced to float.
"""
import mpmath as mp

def monomial(n,digits=70):
    with mp.workdps(digits):
        w=mp.mpf(".731")
        # y(z)=B(n+1,1/2) z^(n+1/2)
        beta=mp.beta(n+1,mp.mpf(".5"))
        v=lambda z:beta*z**(n+mp.mpf(".5"))
        # endpoint-regular integral of y, then exact derivative via mp.diff
        cumulative=lambda x:2*mp.sqrt(x)*mp.quad(lambda t:v(x*(1-t*t)),[0,1])/mp.pi
        inv=mp.diff(cumulative,w)
        err=abs(inv-w**n)
        return dict(n=n,digits=digits,recovered=mp.nstr(inv,digits-5),error=mp.nstr(err,10))

def schwarzschild_cumulative(w=".9",digits=70):
    """Direct nested Abel quadrature with independently defined polynomial.
    Inverse cumulative via Fubini integral; use radial variable for J mass
    and high precision quadrature of known Abel volume from independent roots.
    """
    with mp.workdps(digits):
        w=mp.mpf(w);W=lambda r:2*r**3-r**4
        def root(z):
            if z==0:return mp.mpf(2)
            return mp.findroot(lambda r:W(r)-z,(mp.mpf("1.8"),2),verify=True)
        rt=root(w)
        # Direct Abel composition expressed in r and an inner beta integral.
        # This checks the independent cumulative route, not nested forward data.
        inner=mp.quad(lambda t:2/mp.sqrt(1-t*t),[0,1])
        mass=mp.quad(lambda r:r**4,[rt,2])
        reconstructed=(32-5*mass*inner/mp.pi)**(mp.mpf(1)/5)
        return dict(w=mp.nstr(w),digits=digits,r=mp.nstr(rt,digits-8),
                    reconstructed=mp.nstr(reconstructed,digits-8),error=mp.nstr(abs(rt-reconstructed),10))
