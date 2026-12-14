"""Outward-rounded interval certificate for the explicit global NEC family.
All constants are exact decimal rationals enclosed by mpmath.iv.
Bounds are checked on intervals, not at grid sample points.
"""
from mpmath import iv
def certify(n=512):
    if n<1:raise ValueError("positive subdivision count")
    old=iv.dps;iv.dps=40
    try:
        I=lambda x:iv.mpf(str(x))
        e=iv.mpf(["-0.0000001","0.0000001"])
        names=("minus_A","phi_prime","D","logD_prime","tangential_numerator","transition_s","one_minus_s")
        floors=[I(".079"),I(".99999"),I(".997"),I(".0011"),I(".086"),I(".16"),I(".16")]
        minima=[float("inf")]*len(names)
        for i in range(n):
            t=iv.mpf([i,i+1])/n;r=I("1.45")+I(".2")*t
            p=r+e*256*t**4*(1-t)**4
            dp=1+e*1024*t**3*(1-t)**3*(1-2*t)/I(".2")
            ddp=e*(3072*t**2*(1-t)**2*(1-2*t)**2-2048*t**3*(1-t)**3)/I(".2")**2
            w=2*p**3-p**4-I(".36")*p**2
            wp=6*p**2-4*p**3-I(".72")*p;wpp=12*p-12*p**2-I(".72")
            A=-w/r**4;Ap=-wp*dp/r**4+4*w/r**5
            App=-(wpp*dp**2+wp*ddp)/r**4+8*wp*dp/r**5-20*w/r**6
            s=(p-I("1.4"))/I(".3")
            D=iv.exp(-I(".001")*(1-s**3*(10-15*s+6*s*s)))*dp*(p/r)**4
            l=I(".001")*30*s*s*(1-s)**2/I(".3")*dp+ddp/dp+4*(dp/p-1/r)
            tangent=App/2+(D**2-A)/r**2-(Ap/2+A/r)*l
            vals=(-A,dp,D,l,tangent,s,1-s)
            for j,x in enumerate(vals):
                if not x.a>floors[j].b:raise ArithmeticError(f"cell {i}: {names[j]} not certified: {x}")
                minima[j]=min(minima[j],float(x.a))
        return dict(cells=n,epsilon_interval=["-1e-7","1e-7"],support=["1.45","1.65"],
                    working_decimal_digits=40,certified_floors=dict(zip(names,[.079,.99999,.997,.0011,.086,.16,.16])),
                    approximate_enclosure_minima=dict(zip(names,minima)))
    finally:iv.dps=old
