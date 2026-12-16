"""Uniform interval NEC bounds for arbitrary compactly supported C^3 h."""
from mpmath import iv
def certify(n=512):
    old=iv.dps;iv.dps=40
    try:
        I=lambda x:iv.mpf(str(x))
        H=iv.mpf(["-0.0000001","0.0000001"])
        for i in range(n):
            r=I("1.45")+I(".2")*iv.mpf([i,i+1])/n
            p=r+H;dp=1+H;ddp=H
            w=2*p**3-p**4-I(".36")*p**2
            wp=6*p**2-4*p**3-I(".72")*p
            wpp=12*p-12*p**2-I(".72")
            A=-w/r**4;Ap=-wp*dp/r**4+4*w/r**5
            App=-(wpp*dp**2+wp*ddp)/r**4+8*wp*dp/r**5-20*w/r**6
            s=(p-I("1.4"))/I(".3")
            D=iv.exp(-I(".001")*(1-s**3*(10-15*s+6*s*s)))*dp*(p/r)**4
            l=I(".001")*30*s*s*(1-s)**2/I(".3")*dp+ddp/dp+4*(dp/p-1/r)
            tangent=App/2+(D**2-A)/r**2-(Ap/2+A/r)*l
            rho_num=D**2-A-r*Ap
            if not rho_num.a>I(".10").b:raise ArithmeticError(f"cell {i}: density numerator {rho_num}")
            for value,floor in zip((-A,dp,D,l,tangent,s,1-s),(".079",".99999",".997",".0011",".086",".16",".16")):
                if not value.a>I(floor).b:raise ArithmeticError(f"cell {i}: {value} <= {floor}")
        return dict(cells=n,jet_radius=1e-7,working_digits=40,density_numerator_floor=.10)
    finally:iv.dps=old
