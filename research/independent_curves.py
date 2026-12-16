"""Independent high precision quadrature in physical r, no engine imports."""
import mpmath as m
m.mp.dps=60
q=m.mpf('.6');rh=m.mpf('1.8');rs=(3+m.sqrt(9-8*q*q))/4
lo=m.mpf('1.45');hi=m.mpf('1.65')
def W(r):return r*r*(2*r-r*r-q*q)
def phi(r,e):
    t=(r-lo)/(hi-lo)
    return r+e*256*t**4*(1-t)**4 if 0<t<1 else r
def D(r,e):
    p=phi(r,e);t=max(0,min(1,(p-m.mpf('1.4'))/m.mpf('.3')))
    return m.exp(-m.mpf('.001')*(1-t**3*(10-15*t+6*t*t)))*m.diff(lambda x:phi(x,e),r)*(p/r)**4
def bisect(f,a,b):
    for _ in range(220):
        c=(a+b)/2
        if f(c)>0:a=c
        else:b=c
    return (a+b)/2
def curve(z,e):
    rt=bisect(lambda r:W(phi(r,e))-z,rs,rh)
    span=rh-rt
    def f(s,time):
        r=rt+span*s*s
        if abs(s)<m.mpf('1e-24'):
            common=2*m.sqrt(span)*D(rt,e)*rt**4/m.sqrt(-m.diff(lambda x:W(phi(x,e)),rt))
            return common/m.sqrt(z) if time else common
        gap=W(phi(rt,e))-W(phi(r,e))
        common=2*span*s*D(r,e)*r**4/m.sqrt(gap)
        return common/(m.sqrt(gap)+m.sqrt(z)) if time else common
    cuts=[0]+[m.sqrt((r-rt)/span) for r in [m.mpf('1.4'),lo,hi,m.mpf('1.7')] if rt<r<rh]+[1]
    return [m.quad(lambda s:f(s,t),cuts) for t in [False,True]]
def main():
    worst=m.mpf(0)
    for fraction in ['.01','.1','.3','.5','.7','.9','.99']:
        z=W(rs)*m.mpf(fraction);ref=curve(z,0)
        for e in [m.mpf('-1e-7'),m.mpf('1e-7')]:
            val=curve(z,e)
            err=max(abs(a-b)/max(1,abs(b)) for a,b in zip(val,ref))
            worst=max(worst,err)
            print(fraction,str(e),m.nstr(err,12))
    print('max relative scaled discrepancy',m.nstr(worst,15))
    assert worst<m.mpf('1e-20')
if __name__=='__main__':main()
