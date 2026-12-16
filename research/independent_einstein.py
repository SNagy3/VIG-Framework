"""Independent symbolic EF Einstein tensor derivation; run with sympy."""
import sympy as s
def verify():
    r=s.symbols('r',positive=True);v,t,p=s.symbols('v t p')
    A=s.Function('A')(r);D=s.Function('D')(r)
    q=[v,r,t,p];g=s.Matrix([[-A,D,0,0],[D,0,0,0],[0,0,r*r,0],[0,0,0,r*r*s.sin(t)**2]])
    gi=g.inv()
    C=[[[s.simplify(sum(gi[i,l]*(s.diff(g[l,k],q[j])+s.diff(g[l,j],q[k])-s.diff(g[j,k],q[l]))/2 for l in range(4))) for k in range(4)] for j in range(4)] for i in range(4)]
    R=s.Matrix(4,4,lambda j,k:s.simplify(sum(s.diff(C[i][j][k],q[i])-s.diff(C[i][j][i],q[k])+sum(C[i][i][l]*C[l][j][k]-C[i][k][l]*C[l][j][i] for l in range(4)) for i in range(4))))
    G=s.simplify(gi*R-s.eye(4)*s.trace(gi*R)/2)
    l=s.diff(D,r)/D;ap=s.diff(A,r);app=s.diff(A,r,2)
    gr=(r*ap+A-D**2)/(r*r*D**2)
    gv=gr-2*A*l/(r*D**2)
    gt=(app/2+ap/r-(ap/2+A/r)*l)/D**2
    expected=s.diag(gv,gr,gt,gt);expected[0,1]=2*l/(r*D)
    assert all(s.simplify(x)==0 for x in G-expected)
    assert s.simplify(R[1,1]-2*l/r)==0
    print(G)
    return True
if __name__=='__main__':verify()
