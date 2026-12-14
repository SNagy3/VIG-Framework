"""Reconstruction experiments with physical forward quadrature, deterministic noise."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .geometry import critical
from .inverse import matrix,forward,density,reconstruct,reciprocal_metric,cumulative_from_linear_data,gcv
from .equivalence import audit,compare
from .inverse_precision import monomial,schwarzschild_cumulative

CASES=[("schwarzschild",0.),("hayward",.5),("bardeen",.5),("dymnikova",.9),("reissner_nordstrom",.7),("compact_core",1.2)]
def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    stats=[];curves=[];spectra=[];rng=np.random.default_rng(731)
    for name,u in CASES:
        f=critical(name,u);rh=f["r_outer"]
        for n in [32,64,128]:
            e=np.linspace(0,.95*f["W"],n+1);mid=(e[:-1]+e[1:])/2
            truth=np.array([density(name,u,w) for w in mid])
            y=np.array([forward(name,u,z)[0] for z in e[1:]])
            exact_r=np.array([density(name,u,z)[1] for z in e[1:]])
            r_c,_=cumulative_from_linear_data(e[1:],y,rh)
            A=matrix(e);sv=np.linalg.svd(A,compute_uv=False)
            spectra.extend(dict(model=name,u=u,n=n,index=i+1,singular_value=s) for i,s in enumerate(sv))
            for noise in [0.,.001,.01,.05]:
                for trial in range(1 if noise==0 else 3):
                    obs=y+noise*np.sqrt(np.mean(y*y))*rng.normal(size=n)
                    lam=gcv(e,obs) if noise else 0.
                    for method,reg,pos in [("direct",0.,False),("positive_GCV",lam,True)]:
                        J=reconstruct(e,obs,reg,pos)
                        err=np.linalg.norm(J-truth[:,0])/np.linalg.norm(truth[:,0])
                        res=np.linalg.norm(A@J-obs)/np.linalg.norm(obs)
                        rr=aa=None
                        try:rr,aa=reciprocal_metric(e,J,rh)
                        except ValueError:pass
                        stats.append(dict(model=name,u=u,n=n,noise=float(noise),trial=trial,method=method,lambda_reg=reg,
                            J_relative_error=err,residual=res,negative_cells=int((J<0).sum()),
                            radius_error=None if rr is None else float(np.max(abs(rr-truth[:,1]))),
                            lapse_error=None if aa is None else float(np.max(abs(aa-truth[:,2]))),
                            noiseless_cumulative_radius_error=float(np.max(abs(r_c-exact_r))),
                            condition=sv[0]/sv[-1]))
                        if name=="schwarzschild" and n==128 and trial==0:
                            curves.extend(dict(w=w,noise=noise,method=method,J_true=t,J_reconstructed=j)
                                          for w,t,j in zip(mid,truth[:,0],J))
    s=pd.DataFrame(stats);s.to_csv(out/"reconstruction.csv",index=False)
    c=pd.DataFrame(curves);c.to_csv(out/"curves.csv",index=False)
    sp=pd.DataFrame(spectra);sp.to_csv(out/"singular_values.csv",index=False)
    eq=pd.DataFrame([audit(e) for e in [-.01,-.005,.005,.01]]);eq.to_csv(out/"equivalence_stress.csv",index=False)
    cmp=pd.DataFrame([compare(e,d) for e in [-.01,-.005,.005,.01] for d in [.1,.01,1e-5,1e-8]])
    cmp.to_csv(out/"equivalence_curves.csv",index=False)
    hp=pd.DataFrame([monomial(n,d) for n in [0,1,2,4,8] for d in [50,80]])
    hp.to_csv(out/"precision_abel.csv",index=False)
    cum=[schwarzschild_cumulative(digits=d) for d in [50,80]]
    (out/"precision_cumulative.json").write_text(json.dumps(cum,indent=2))
    fig,ax=plt.subplots(figsize=(8,5))
    for method,g in c[c.noise==.01].groupby("method"):
        ax.plot(g.w,g.J_reconstructed,label=method,alpha=.8)
    g=c[(c.noise==.01)&(c.method=="direct")];ax.plot(g.w,g.J_true,"k--",label="exact density")
    ax.set(xlabel="w",ylabel="J(w)",title="Synthetic 1% noise: reconstruction");ax.legend();fig.tight_layout();fig.savefig(out/"inverse.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for n,g in sp[sp.model=="schwarzschild"].groupby("n"):
        ax.loglog(g["index"],g.singular_value,label=str(n))
    ax.set(xlabel="Mode index",ylabel="Discrete singular value",title="Abel operator conditioning");ax.legend();fig.tight_layout();fig.savefig(out/"spectrum.png",dpi=180);plt.close(fig)
    summary=s.groupby(["noise","method"]).J_relative_error.median().unstack().reset_index()
    summary.to_csv(out/"noise_summary.csv",index=False)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
       reconstruction_rows=len(s),models=len(CASES),max_noiseless_density_error=float(s[s.noise==0].J_relative_error.max()),
       max_cumulative_radius_error=float(s[s.n==128].noiseless_cumulative_radius_error.max()),
       max_equivalence_discrepancy=float(cmp[["delta_v","delta_V"]].max().max()),
       min_nec=float(eq.min_radial_nec.min()),all_nontrivial_nec_violations=bool((eq.min_radial_nec<0).all()),
       max_condition=float(s.condition.max()),precision_controls=len(hp),
       noise_summary=summary.to_dict(orient="records"),scope="synthetic data and fixed branch; no observational inference")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["max_noiseless_density_error"]>.08 or report["max_cumulative_radius_error"]>.01 or report["max_equivalence_discrepancy"]>1e-5 or not report["all_nontrivial_nec_violations"]:raise SystemExit("inverse validation gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
