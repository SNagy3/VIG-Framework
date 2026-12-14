"""Alpha.2 regeneration and evidence gates."""
import argparse,hashlib,json,subprocess,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .geometry import MODELS
from .asymptotic import descriptor,crossover_prediction,sv_inverse,L0
from .slices import branch
from .precision import replicate_branch
from .stationary_bvp import solve as rotating
from .dynamic_bvp import solve as dynamic

def run(out,n=301):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,m in MODELS.items():
        us=[0.] if name=="schwarzschild" else list(np.linspace(0,.999*m.u_ext,n))
        if name=="simpson_visser":us=sorted(set(us+[1.49,1.499,1.5,1.501,1.51]))
        rows.extend(descriptor(name,float(u)) for u in us)
    atlas=pd.DataFrame(rows);atlas.to_csv(out/"asymptotic_atlas.csv",index=False)
    inverse=[]
    for u in [0.,.5,1.,1.4,1.49,1.499]:
        f=descriptor("simpson_visser",u)
        inverse.append(dict(u=u,reconstructed=sv_inverse(f["log_coefficient_norm"]),L_norm=f["log_coefficient_norm"]))
    pd.DataFrame(inverse).to_csv(out/"sv_inverse.csv",index=False)
    check=[]
    for name,u in [("schwarzschild",0.),("hayward",.5),("bardeen",.5),("dymnikova",.9),("reissner_nordstrom",.8),("simpson_visser",1.49),("simpson_visser",1.5),("simpson_visser",1.8)]:
        f=descriptor(name,u)
        # Two high precision calculations per deficit to check precision; use
        # exact decimal strings for deficits beyond float64 resolution.
        for d in ["1e-8","1e-12","1e-18"]:
            a=replicate_branch(name,u,d,70);b=replicate_branch(name,u,d,95)
            delta=float(d)
            check.append(dict(model=name,u=u,delta=delta,v=b["v"],V=b["V"],
                precision_difference=max(abs(a[k]-b[k])/(1+abs(b[k])) for k in ("v","V")),
                leading_prediction=(f["log_coefficient"]*math.log(1/delta) if f["log_coefficient"] is not None else f["power_amplitude"]*delta**f["deficit_exponent"])))
    hp=pd.DataFrame(check);hp.to_csv(out/"precision_turning.csv",index=False)
    cross=[]
    for side in ["below","above"]:
        for lam in [0.,.1,.5,1.,3.,10.]:
            for d in [1e-5,1e-7,1e-9]:
                u,p=crossover_prediction(lam,side,d)
                a=branch("simpson_visser",u,d,1024)
                cross.append(dict(side=side,lambda_scaled=lam,delta=d,u=u,v=a["v"],leading_v=p,relative_error=abs(a["v"]/p-1)))
    cross=pd.DataFrame(cross);cross.to_csv(out/"crossover.csv",index=False)
    cores=[]
    for b in [.3,.8,1.4]:
        for d in [1e-2,1e-5,1e-9]:
            a=branch("compact_core",b,d,512);s=branch("schwarzschild",0.,d,512)
            cores.append(dict(b=b,delta=d,delta_v=abs(a["v"]-s["v"]),delta_V=abs(a["V"]-s["V"])))
    cores=pd.DataFrame(cores);cores.to_csv(out/"core_blindness.csv",index=False)
    rot=[]
    for a in [0.,.3,.7,.9,.99]:
        for model in ["kerr","kerr_newman","kerr_hayward"]:
            from .rotating import cap
            u=0. if model=="kerr" else .5*(math.sqrt(1-a*a) if model=="kerr_newman" else cap(a))
            try:
                l=rotating(a,u,model,1e-4);h=rotating(a,u,model,1e-5)
                rot.append(dict(**h,cutoff_difference=abs(h["C_norm"]-l["C_norm"])))
            except Exception as e:rot.append(dict(model=model,a=a,u=u,status="failed",error=str(e)))
    rot=pd.DataFrame(rot);rot.to_csv(out/"rotating_bvp.csv",index=False)
    dyn=pd.DataFrame([dynamic(rate=r,duration=t) for r in [-.05,-.01,0,.01,.05] for t in [.5,1.,2.]])
    dyn.to_csv(out/"dynamic_bvp.csv",index=False)
    def plot(name,fn):
        fig,ax=plt.subplots(figsize=(8,5));fn(ax);fig.tight_layout();fig.savefig(out/(name+".png"),dpi=200);fig.savefig(out/(name+".pdf"));plt.close(fig)
    def logplot(ax):
        for name,g in atlas.groupby("model"):
            ax.plot(g.u,g.log_coefficient_norm,label=name)
        ax.set(xlabel="Model parameter",ylabel="Normalized logarithmic coefficient",yscale="log");ax.legend(fontsize=8)
    plot("log_coefficients",logplot)
    def crossplot(ax):
        for (side,lam),g in cross.groupby(["side","lambda_scaled"]):
            ax.loglog(g.delta,g.relative_error,label=f"{side} {lam:g}")
        ax.set(xlabel="Relative deficit",ylabel="Relative leading crossover error");ax.legend(fontsize=7,ncol=2)
    plot("crossover_convergence",crossplot)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),atlas_rows=len(atlas),
        inverse_max_error=max(abs(x["u"]-x["reconstructed"]) for x in inverse),precision_cases=len(hp),
        max_precision_difference=float(hp.precision_difference.max()),crossover_cases=len(cross),
        max_final_crossover_error=float(cross[cross.delta==1e-9].relative_error.max()),
        core_cases=len(cores),max_core_difference=float(cores[["delta_v","delta_V"]].max().max()),
        rotating_cases=len(rot),rotating_failures=int((rot.status=="failed").sum()),
        max_rotating_difference=float(rot.difference.max()),max_cutoff_difference=float(rot.cutoff_difference.max()),
        dynamic_cases=len(dyn),max_dynamic_residual=float(dyn.residual.max()),
        scope="finite branch descriptors, no observational or global maximality claim")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["rotating_failures"] or report["max_precision_difference"]>1e-8 or report["max_core_difference"]>1e-7 or report["max_rotating_difference"]>1e-6 or report["max_final_crossover_error"]>.05:raise SystemExit("alpha2 gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--n",type=int,default=301);a=p.parse_args();run(a.output,a.n)
