"""Regenerate v2 outputs; do not overwrite historical v1 CSVs."""
import argparse,json,hashlib,math,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .geometry import MODELS,U0,critical,independent_max,C0
from .slices import family,convergence
from .precision import replicate,replicate_branch
from .rotating import cap,stationary
from .thermodynamics import horizon_thermo,clock
from .dynamics import linear_mass
from .interop import record
from .general import gauge_audit, asymptotic_audit

def atlas(n):
    rows=[]
    for name,m in MODELS.items():
        us=[0.] if name=="schwarzschild" else np.linspace(0,.999*m.u_ext,n)
        for u in us:
            try:rows.append(dict(**critical(name,float(u)),status="ok"))
            except Exception as e:rows.append(dict(model=name,u=u,status="failed",error=str(e)))
    return pd.DataFrame(rows)

def run(out,n=501):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    coarse=atlas(n);fine=atlas(2*n-1)
    coarse.to_csv(out/"static_atlas.csv",index=False);fine.to_csv(out/"static_refined.csv",index=False)
    errors=[]
    for name,m in MODELS.items():
        for u in ([0.] if name=="schwarzschild" else np.linspace(0,.999*m.u_ext,101)):
            a=critical(name,float(u));k,x=independent_max(name,float(u))
            errors.append(dict(model=name,u=u,delta_C=abs(k-a["C_norm"]),delta_r=abs(x-a["r_star"])))
    solvers=pd.DataFrame(errors);solvers.to_csv(out/"solver_comparison.csv",index=False)
    legacy=[]
    for name in ["hayward","bardeen"]:
        for _,row in pd.read_csv("Results/master_"+name+"_atlas.csv").iterrows():
            a=critical(name,float(row.u))
            legacy.append(dict(model=name,u=row.u,old_C_norm=row.Ccrit_over_CR,new_C_norm=a["C_norm"],
                delta_C=abs(a["C_norm"]-row.Ccrit_over_CR),delta_r_star=abs(a["r_star"]-row.x_star),
                delta_r_outer=abs(a["r_outer"]-row.x_plus),legacy_tail_ratio=row.tail_over_Ccrit))
    legacy=pd.DataFrame(legacy);legacy.to_csv(out/"legacy_comparison.csv",index=False)
    edge=[]
    for name in ["hayward","bardeen","reissner_nordstrom","dymnikova","simpson_visser"]:
        m=MODELS[name]
        for f in np.geomspace(1e-2,1e-8,31):
            u=m.u_ext*(1-f);a=critical(name,u)
            t=m.u_ext**2-u*u
            edge.append(dict(model=name,t=t,u=u,C_norm=a["C_norm"],C_over_sqrt_t=a["C_norm"]/math.sqrt(t)))
    edge=pd.DataFrame(edge);edge.to_csv(out/"extremal_scaling.csv",index=False)
    series=[]
    for t in np.geomspace(1e-2,1e-8,41):
        u=math.sqrt(U0**2-t)
        for name in ["hayward","bardeen"]:
            a=critical(name,u)["C_norm"]
            if name=="hayward":b=(16*math.pi/3*math.sqrt(t)+3*math.pi*t**1.5-99*math.pi/32*t**2.5)/C0
            else:b=(16*math.sqrt(6)*math.pi/9*math.sqrt(t)+21*math.sqrt(6)*math.pi/8*t**1.5-13689*math.sqrt(6)*math.pi/2048*t**2.5)/C0
            series.append(dict(model=name,t=t,C_norm=a,series=b,relative_error=abs(a-b)/a))
    pd.DataFrame(series).to_csv(out/"extremal_series.csv",index=False)
    mp_rows=[]
    for name,m in MODELS.items():
        if name=="compact_core":continue
        for u in ([0.] if name=="schwarzschild" else [.1*m.u_ext,.5*m.u_ext,.9*m.u_ext,.999*m.u_ext]):
            mp_rows.append(replicate(name,u))
    mp_rows=pd.DataFrame(mp_rows);mp_rows.to_csv(out/"precision.csv",index=False)
    cases=[("schwarzschild",0.)]+[(name,f*m.u_ext) for name,m in MODELS.items() if name!="schwarzschild" for f in [.25,.75,.95]]
    cases=list(dict.fromkeys(cases+[("simpson_visser",1.5),("simpson_visser",1.8)]))
    tails=pd.DataFrame([row for name,u in cases for row in family(name,u)])
    tails.to_csv(out/"turning_families.csv",index=False)
    quad=[]
    for name,u in [("schwarzschild",0.),("hayward",.6),("bardeen",.6),("dymnikova",.9),("simpson_visser",1.5),("reissner_nordstrom",.9)]:
        for d in [1e-5,1e-8]:
            mpv=replicate_branch(name,u,d);f=convergence(name,u,d)
            quad.append(dict(**mpv,delta_v=abs(mpv["v"]-f["v"])/(1+abs(mpv["v"])),
                    delta_V=abs(mpv["V"]-f["V"])/(1+abs(mpv["V"]))))
    quad=pd.DataFrame(quad);quad.to_csv(out/"quadrature_comparison.csv",index=False)
    rot=[]
    for a in [0.,.2,.5,.7,.9,.95,.99]:
        for model in ["kerr","kerr_newman","kerr_hayward"]:
            us=[0.] if model=="kerr" else [f*(math.sqrt(1-a*a) if model=="kerr_newman" else cap(a)) for f in [.25,.5,.75,.9]]
            for u in us:
                try:
                    low=stationary(a,u,model,4,96);high=stationary(a,u,model,8,192)
                    rot.append(dict(**high,mode_difference=abs(high["C_norm"]-low["C_norm"])))
                except Exception as e:rot.append(dict(model=model,a=a,u=u,status="failed",error=str(e)))
    rot=pd.DataFrame(rot);rot.to_csv(out/"rotating_trials.csv",index=False)
    thermo=pd.DataFrame([horizon_thermo(name,float(u)) for name,m in MODELS.items()
        for u in ([0.] if name=="schwarzschild" else np.linspace(0,.99*m.u_ext,101))])
    thermo.to_csv(out/"thermodynamics.csv",index=False)
    pd.DataFrame([dict(M0=1.,Mprime=r,duration=1.,V=linear_mass(1.,r,1.),
        status="prescribed Vaidya tube, not maximal") for r in [-.1,-.05,-.01,0,.01,.05,.1]]).to_csv(out/"vaidya_trials.csv",index=False)
    pd.DataFrame([clock(m*9.135e37) for m in [6.3,21.2,4.3e6,6.5e9,6.6e10]]).to_csv(out/"clock_conjecture.csv",index=False)
    gauge=pd.DataFrame(gauge_audit());gauge.to_csv(out/"radial_gauge.csv",index=False)
    asym=pd.DataFrame(asymptotic_audit());asym.to_csv(out/"turning_exponents.csv",index=False)
    commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
    pd.DataFrame([record(name,.5*m.u_ext,10.,commit) for name,m in MODELS.items()]).to_csv(out/"interop_partial_records.csv",index=False)
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+".png"),dpi=200);fig.savefig(out/(name+".pdf"));plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,g in fine.groupby("model"):ax.plot(g.u,g.C_norm,label=name)
    ax.set(xlabel="Model parameter u/M (matching radius for compact core)",ylabel="Ccrit / Schwarzschild rate",title="Static restricted growth atlas");ax.legend(fontsize=8);save(fig,"static_growth")
    fig,ax=plt.subplots(figsize=(8,5));u=np.linspace(0,U0*(1-1e-7),501)
    ax.plot(u,[critical("bardeen",float(p))["C_norm"]/critical("hayward",float(p))["C_norm"] for p in u])
    ax.axhline(math.sqrt(2/3),ls="--",label="Extremal limit");ax.set(xlabel="Equal normalized parameter u",ylabel="Bardeen / Hayward",title="Strict comparative ordering");ax.legend();save(fig,"ordering")
    fig,ax=plt.subplots(figsize=(8,5))
    for name,g in edge.groupby("model"):ax.loglog(g.t,g.C_norm,label=name)
    ax.set(xlabel="Extremal distance t = u_ext² − u²",ylabel="Normalized critical growth",title="Near-extremal scaling");ax.legend(fontsize=8);save(fig,"extremal_scaling")
    fig,ax=plt.subplots(figsize=(8,5))
    for (name,u),g in tails.groupby(["model","u"]):
        if name=="schwarzschild" or (name=="simpson_visser" and abs(u-1.5)<1e-12):ax.loglog(g.delta,g.v,label=f"{name} u={u:g}")
    ax.set(xlabel="Relative critical momentum deficit",ylabel="Dimensionless advanced time interval",title="Logarithmic versus quartic turning-point divergence");ax.legend();save(fig,"turning_asymptotic")
    fig,ax=plt.subplots(figsize=(8,5))
    for name,g in rot[rot.status!="failed"].groupby("model"):ax.scatter(g.a,g.C_norm,label=name,s=14)
    ax.set(xlabel="Spin a/M",ylabel="Normalized stationary trial rate",title="Rotating restricted trial families");ax.legend();save(fig,"rotation")
    last=tails.groupby(["model","u"]).tail(1)
    report=dict(commit=commit,static_rows=len(coarse),refined_rows=len(fine),
        static_failures=int((coarse.status!="ok").sum()+(fine.status!="ok").sum()),
        solver_comparisons=len(solvers),max_solver_delta_C=float(solvers.delta_C.max()),
        legacy_rows=len(legacy),max_legacy_delta_C=float(legacy.delta_C.max()),
        max_legacy_delta_r_star=float(legacy.delta_r_star.max()),
        precision_rows=len(mp_rows),max_precision_delta_C=float(mp_rows.delta_C.max()),
        tail_rows=len(tails),tail_cases=len(cases),max_quadrature_error=float(tails.quad_error.max()),
        max_last_secant_error=float(abs(last.secant_over_Ccrit-1).max()),
        independent_quad_cases=len(quad),max_independent_quad_error=float(quad[["delta_v","delta_V"]].max().max()),
        rotating_rows=len(rot),rotating_failures=int((rot.status=="failed").sum()),max_rotating_mode_difference=float(rot.mode_difference.max()),
        extremal_ratio=float(critical("bardeen",U0*(1-1e-8))["C_norm"]/critical("hayward",U0*(1-1e-8))["C_norm"]),
        gauge_cases=len(gauge),max_gauge_error=float(gauge.error.max()),
        quartic_exponent=float(asym.iloc[-1].quartic_exponent),log_coefficient_relative_error=float(asym.iloc[-1].log_coefficient_error),
        status="numerical and analytic internal review; no global maximality or quantum saturation claim")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["static_failures"] or report["rotating_failures"] or max(report["max_solver_delta_C"],report["max_legacy_delta_C"],report["max_precision_delta_C"])>1e-7 or report["max_quadrature_error"]>1e-5 or report["max_independent_quad_error"]>1e-5 or report["max_last_secant_error"]>.01 or report["max_rotating_mode_difference"]>1e-4 or report["max_gauge_error"]>1e-7 or abs(report["quartic_exponent"]+.25)>.01 or report["log_coefficient_relative_error"]>.01:raise SystemExit("scientific validation gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--n",type=int,default=501);a=p.parse_args();run(a.output,a.n)
