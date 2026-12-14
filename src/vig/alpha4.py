import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .multibranch import W,first_turn,radial,pushforward,stability_bound,redistribution_audit
from .inverse import forward,cumulative_from_linear_data
from .geometry import critical
def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for z in list(np.linspace(.05,W(.25)*.99,30))+list(np.linspace(W(.25)*1.01,W(.85)*.99,30)):
        y,v,t=radial(z);yp,vp=pushforward(z)
        rows.append(dict(z=z,y=y,v=v,turn_x=t,branch="outer" if t<.25 else "deep",
            scaled_difference=max(abs(y-yp)/(1+abs(y)),abs(v-vp)/(1+abs(v)))))
    df=pd.DataFrame(rows);df.to_csv(out/"multibranch.csv",index=False)
    z=np.linspace(0,.9*critical("schwarzschild",0.)["W"],129)[1:]
    y=np.array([forward("schwarzschild",0.,x)[0] for x in z]);r,_=cumulative_from_linear_data(z,y,2.)
    tests=[]
    for e in [.0001,.001,.01]:
        yy=y+e*np.sin(np.arange(len(y)));rr,_=cumulative_from_linear_data(z,yy,2.)
        bound=stability_bound(z[-1],e,min(r.min(),rr.min()))
        tests.append(dict(noise_bound=e,error=float(abs(r-rr).max()),bound=bound))
    pd.DataFrame(tests).to_csv(out/"stability.csv",index=False)
    trade=pd.DataFrame(redistribution_audit());trade.to_csv(out/"branch_equivalence.csv",index=False)
    report=dict(redistribution_cases=len(trade),max_redistribution_error=float(trade[["curve_difference","pushforward_difference"]].max().max()),commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),cases=len(df),max_scaled_difference=float(df.scaled_difference.max()),
                stability_cases=len(tests),all_within_bound=all(t["error"]<=t["bound"] for t in tests),scope="prescribed two-maximum toy channel; no general inverse")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["max_redistribution_error"]>1e-6 or report["max_scaled_difference"]>1e-6 or not report["all_within_bound"]:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
