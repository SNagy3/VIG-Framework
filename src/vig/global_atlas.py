import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from .global_nec import *
from .nec_certificate import certify
def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=pd.DataFrame([audit(e) for e in [-1e-7,0.,1e-7]])
    a.to_csv(out/"stress.csv",index=False)
    rows=[]
    for e in [-1e-7,1e-7]:
        for f in np.linspace(.05,.98,21):
            z=f*W(RS);x=curve(z,e);y=curve(z)
            rows.append(dict(e=e,z=z,error=float(np.max(abs(x-y)/(1+abs(y))))))
    b=pd.DataFrame(rows);b.to_csv(out/"equivalence.csv",index=False)
    certificate=certify();(out/"nec_certificate.json").write_text(json.dumps(certificate,indent=2))
    report=dict(certificate=certificate,baseline_bounds=baseline_bounds(),curve_cases=len(b),max_error=float(b.error.max()),
        sampled_min_radial=float(a.min_radial.min()),sampled_min_tangential=float(a.min_tangential.min()),
        scope="analytic baseline NEC and continuity existence; finite interval certified; numerical curve checks sampled, singular center, no matter Lagrangian")
    (out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if min(baseline_bounds().values())<=0 or report["sampled_min_radial"]< -1e-12 or report["sampled_min_tangential"]<=0 or report["max_error"]>1e-7:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
