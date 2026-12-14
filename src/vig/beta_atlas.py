import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .physical_inverse import *
def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=pd.DataFrame([local_audit(e) for e in [-2e-6,-1e-6,0.,1e-6,2e-6]])
    a.to_csv(out/"local_nec.csv",index=False)
    rows=[]
    for e in [-1e-6,1e-6]:
        for f in np.linspace(.05,.98,21):
            z=f*W(RS);x=curve(z,e);y=curve(z,0.)
            rows.append(dict(e=e,z=z,error=float(np.max(abs(x-y)/(1+abs(y))))))
    b=pd.DataFrame(rows);b.to_csv(out/"equivalence.csv",index=False)
    report=dict(local_stress_cases=len(a),equivalence_cases=len(b),max_curve_error=float(b.error.max()),min_radial=float(a.min_radial.min()),min_tangential=float(a.min_tangential.min()),scope="sampled local strict NEC; no global admissibility")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"SHA256SUMS").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file())+"\n")
    print(json.dumps(report))
    if min(report["min_radial"],report["min_tangential"])<=0 or report["max_curve_error"]>1e-7:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
