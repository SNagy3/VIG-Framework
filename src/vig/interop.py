"""BHCodex draft schema; VIG-side record, no upstream writes."""
from .geometry import critical
def record(name,u,M_msun,commit):
    if M_msun<=0 or not commit:raise ValueError("invalid provenance")
    f=critical(name,u);rg=1.3271244e20*M_msun/299792458.**2;tg=rg/299792458.
    return dict(schema_version="1.0.0",model=name,mass_msun=M_msun,spin_a=0.,spin_known=True,
        deformation_u_over_M=u,C_norm=f["C_norm"],Ccrit_over_CR=f["C_norm"],Ccrit_geometric_m2=f["Ccrit"]*rg**2,
        volume_rate_m3_per_s=f["Ccrit"]*rg**3/tg,volume_prescription="restricted_constant_radius",
        source_commit=commit,quantity_origin="computed_geometry",status="partial_VIG_record",
        K_norm=None,exterior_quantity_status="not computed by VIG")
