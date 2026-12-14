"""Local VIG research laboratory; not an observational application."""
import numpy as np
import pandas as pd
import streamlit as st
from vig.geometry import MODELS,critical
from vig.slices import family
from vig.rotating import stationary,cap
from vig.thermodynamics import horizon_thermo,clock
from vig.dynamics import linear_mass
st.set_page_config(page_title="VIG Interior Laboratory",layout="wide")
st.title("Verum Interior Gauge | Interior Laboratory")
st.caption("Alpha.3 research prototype. G=c=M=1 for geometric calculations; restricted volume, not global maximality.")
panel=st.sidebar.radio("Research track",["Static geometry","Turning families","Rotating geometry","Thermodynamics","Time-dependent trials","Universal Clock","Inverse geometry","Scientific documentation"])
def table(df,name):
    st.dataframe(df,hide_index=True);st.download_button("Download CSV",df.to_csv(index=False),name+".csv","text/csv")
try:
    if panel in ["Static geometry","Turning families","Thermodynamics"]:
        name=st.selectbox("Metric family",list(MODELS))
        u=st.slider("Fraction of model parameter cap",0.,.99,.5)*MODELS[name].u_ext if name!="schwarzschild" else 0.
        if panel=="Static geometry":
            st.json(critical(name,u))
            df=pd.DataFrame([critical(name,float(p)) for p in ([0.] if name=="schwarzschild" else np.linspace(0,.99*MODELS[name].u_ext,101))])
            st.line_chart(df.set_index("u")[["C_norm"]]);table(df,"geometry")
        elif panel=="Turning families":
            if st.button("Integrate turning family"):
                df=pd.DataFrame(family(name,u));st.line_chart(df.set_index("v")[["V"]]);table(df,"turning_family")
        else:
            M=st.number_input("Mass in Planck units",min_value=1.,value=10.)
            st.json(horizon_thermo(name,u,M))
    elif panel=="Rotating geometry":
        model=st.selectbox("Rotating family",["kerr","kerr_newman","kerr_hayward"])
        a=st.slider("Spin",0.,.99,.5)
        u=0. if model=="kerr" else st.slider("Fraction of deformation cap",0.,.9,.5)*(cap(a) if model=="kerr_hayward" else np.sqrt(1-a*a))
        if st.button("Optimize stationary trial"):st.json(stationary(a,u,model))
    elif panel=="Time-dependent trials":
        rate=st.slider("Prescribed mass derivative",-.1,.1,0.)
        st.json({"M0":1.,"duration":1.,"V":linear_mass(1.,rate,1.)})
        st.caption("Vaidya trial tube only, not maximal evolution or an evaporation prediction.")
    elif panel=="Universal Clock":
        M=st.number_input("Schwarzschild mass in Planck units",min_value=1.,value=100.)
        st.json(clock(M));st.warning("Conjectural ansatz; constant I is an algebraic identity, not independent validation.")
    elif panel=="Inverse geometry":
        from vig.inverse import forward,density,reconstruct,gcv
        name=st.selectbox("Reciprocal metric",["schwarzschild","hayward","bardeen","reissner_nordstrom"])
        u=0. if name=="schwarzschild" else .5*MODELS[name].u_ext
        noise=st.slider("Synthetic noise fraction",0.,.05,.01)
        if st.button("Reconstruct weighted density"):
            e=np.linspace(0,.95*critical(name,u)["W"],65);w=(e[1:]+e[:-1])/2
            y=np.array([forward(name,u,z)[0] for z in e[1:]])
            y+=noise*np.sqrt(np.mean(y*y))*np.random.default_rng(731).normal(size=len(y))
            J=reconstruct(e,y,gcv(e,y),True)
            df=pd.DataFrame({"w":w,"reconstructed":J,"reference":[density(name,u,z)[0] for z in w]})
            st.line_chart(df.set_index("w"));table(df,"inverse")
        st.caption("Synthetic fixed-C data only; no astronomical observations.")
    else:
        st.markdown("[Proofs and assumptions](https://github.com/SNagy3/VIG-Framework/blob/research/v2-foundations/docs/V2_THEOREMS.md) | [Research tracks](https://github.com/SNagy3/VIG-Framework/blob/research/v2-foundations/docs/V2_RESEARCH_TRACKS.md)")
except (ValueError,ArithmeticError) as e:st.error(str(e))
