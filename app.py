import sys; sys.path.insert(0,"src")
import streamlit as st, plotly.express as px, pandas as pd
from dcml.model import *
from dcml.ml import forecast_models, anomaly_detection, predictive_maintenance
st.set_page_config(page_title="Data Centre ML Optimiser",layout="wide")
st.title("Data Centre ML Optimiser — Dublin")
st.caption("Screening model. Synthetic hourly telemetry; published Met Eireann/SEAI/CRU anchors. Not CFD, not a real plant, not compliance advice.")
c=Config(it_mw=st.sidebar.slider("IT MW",5,60,20),utilisation=st.sidebar.slider("Utilisation",0.4,0.95,0.75),
 liquid_fraction=st.sidebar.slider("Liquid fraction",0.0,1.0,0.7),renewable_share=st.sidebar.slider("Renewable share",0.0,1.0,0.4))
s=synthetic_year(c); b=hourly_balance(c,s); k=annual_kpis(c,b)
cols=st.columns(5)
for col,(lab,val) in zip(cols,[("PUE",f"{k['pue']:.3f}"),("WUE L/kWh",f"{k['wue']:.2f}"),("CUE kg/kWh IT",f"{k['cue_kg_per_kwh_it']:.3f}"),("Total MWh/yr",f"{k['total_mwh']:,.0f}"),("CRU gap MWh",f"{k['cru_gap_mwh']:,.0f}")]): col.metric(lab,val)
df=pd.DataFrame({"hour":range(720),"IT MW":b["it_mw"][:720],"Total MW":b["total_mw"][:720],"Cooling MW":b["cooling_mw"][:720]})
st.plotly_chart(px.line(df,x="hour",y=["IT MW","Total MW","Cooling MW"]),use_container_width=True)
st.subheader("Controllers (720 h)"); st.dataframe(pd.DataFrame([simulate_controller(c,s,p,720) for p in ["rule","mpc","qlearning"]]))
if st.button("Run ML (forecast / anomaly / RUL)"):
    st.json({"forecast":forecast_models(c),"anomaly":anomaly_detection(c),"rul":predictive_maintenance()})
