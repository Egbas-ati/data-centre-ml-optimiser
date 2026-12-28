import sys, json
sys.path.insert(0,"src")
from dcml.model import *
from dcml.ml import forecast_models, anomaly_detection, predictive_maintenance
cfg=Config(); s=synthetic_year(cfg); bal=hourly_balance(cfg,s); k=annual_kpis(cfg,bal)
dp=battery_dp(s["price"][:168],s["carbon_g_kwh"][:168],cfg)
shift=shift_workload(s["it_mw"],s["carbon_g_kwh"])
ctrl={p:simulate_controller(cfg,s,p,720) for p in ["rule","mpc","qlearning"]}
out=dict(kpis=k,battery_dp_7d={x:dp[x] for x in ["net_value_eur","cycles"]},
 workload_shift={x:shift[x] for x in ["moved_mwh","co2_saved_t"]},
 controllers=ctrl,forecast=forecast_models(cfg),anomaly=anomaly_detection(cfg),
 rul=predictive_maintenance(),monte_carlo=monte_carlo(cfg,300),sensitivity=sensitivity(cfg),
 zonal={x:(zonal_airflow(22,[2.5]*6)[x].tolist() if hasattr(zonal_airflow(22,[2.5]*6)[x],"tolist") else zonal_airflow(22,[2.5]*6)[x]) for x in ["inlet_c","hotspot_c","hotspot_index","ashrae_a1_ok"]})
print(json.dumps(out,indent=1))
open("sample_data/metrics.json","w").write(json.dumps(out,indent=1))
