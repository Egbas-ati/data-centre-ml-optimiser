import sys, numpy as np, pytest
sys.path.insert(0,"src")
from dcml.model import *
from dcml.ml import forecast_models, anomaly_detection, predictive_maintenance
cfg=Config()
def test_cop_bounds(): assert 2<=chiller_cop(30,0.7)<=8.5
def test_cop_falls_with_ambient(): assert chiller_cop(5)>chiller_cop(30)
def test_free_cooling_cold(): assert free_cooling_fraction(2)>0.9
def test_free_cooling_hot(): assert free_cooling_fraction(32)<0.1
def test_liquid_cop(): assert liquid_cop(10)>liquid_cop(30)>=6
def test_ups_peak(): assert ups_efficiency(0.65)>ups_efficiency(0.1)
def test_fan_cube(): assert abs(fan_power_mw(0.5)/fan_power_mw(1.0)-0.125)<1e-9
def test_rc_heats_without_cooling(): assert rc_thermal_step(24,15,0,10)>24
def test_rc_cools(): assert rc_thermal_step(28,5,12,10)<28
def test_zonal_hotspot(): 
    z=zonal_airflow(22,[2.5]*6); assert z["hotspot_c"]>22 and len(z["inlet_c"])==6
def test_zonal_ashrae(): assert zonal_airflow(20,[1.5]*6)["ashrae_a1_ok"]
def test_synthetic_deterministic():
    a,b=synthetic_year(cfg,500),synthetic_year(cfg,500); assert np.allclose(a["it_mw"],b["it_mw"])
def test_balance_total_gt_it():
    b=hourly_balance(cfg,synthetic_year(cfg,1000)); assert np.all(b["total_mw"]>b["it_mw"])
def test_pue_range(): assert 1.03<annual_kpis(cfg)["pue"]<1.45
def test_liquid_improves_pue():
    assert annual_kpis(Config(liquid_fraction=0.9))["pue"]<annual_kpis(Config(liquid_fraction=0.0))["pue"]
def test_cru_gap():
    k=annual_kpis(cfg); assert abs(k["cru_gap_mwh"]-0.4*k["total_mwh"])<1
def test_cue_wue_positive():
    k=annual_kpis(cfg); assert k["cue_kg_per_kwh_it"]>0 and k["wue"]>0
def test_battery_dp_value():
    s=synthetic_year(cfg,168); r=battery_dp(s["price"],s["carbon_g_kwh"],cfg)
    assert r["net_value_eur"]>=0 and r["soc_mwh"].min()>=0.99 and r["soc_mwh"].max()<=9.01
def test_battery_dp_cycles(): 
    s=synthetic_year(cfg,168); assert battery_dp(s["price"],s["carbon_g_kwh"],cfg)["cycles"]>=0
def test_shift_preserves_energy():
    s=synthetic_year(cfg,720); r=shift_workload(s["it_mw"],s["carbon_g_kwh"])
    assert r["energy_preserved"] and r["moved_mwh"]>0
def test_shift_saves_carbon():
    s=synthetic_year(cfg,720); assert shift_workload(s["it_mw"],s["carbon_g_kwh"])["co2_saved_t"]>0
def test_controllers():
    s=synthetic_year(cfg,720)
    for p in ["rule","mpc","qlearning"]:
        r=simulate_controller(cfg,s,p,360); assert r["cooling_mwh"]>0 and r["max_temp_c"]<45
def test_mpc_not_worse_than_rule_much():
    s=synthetic_year(cfg,720)
    assert simulate_controller(cfg,s,"mpc",360)["cooling_mwh"]<=simulate_controller(cfg,s,"rule",360)["cooling_mwh"]*1.05
def test_monte_carlo_order():
    r=monte_carlo(cfg,n=25); a=r["pue_p10_p50_p90"]; assert a[0]<=a[1]<=a[2]
def test_sensitivity_signs():
    s=sensitivity(cfg); assert s["liquid_fraction+0.2"]<0<s["liquid_fraction-0.2"]
def test_forecast_metrics():
    r=forecast_models(cfg,hours=24*90)
    assert r["gradient_boosting"]["r2"]>0.7 and r["random_forest"]["mae_mw"]>0
def test_forecast_beats_persistence():
    r=forecast_models(cfg,hours=24*90)
    assert r["gradient_boosting"]["mae_mw"]<r["persistence_baseline"]["mae_mw"]
def test_anomaly():
    r=anomaly_detection(cfg,hours=24*60); assert r["recall"]>0.3 and r["detected"]>0
def test_rul():
    r=predictive_maintenance(); assert r["mae_months"]>0 and abs(sum(r["feature_importance"].values())-1)<1e-6
def test_dublin_temps(): assert len(DUBLIN_MONTHLY_T)==12 and 9<DUBLIN_MONTHLY_T.mean()<10.5
def test_peak(): assert annual_kpis(cfg)["peak_mw"]>cfg.it_mw*0.7
