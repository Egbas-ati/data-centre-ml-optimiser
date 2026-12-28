"""Data Centre ML Optimiser — engineering + ML screening model.

Provenance: Dublin monthly temperatures are published Met Eireann 1991-2020
averages; grid carbon SEAI/EPA 2024; CRU policy Dec 2025 (docs/data_sources.md).
Hourly load/price/carbon/telemetry are SYNTHETIC (seeded) for algorithm
demonstration. All outputs are CALCULATED screening estimates — not a real
plant, not CFD, not MEP design or compliance advice.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

# Published Met Eireann Dublin Airport 1991-2020 monthly mean degC
DUBLIN_MONTHLY_T = np.array([5.2,5.6,7.2,9.1,11.9,14.4,15.8,15.4,13.4,10.4,7.5,5.6])
GRID_G_PER_KWH = 226.3          # SEAI 2024 provisional (published)
DIESEL_KG_PER_L = 2.682         # published factor via EPA filing
CRU_RENEWABLE_SHARE = 0.80      # CRU Dec 2025 decision (published policy)

@dataclass
class Config:
    it_mw: float = 20.0
    utilisation: float = 0.75
    liquid_fraction: float = 0.70      # share of IT heat captured by liquid loop (assumed)
    supply_temp_c: float = 24.0        # assumed setpoint
    ups_rated_mw: float = 24.0
    battery_mw: float = 5.0
    battery_mwh: float = 10.0
    renewable_share: float = 0.40
    price_eur_mwh: float = 160.0
    carbon_price_eur_t: float = 80.0
    wue_l_per_kwh_it: float = 0.35     # assumed, liquid+adiabatic screening
    seed: int = 42

# ---------- component curves (assumed, documented) ----------
def chiller_cop(t_out: float, plr: float = 0.7) -> float:
    """Quadratic COP curve in ambient temp & part-load ratio, clipped."""
    cop = 7.2 - 0.14*t_out - 0.0022*t_out**2 + 1.6*plr - 1.5*plr**2
    return float(np.clip(cop, 2.0, 8.5))

def free_cooling_fraction(t_out: float, supply_c: float = 24.0) -> float:
    """Logistic economiser fraction: full free cooling well below supply temp."""
    return float(1.0/(1.0+math.exp((t_out-(supply_c-6.0))/2.5)))

def liquid_cop(t_out: float) -> float:
    """Warm-water liquid loop + dry cooler effective COP (assumed curve)."""
    return float(np.clip(18.0-0.35*max(t_out-12.0,0.0), 6.0, 18.0))

def ups_efficiency(load_fraction: float) -> float:
    """Double-conversion UPS efficiency curve (assumed), peak ~97%."""
    lf = float(np.clip(load_fraction,0.02,1.0))
    return float(np.clip(0.965 - 0.10*(lf-0.65)**2 - 0.012/max(lf,0.05)*0.1, 0.88, 0.972))

def fan_power_mw(airflow_fraction: float, rated_mw: float = 0.45) -> float:
    """CRAH fan affinity (cube) law."""
    return rated_mw * float(np.clip(airflow_fraction,0,1.2))**3

# ---------- thermal RC + zonal airflow surrogate ----------
def rc_thermal_step(t_zone, q_it_mw, q_cool_mw, t_out, dt_h=1.0,
                    capacitance_mwh_per_k=5.0, tau_h=160.0):
    """Lumped RC zone: C dT/dt = Qit - Qcool + (Tout-T)/R, tau=R*C."""
    dT = dt_h*((q_it_mw-q_cool_mw)/capacitance_mwh_per_k + (t_out-t_zone)/tau_h)
    return t_zone + dT

# Recirculation matrix (assumed): zone i inlet gets share of exhaust from zone j
RECIRC = np.array([
 [0.10,0.04,0.02,0.01,0.00,0.00],[0.05,0.11,0.04,0.02,0.01,0.00],
 [0.02,0.05,0.12,0.04,0.02,0.01],[0.01,0.02,0.05,0.12,0.04,0.02],
 [0.00,0.01,0.02,0.05,0.11,0.04],[0.00,0.00,0.01,0.02,0.05,0.10]])

def zonal_airflow(supply_c, zone_loads_mw, airflow_m3s_per_zone=140.0):
    """CFD-INSPIRED zonal surrogate (NOT CFD): rack delta-T + recirculation."""
    rho_cp = 1.2*1005/1e6  # MW per (m3/s * K)
    exhaust = supply_c + np.asarray(zone_loads_mw)/(rho_cp*airflow_m3s_per_zone)
    inlet = supply_c + RECIRC @ (exhaust-supply_c)
    return {"inlet_c": inlet, "exhaust_c": exhaust,
            "hotspot_c": float(inlet.max()), "hotspot_index": float(inlet.max()-inlet.mean()),
            "ashrae_a1_ok": bool(inlet.max() <= 27.0)}  # ASHRAE A1 recommended max inlet

# ---------- synthetic hourly series (seeded, labelled synthetic) ----------
def synthetic_year(cfg: Config, hours=8760):
    rng = np.random.default_rng(cfg.seed)
    t = np.arange(hours); month = (t//730) % 12; hour = t % 24
    t_out = DUBLIN_MONTHLY_T[month] + 2.6*np.sin((hour-9)/24*2*np.pi) + rng.normal(0,1.6,hours)
    util = np.clip(cfg.utilisation + 0.10*np.sin((hour-14)/24*2*np.pi)
                   + 0.05*np.sin(t/24/7*2*np.pi) + rng.normal(0,0.025,hours), 0.35, 0.98)
    it_mw = cfg.it_mw*util
    wind = np.clip(0.42+0.28*np.sin(t/97.0)+rng.normal(0,0.14,hours),0,1)  # synthetic renewable availability
    price = np.clip(cfg.price_eur_mwh*(1.25-0.75*wind)+28*np.sin((hour-18)/24*2*np.pi)+rng.normal(0,14,hours),-20,420)
    carbon = np.clip(GRID_G_PER_KWH*(1.45-1.05*wind)+rng.normal(0,16,hours),25,520)  # g/kWh synthetic hourly around published annual
    return dict(t=t,hour=hour,t_out=t_out,it_mw=it_mw,wind=wind,price=price,carbon_g_kwh=carbon)

def hourly_balance(cfg: Config, s=None, supply_c=None):
    s = s or synthetic_year(cfg); supply = cfg.supply_temp_c if supply_c is None else supply_c
    it, tout = s["it_mw"], s["t_out"]
    q_liq, q_air = it*cfg.liquid_fraction, it*(1-cfg.liquid_fraction)
    fc = np.array([free_cooling_fraction(x,supply) for x in tout])
    cop_ch = np.array([chiller_cop(x,0.7) for x in tout])
    cop_liq = np.array([liquid_cop(x) for x in tout])
    cool = q_liq/cop_liq + q_air*((1-fc)/cop_ch + fc/14.0) + fan_power_mw(0.85)*(it/cfg.it_mw)
    ups_loss = it*(1/np.array([ups_efficiency(x/cfg.ups_rated_mw) for x in it])-1)
    aux = 0.012*it + 0.05
    total = it + cool + ups_loss + aux
    return dict(it_mw=it,cooling_mw=cool,ups_loss_mw=ups_loss,aux_mw=aux,total_mw=total,
                pue_hourly=total/it,t_out=tout,price=s["price"],carbon_g_kwh=s["carbon_g_kwh"],wind=s["wind"])

def annual_kpis(cfg: Config, bal=None):
    b = bal or hourly_balance(cfg); h=len(b["it_mw"]); scale=8760/h
    it_e, tot_e = b["it_mw"].sum()*scale, b["total_mw"].sum()*scale
    # market-based: renewable share zero-carbon PPA; location-based uses hourly carbon
    co2_loc = float((b["total_mw"]*b["carbon_g_kwh"]).sum()*scale/1000)  # MWh*g/kWh -> t
    co2_mkt = co2_loc*(1-cfg.renewable_share)
    water_m3 = it_e*1000*cfg.wue_l_per_kwh_it/1000
    cost = float((b["total_mw"]*b["price"]).sum()*scale)
    return dict(it_mwh=float(it_e),total_mwh=float(tot_e),pue=float(tot_e/it_e),
        wue=float(water_m3*1000/(it_e*1000)),cue_kg_per_kwh_it=float(co2_mkt*1000/(it_e*1000)),
        co2_location_t=co2_loc,co2_market_t=float(co2_mkt),water_m3=float(water_m3),
        energy_cost_eur=cost,cooling_mwh=float(b["cooling_mw"].sum()*scale),
        cru_gap_mwh=float(max(CRU_RENEWABLE_SHARE-cfg.renewable_share,0)*tot_e),
        peak_mw=float(b["total_mw"].max()))

# ---------- battery DP optimisation ----------
def battery_dp(price, carbon_g_kwh, cfg: Config, dt_h=1.0, soc_steps=21, carbon_weight=1.0):
    """Exact DP over discretised SOC minimising energy+carbon cost. Returns schedule & saving vs no battery."""
    n=len(price); socs=np.linspace(0.1,0.9,soc_steps)*cfg.battery_mwh
    eff=0.94; cost=np.full((n+1,soc_steps),np.inf); cost[n,:]=0.0; nxt=np.zeros((n,soc_steps),dtype=int)
    # effective price EUR/MWh incl carbon
    eff_price=np.asarray(price)+carbon_weight*cfg.carbon_price_eur_t*np.asarray(carbon_g_kwh)/1000.0
    for t in range(n-1,-1,-1):
        for i,soc in enumerate(socs):
            for j,nsoc in enumerate(socs):
                d=nsoc-soc
                if d>cfg.battery_mw*dt_h*eff+1e-9 or -d>cfg.battery_mw*dt_h/eff+1e-9: continue
                grid = d/eff if d>0 else d*eff   # + import charge, - export discharge
                c = grid*eff_price[t] + 25.0*abs(d) + cost[t+1,j]  # degradation EUR/MWh throughput
                if c<cost[t,i]: cost[t,i]=c; nxt[t,i]=j
    i=int(np.argmin(np.abs(socs-0.5*cfg.battery_mwh))); path=[i]
    for t in range(n): i=int(nxt[t,i]); path.append(i)
    soc_path=socs[path]; grid=np.diff(soc_path); grid=np.where(grid>0,grid/eff,grid*eff)
    return dict(soc_mwh=soc_path,grid_mwh=grid,net_value_eur=float(-cost[0,path[0]]),
                cycles=float(np.abs(np.diff(soc_path)).sum()/(2*cfg.battery_mwh)))

# ---------- workload shifting / carbon-aware scheduling ----------
def shift_workload(load_mw, carbon_g_kwh, deferrable=0.18, window_h=12):
    """Greedy: move deferrable energy from highest- to lowest-carbon hours in window, energy preserved."""
    load=np.array(load_mw,dtype=float); out=load.copy(); moved=0.0
    for start in range(0,len(load)-window_h,window_h):
        seg=slice(start,start+window_h); idx=np.argsort(carbon_g_kwh[seg])
        hi,lo=idx[-3:],idx[:3]
        for h,l in zip(hi,lo):
            amt=min(deferrable*load[start+h],0.25*load[start+l])
            out[start+h]-=amt; out[start+l]+=amt; moved+=amt
    co2_before=float((load*carbon_g_kwh).sum()/1000); co2_after=float((out*carbon_g_kwh).sum()/1000)
    return dict(load_mw=out,moved_mwh=float(moved),co2_before_t=co2_before,co2_after_t=co2_after,
                co2_saved_t=co2_before-co2_after,energy_preserved=bool(abs(out.sum()-load.sum())<1e-6))

# ---------- controllers: rule-based vs MPC vs Q-learning ----------
def _cooling_mw(cfg,it,t_out,supply):
    fc=free_cooling_fraction(t_out,supply)
    return it*cfg.liquid_fraction/liquid_cop(t_out)+it*(1-cfg.liquid_fraction)*((1-fc)/chiller_cop(t_out)+fc/14.0)+fan_power_mw(0.85)*it/cfg.it_mw

def simulate_controller(cfg, s, policy="rule", hours=720):
    """Zone temp via RC model; actions = supply setpoint. Reward penalises energy + >27C inlet proxy."""
    t_zone, energy, viol, temps = 24.0, 0.0, 0, []
    qtab={}
    if policy=="qlearning":  # tabular Q-learning, RL-style, trained on simulator episodes
        rng=np.random.default_rng(7); actions=[20,22,24,26]
        for ep in range(60):
            tz=24.0
            for t in range(168):
                st=(int(np.clip((tz-18)//2,0,6)), int(s["t_out"][t]//6))
                a=int(rng.integers(4)) if rng.random()<max(0.05,0.4-ep*0.006) else int(np.argmax(qtab.get(st,np.zeros(4))))
                cool=_cooling_mw(cfg,s["it_mw"][t],s["t_out"][t],actions[a])
                q_cool=s["it_mw"][t]*(0.88+0.035*(24-actions[a]))  # colder supply removes more heat
                tz2=rc_thermal_step(tz,s["it_mw"][t],q_cool,s["t_out"][t])
                r=-(cool*10+max(tz2-27,0)*80+max(18-tz2,0)*20)
                st2=(int(np.clip((tz2-18)//2,0,6)),int(s["t_out"][t]//6))
                q=qtab.setdefault(st,np.zeros(4)); q[a]+=0.25*(r+0.95*np.max(qtab.get(st2,np.zeros(4)))-q[a]); tz=tz2
    for t in range(hours):
        it,tout=s["it_mw"][t],s["t_out"][t]
        if policy=="rule": supply=22.0
        elif policy=="mpc":
            best=None
            for supply in [20,22,24,26,27]:
                tz,score=t_zone,0.0
                for k in range(6):  # 6h lookahead MPC
                    kk=min(t+k,hours-1); c=_cooling_mw(cfg,s["it_mw"][kk],s["t_out"][kk],supply)
                    tz=rc_thermal_step(tz,s["it_mw"][kk],s["it_mw"][kk]*(0.88+0.035*(24-supply)),s["t_out"][kk])
                    score+=c*10+max(tz-27,0)*80
                if best is None or score<best[0]: best=(score,supply)
            supply=best[1]
        elif policy=="qlearning":
            st=(int(np.clip((t_zone-18)//2,0,6)),int(tout//6))
            supply=[20,22,24,26][int(np.argmax(qtab.get(st,np.zeros(4))))]
        else: raise ValueError(policy)
        energy+=_cooling_mw(cfg,it,tout,supply)
        t_zone=rc_thermal_step(t_zone,it,it*(0.88+0.035*(24-supply)),tout)
        temps.append(t_zone); viol+=int(t_zone>27)
    return dict(policy=policy,cooling_mwh=float(energy),violations_h=int(viol),
                max_temp_c=float(max(temps)),mean_temp_c=float(np.mean(temps)))

def monte_carlo(cfg: Config, n=500):
    rng=np.random.default_rng(3); base=annual_kpis(cfg); pues=[]; costs=[]
    for _ in range(n):
        c=Config(it_mw=cfg.it_mw,utilisation=float(np.clip(rng.normal(cfg.utilisation,0.06),0.4,0.95)),
                 liquid_fraction=float(np.clip(rng.normal(cfg.liquid_fraction,0.12),0,1)),
                 renewable_share=float(np.clip(rng.normal(cfg.renewable_share,0.12),0,1)),
                 price_eur_mwh=float(rng.normal(cfg.price_eur_mwh,35)),seed=int(rng.integers(1e6)))
        k=annual_kpis(c); pues.append(k["pue"]); costs.append(k["energy_cost_eur"]/1e6)
    q=lambda a:[float(x) for x in np.percentile(a,[10,50,90])]
    return dict(pue_p10_p50_p90=q(pues),cost_eur_m_p10_p50_p90=q(costs),base_pue=base["pue"])

def sensitivity(cfg: Config):
    base=annual_kpis(cfg)["pue"]; out={}
    for name,kw in [("liquid_fraction+0.2",dict(liquid_fraction=min(cfg.liquid_fraction+0.2,1))),
                    ("liquid_fraction-0.2",dict(liquid_fraction=max(cfg.liquid_fraction-0.2,0))),
                    ("utilisation+0.15",dict(utilisation=min(cfg.utilisation+0.15,0.98))),
                    ("supply+3C",dict(supply_temp_c=cfg.supply_temp_c+3)),
                    ("supply-3C",dict(supply_temp_c=cfg.supply_temp_c-3))]:
        c=Config(**{**cfg.__dict__,**kw}); out[name]=annual_kpis(c)["pue"]-base
    return out
