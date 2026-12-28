"""ML: forecasting, anomaly detection, predictive maintenance (synthetic telemetry)."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score
from .model import Config, synthetic_year, hourly_balance

def _features(s, bal):
    n=len(s["it_mw"]); hour=s["hour"]
    X=np.column_stack([np.sin(hour/24*2*np.pi),np.cos(hour/24*2*np.pi),s["t_out"],s["wind"],
                       np.roll(s["it_mw"],1),np.roll(s["it_mw"],24),np.roll(bal["total_mw"],1)])
    return X[24:], bal["total_mw"][24:], s["t_out"][24:]

def forecast_models(cfg: Config, hours=24*180):
    s=synthetic_year(cfg,hours=hours); bal=hourly_balance(cfg,s)
    X,y,_=_features(s,bal); split=int(len(X)*0.8)  # chronological, no leakage shuffle
    out={}
    for name,mdl in [("gradient_boosting",GradientBoostingRegressor(n_estimators=220,max_depth=3,learning_rate=0.06,random_state=1)),
                     ("random_forest",RandomForestRegressor(n_estimators=260,max_depth=12,n_jobs=-1,random_state=1))]:
        mdl.fit(X[:split],y[:split]); pred=mdl.predict(X[split:]); yt=y[split:]
        out[name]=dict(mae_mw=float(mean_absolute_error(yt,pred)),
            rmse_mw=float(mean_squared_error(yt,pred)**0.5),r2=float(r2_score(yt,pred)),
            mape_pct=float(np.mean(np.abs(yt-pred)/yt)*100),
            feature_importance=[float(x) for x in mdl.feature_importances_])
    # persistence baseline
    pred=X[split:,6]; yt=y[split:]
    out["persistence_baseline"]=dict(mae_mw=float(mean_absolute_error(yt,pred)),r2=float(r2_score(yt,pred)))
    return out

def anomaly_detection(cfg: Config, hours=24*120, contamination=0.02):
    rng=np.random.default_rng(11); s=synthetic_year(cfg,hours=hours); bal=hourly_balance(cfg,s)
    X=np.column_stack([bal["cooling_mw"]/np.maximum(s["it_mw"],0.1),bal["pue_hourly"],bal["ups_loss_mw"]/np.maximum(s["it_mw"],0.1)])
    y=np.zeros(len(X),dtype=int); idx=rng.choice(len(X),size=int(contamination*len(X)),replace=False)
    X[idx,0]*=rng.uniform(1.5,2.4,len(idx)); X[idx,1]+=rng.uniform(0.12,0.3,len(idx)); y[idx]=1  # injected cooling faults
    split=int(len(X)*0.7)
    clf=IsolationForest(contamination=contamination,random_state=1,n_estimators=300).fit(X[:split])
    pred=(clf.predict(X[split:])==-1).astype(int); yt=y[split:]
    return dict(precision=float(precision_score(yt,pred,zero_division=0)),
                recall=float(recall_score(yt,pred,zero_division=0)),
                f1=float(f1_score(yt,pred,zero_division=0)),
                injected=int(yt.sum()),detected=int(pred.sum()))

def predictive_maintenance(n_assets=600, seed=5):
    """Synthetic fleet: RUL from age, vibration, temp, starts, load (Weibull-flavoured)."""
    rng=np.random.default_rng(seed)
    age=rng.uniform(0,9,n_assets); vib=rng.normal(2.4,0.9,n_assets)+0.35*age
    temp=rng.normal(31,4,n_assets)+0.8*age; starts=rng.poisson(40+18*age)
    load=rng.uniform(0.45,0.95,n_assets)
    hazard=np.exp(-4.2+0.42*age+0.28*np.maximum(vib-3,0)+0.05*np.maximum(temp-34,0)+0.0016*starts+1.1*(load-0.7))
    rul=np.clip(rng.weibull(1.6,n_assets)/np.maximum(hazard,1e-6)*1.5,0.1,72)  # months, synthetic
    X=np.column_stack([age,vib,temp,starts,load]); split=int(n_assets*0.8)
    mdl=RandomForestRegressor(n_estimators=320,max_depth=10,n_jobs=-1,random_state=1).fit(X[:split],rul[:split])
    pred=mdl.predict(X[split:]); yt=rul[split:]
    health=np.clip(100-9*age-6*np.maximum(vib-3,0),0,100)
    return dict(mae_months=float(mean_absolute_error(yt,pred)),r2=float(r2_score(yt,pred)),
                feature_importance=dict(zip(["age","vibration","temp","starts","load"],
                                            [float(x) for x in mdl.feature_importances_])),
                assets_below_6m_rul=int((pred<6).sum()),mean_health=float(health.mean()))
