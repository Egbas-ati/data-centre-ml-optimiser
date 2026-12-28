# Data Centre ML Optimiser — Dublin

![Hero](assets/hero.svg)

**Watch narrated HD presentation**


https://github.com/user-attachments/assets/ac37d6f1-ae3e-4707-8cdc-18905498b7c0



**▶ Watch the narrated HD project presentation** — `assets/narrated_hd.mp4` (professional narration; illustrative render, not a real plant).

By **Atigbi Egbaseimokumor** — Marine, Renewable Energy & Energy Data Engineer, Crewe, UK.
GitHub: https://github.com/Egbas-ati · LinkedIn: https://www.linkedin.com/in/egbas-atigbi-8a1a06458/

A very detailed, robust **screening** model combining complex engineering algorithms with machine learning for a 20 MW IT Dublin data centre. Distinct from the Ireland Data Centre Cooling, Power & Carbon Optimiser: this project adds hourly thermal/airflow physics, exact optimisation, control theory and ML.

## Headline calculated results (default)
| Metric | Value |
|---|---|
| PUE (70% liquid) | **1.134** |
| Total energy | 149,000 MWh/yr (IT 131,405) |
| WUE / CUE | 0.35 L/kWh IT / 0.153 kgCO2e/kWh IT |
| CO2e location / market | 33,553 t / 20,132 t |
| CRU 80% renewable gap at 40% share | 59,600 MWh/yr |
| Battery DP (7 days, 5 MW/10 MWh) | €2,336 net, 6.2 cycles |
| Carbon-aware workload shifting | 5,904 MWh moved, 503 tCO2e saved |
| Forecast GradientBoosting | MAE 0.59 MW, R2 0.843, MAPE 3.5% |
| Forecast RandomForest | MAE 0.60 MW, R2 0.839 (persistence MAE 0.72 MW) |
| Anomaly IsolationForest | precision 0.68, recall 1.00, F1 0.81 |
| Predictive maintenance RUL | MAE 8.1 months, R2 0.590 |
| Monte Carlo PUE P10/P50/P90 | 1.130 / 1.134 / 1.139 |

![Results](assets/results.svg)

## Controllers (720 h, RC thermal model)
Rule-based fixed setpoint: 807 MWh cooling but 567 h above 27 °C.
MPC (6 h lookahead): 808 MWh, 0 violations.
Q-learning (RL-style, trained on simulator): 810 MWh, 0 violations.
Honest trade-off: safety/thermal compliance costs a small cooling premium here — the model does not force a favourable answer.

## Engineering & algorithms
- Thermal RC zone model; CFD-**inspired** zonal airflow surrogate with recirculation matrix & ASHRAE A1 hotspot check (**not CFD**)
- Chiller COP curves, free-cooling logistic, warm-water liquid cooling, UPS part-load curve, CRAH fan cube law
- Exact battery **dynamic-programming** dispatch (price + carbon − degradation), carbon-aware workload shifting
- Rule vs **MPC** vs tabular **Q-learning** control; Monte Carlo (300) + sensitivity
- ML: GradientBoosting/RandomForest load forecasting, IsolationForest anomaly detection, RandomForest remaining-useful-life
- PUE / WUE / CUE, CRU 80% additional-renewables gap

## Data provenance — read this
Published: Met Éireann Dublin 1991–2020 temperatures, SEAI/EPA 2024 grid carbon, CRU Dec 2025 policy (`docs/data_sources.md`).
Assumed: COP/UPS/fan/RC/recirculation curves, WUE, prices. **Synthetic (seeded):** hourly load, price, carbon, telemetry faults, asset fleet.
Calculated: everything in the table. Screening only — not a real plant, CFD, MEP design or compliance advice.

## Run
```bash
pip install -r requirements.txt
PYTHONPATH=src python examples/run_default.py
PYTHONPATH=src streamlit run app.py
PYTHONPATH=src pytest tests -q   # 31 tests
```
SQLite (`sample_data/data_centre_ml.sqlite`, 15 queries in `sql/queries.sql`), Power BI-ready CSVs + 32 DAX measures (`powerbi/`; no .pbix claimed).
