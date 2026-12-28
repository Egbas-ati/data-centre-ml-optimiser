# Methodology
Thermal RC: C dT/dt = Q_IT - Q_cool + (T_out-T)/tau. Zonal airflow surrogate: rack delta-T = Q/(rho cp Vdot) plus recirculation matrix (CFD-inspired, NOT CFD).
Chiller COP quadratic in ambient/part-load; free-cooling logistic in supply temperature; liquid warm-water COP curve; UPS part-load curve; CRAH fan cube law.
Battery: exact dynamic programming over discretised SOC minimising price + carbon price - degradation. Workload: greedy carbon-aware deferrable shifting, energy preserved.
Controllers: fixed rule vs 6 h model-predictive control vs tabular Q-learning trained on the simulator.
ML: GradientBoosting/RandomForest forecasting (chronological split), IsolationForest anomaly detection on injected faults, RandomForest RUL on synthetic fleet.
Uncertainty: Monte Carlo + one-at-a-time sensitivity. Metrics: PUE, WUE, CUE, CRU 80% gap.
