# Data sources & provenance (accessed 28 Dec 2026)
## Published / measured
- Met Eireann Dublin Airport 1991-2020 monthly mean temperatures 5.2-15.8 C, annual ~9.7 C. https://www.met.ie/cms/assets/uploads/2023/08/dublin_9120.htm
- SEAI 2024 provisional electricity factor 226.3 gCO2/kWh; diesel 2.682 kgCO2/L via EPA licence filing. https://www.seai.ie/data-and-insights/seai-statistics/conversion-factors
- EPA Ireland GHG 1990-2024 power intensity 224 gCO2/kWh in 2024. https://www.epa.ie/publications/monitoring--assessment/climate-change/air-emissions/EPA-Final-GHG-Emissions-Report-1990-2024.pdf
- CRU Dec 2025 data-centre connection policy: 22% of national demand 2024, generation/storage matching MIC, >=80% annual demand from additional Irish renewables. https://www.cru.ie/about-us/news/the-cru-publishes-its-decision-on-new-electricity-connection-policy-for-data-centres/
- EirGrid context via CRU (demand share / forecast). No live EirGrid feed is claimed.
## Assumed (editable screening defaults)
COP curves, free-cooling logistic, liquid COP, UPS curve, fan cube law, RC capacitance/tau, recirculation matrix, WUE, prices, battery degradation.
## Synthetic (seeded, labelled)
Hourly IT load, wind/renewable availability, price, carbon intensity around published annual anchor, telemetry faults, asset fleet for RUL.
## Calculated
PUE/WUE/CUE, DP dispatch, shifted load, controller energy/violations, ML metrics, Monte Carlo, sensitivity, CRU gap.
## Limitations
Screening only: not CFD, not MEP design, planning, grid connection, EPA licence or compliance advice. No real plant telemetry.
