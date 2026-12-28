-- Q1
SELECT AVG(pue) avg_pue FROM fact_hourly;
-- Q2
SELECT SUM(total_mwh) total_mwh FROM fact_hourly;
-- Q3
SELECT hour_of_day,AVG(total_mw) FROM fact_hourly GROUP BY 1 ORDER BY 1;
-- Q4
SELECT MAX(total_mw) peak_mw FROM fact_hourly;
-- Q5
SELECT SUM(cooling_mwh) FROM fact_hourly;
-- Q6
SELECT AVG(carbon_g_kwh) FROM fact_hourly;
-- Q7
SELECT SUM(total_mwh*carbon_g_kwh)/1000 co2_t FROM fact_hourly;
-- Q8
SELECT COUNT(*) hours_pue_above_1_2 FROM fact_hourly WHERE pue>1.2;
-- Q9
SELECT policy,cooling_mwh,violations_h FROM dim_controller ORDER BY cooling_mwh;
-- Q10
SELECT model,mae,r2 FROM dim_ml_metrics ORDER BY mae;
-- Q11
SELECT SUM(moved_mwh) FROM fact_shift;
-- Q12
SELECT AVG(soc_mwh) FROM fact_battery;
-- Q13
SELECT MAX(soc_mwh),MIN(soc_mwh) FROM fact_battery;
-- Q14
SELECT scenario,pue FROM dim_scenario ORDER BY pue;
-- Q15
SELECT SUM(total_mwh)*0.8 cru_80_mwh FROM fact_hourly;