CREATE TABLE fact_hourly(hour INTEGER,hour_of_day INTEGER,it_mw REAL,total_mw REAL,total_mwh REAL,cooling_mwh REAL,pue REAL,carbon_g_kwh REAL,price REAL);
CREATE TABLE dim_controller(policy TEXT,cooling_mwh REAL,violations_h INTEGER,max_temp_c REAL);
CREATE TABLE dim_ml_metrics(model TEXT,mae REAL,r2 REAL);
CREATE TABLE fact_shift(moved_mwh REAL,co2_saved_t REAL);
CREATE TABLE fact_battery(hour INTEGER,soc_mwh REAL,grid_mwh REAL);
CREATE TABLE dim_scenario(scenario TEXT,pue REAL,total_mwh REAL);
