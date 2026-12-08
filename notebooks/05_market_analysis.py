import os
import pandas as pd
import statsmodels.api as sm

DATA_FOLDER = os.path.join("data", "clean")
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "zar", "jpy"]  # AUD (exporter), ZAR (mixed), JPY (importer)
DATE_COL = "Date"

# 1. Load daily log returns sorted by date
returns_df = pd.read_csv(os.path.join(DATA_FOLDER, "market_returns.csv"))
returns_df[DATE_COL] = pd.to_datetime(returns_df[DATE_COL], format="%Y-%m-%d", errors="coerce")
returns_df = returns_df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

active_cols = [c for c in (COM_COLS + CURY_COLS) if c in returns_df.columns]

# 2. Full-sample commodity-currency pair correlations
full_corr = returns_df[active_cols].corr()
pairs_corr = full_corr.loc[COM_COLS, CURY_COLS]

print("9 Commodity-Currency Pair Correlations:")
print(pairs_corr.round(3))

# 3. 60-day rolling correlations
rolling_corr_df = pd.DataFrame({DATE_COL: returns_df[DATE_COL]})

for com in COM_COLS:
    for cury in CURY_COLS:
        col_name = f"{com}_{cury}_corr_60d"
        rolling_corr_df[col_name] = (
            returns_df[com]
            .rolling(window=60, min_periods=30)
            .corr(returns_df[cury]))

valid_roll_corr_df = rolling_corr_df.dropna(how="all")
if not valid_roll_corr_df.empty:
    print("\nLatest 60-day rolling correlations:")
    print(valid_roll_corr_df.iloc[-1].drop(DATE_COL).round(3))

# 4. OLS regressions with Newey-West (HAC) robust standard errors
reg_results = []
for com in COM_COLS:
    for cury in CURY_COLS:
        pair_df = returns_df[[cury, com]].dropna()
        if pair_df.empty:
            continue

        y = pair_df[cury]
        X = sm.add_constant(pair_df[com])

        model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        ci = model.conf_int().loc[com]

        reg_results.append({
            "commodity": com,
            "currency": cury,
            "n_obs": int(model.nobs),
            "alpha": model.params["const"],
            "beta": model.params[com],
            "hac_std_err": model.bse[com],
            "hac_t_stat": model.tvalues[com],
            "hac_p_value": model.pvalues[com],
            "ci_95_low": float(ci.iloc[0]),
            "ci_95_high": float(ci.iloc[1]),
            "r_squared": model.rsquared,})

reg_results_df = pd.DataFrame(reg_results)
print("\nRegression Summary (9 Pairs, HAC Standard Errors):")
print(reg_results_df.round(3))

# 5. Save outputs to data/clean/
pairs_corr_out = pairs_corr.reset_index()
pairs_corr_out.columns = ["commodity"] + CURY_COLS
pairs_corr_out.to_csv(
    os.path.join(DATA_FOLDER, "commodity_currency_correlations.csv"), index=False)

rolling_out = rolling_corr_df.copy()
rolling_out[DATE_COL] = rolling_out[DATE_COL].dt.strftime("%Y-%m-%d")
rolling_out.to_csv(
    os.path.join(DATA_FOLDER, "rolling_correlations_60d.csv"), index=False)

reg_results_df.to_csv(
    os.path.join(DATA_FOLDER, "commodity_currency_regressions.csv"), index=False)