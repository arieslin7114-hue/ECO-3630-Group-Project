import os
import pandas as pd
import statsmodels.api as sm

IN_FOLDER = "data/clean"
OUT_FOLDER = "data/results"
os.makedirs(OUT_FOLDER, exist_ok=True)

COMMODITIES = ["gold", "wti", "copper"]
CURRENCIES = ["aud", "zar", "jpy"]
FSI_COL = "ofr_fsi"

# 1. Load and sort datasets by Date
returns = pd.read_csv(f"{IN_FOLDER}/market_returns.csv")
vol = pd.read_csv(f"{IN_FOLDER}/market_volatility.csv")
fsi = pd.read_csv(f"{IN_FOLDER}/FSI_clean.csv")

for df in (returns, vol, fsi):
    df["Date"] = pd.to_datetime(df["Date"])

returns = returns.sort_values("Date")
vol = vol.sort_values("Date")

# Keep Date and the FSI column (rename if needed)
fsi = fsi.rename(columns={c: c.strip().lower().replace(" ", "_") for c in fsi.columns if c != "Date"})
fsi = fsi[["Date", FSI_COL]].dropna().drop_duplicates("Date", keep="last").sort_values("Date")

# 2. Flag extreme stress days (top 5% of OFR FSI)
cutoff = fsi[FSI_COL].quantile(0.95)
fsi["extreme_stress"] = (fsi[FSI_COL] > cutoff).astype(int)

print(f"95th percentile FSI cutoff: {cutoff:.4f}")
print(fsi["extreme_stress"].value_counts())

# Merge into one table
data = returns.merge(fsi, on="Date", how="left").merge(vol, on="Date", how="left")
calm_days = data[data["extreme_stress"] == 0]
stress_days = data[data["extreme_stress"] == 1]

# 3. Compare returns: calm vs. stress days
ret_rows = []
for asset in COMMODITIES + CURRENCIES:
    ret_rows.append({
        "asset": asset,
        "calm_mean": calm_days[asset].mean(),
        "stress_mean": stress_days[asset].mean(),
        "mean_diff": stress_days[asset].mean() - calm_days[asset].mean(),
        "calm_std": calm_days[asset].std(),
        "stress_std": stress_days[asset].std(),
    })
returns_compare = pd.DataFrame(ret_rows)
print("\nReturns: calm vs. stress")
print(returns_compare.round(5))

# 4. Compare 30-day currency volatility: calm vs. stress days
vol_rows = []
for cur in CURRENCIES:
    col = f"{cur}_vol_30d"
    vol_rows.append({
        "currency": cur,
        "calm_vol_30d": calm_days[col].mean(),
        "stress_vol_30d": stress_days[col].mean(),
        "vol_diff": stress_days[col].mean() - calm_days[col].mean(),
    })
vol_compare = pd.DataFrame(vol_rows)
print("\n30-day currency volatility: calm vs. stress")
print(vol_compare.round(5))

# 5. Compare commodity-currency correlations: calm vs. stress days
corr_rows = []
for com in COMMODITIES:
    for cur in CURRENCIES:
        c_sub = calm_days[[com, cur]].dropna()
        s_sub = stress_days[[com, cur]].dropna()
        c_corr = c_sub[com].corr(c_sub[cur])
        s_corr = s_sub[com].corr(s_sub[cur])
        corr_rows.append({
            "commodity": com,
            "currency": cur,
            "calm_corr": c_corr,
            "stress_corr": s_corr,
            "corr_change": s_corr - c_corr,
        })
corr_compare = pd.DataFrame(corr_rows)
print("\nCorrelations: calm vs. stress")
print(corr_compare.round(3))

# 6. Interaction regression with HAC (Newey-West) standard errors
# cur = a + b*commodity + c*FSI + d*(commodity * FSI)
reg_rows = []
for com in COMMODITIES:
    for cur in CURRENCIES:
        sub = data[[cur, com, FSI_COL]].dropna().copy()
        sub["interaction"] = sub[com] * sub[FSI_COL]

        y = sub[cur]
        X = sm.add_constant(sub[[com, FSI_COL, "interaction"]])
        model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        ci_low, ci_high = model.conf_int().loc["interaction"]

        reg_rows.append({
            "commodity": com,
            "currency": cur,
            "n_obs": int(model.nobs),
            "beta_commodity": model.params[com],
            "gamma_fsi": model.params[FSI_COL],
            "delta_interaction": model.params["interaction"],
            "p_value_delta": model.pvalues["interaction"],
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "r_squared": model.rsquared,
        })

regression = pd.DataFrame(reg_rows)
print("\nInteraction regressions (HAC)")
print(regression.round(4))

# 7. Save outputs
fsi.to_csv(f"{OUT_FOLDER}/stress_days.csv", index=False)
returns_compare.to_csv(f"{OUT_FOLDER}/returns_compare.csv", index=False)
vol_compare.to_csv(f"{OUT_FOLDER}/volatility_compare.csv", index=False)
corr_compare.to_csv(f"{OUT_FOLDER}/correlation_compare.csv", index=False)
regression.to_csv(f"{OUT_FOLDER}/interaction_regressions.csv", index=False)
print("\nSaved results to", OUT_FOLDER)