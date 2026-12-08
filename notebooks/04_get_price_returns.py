import os
import numpy as np
import pandas as pd

DATA_FOLDER = os.path.join("data", "clean")
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "zar", "jpy", "dxy"]   # AUD (exporter), ZAR (mixed), JPY (importer), DXY (USD benchmark)
STRESS_MARKET_COLS = ["sp500"]             # US equity stress & risk-appetite benchmark (^GSPC)
MARKET_COLS = COM_COLS + CURY_COLS + STRESS_MARKET_COLS
DATE_COL = "Date"

m_path = os.path.join(DATA_FOLDER, "master_market_data.csv")
m_df = pd.read_csv(m_path)
m_df[DATE_COL] = pd.to_datetime(m_df[DATE_COL], format="%Y-%m-%d", errors="coerce")
m_df = m_df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

active_cols = [c for c in MARKET_COLS if c in m_df.columns]
missing_cols = [c for c in MARKET_COLS if c not in m_df.columns]
if missing_cols:
    print("Warning - missing columns skipped:", missing_cols)

# 1. Daily log returns on each asset's own observed (non-NaN, positive) trading days
rets_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for col in active_cols:
    valid_prices = m_df[col].where(m_df[col] > 0).dropna()
    asset_rets = np.log(valid_prices / valid_prices.shift(1))
    rets_df[col] = asset_rets.reindex(m_df.index)

# 2. Cumulative returns & drawdowns (Prompt 17)
cum_ret_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
drawdown_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})

for col in active_cols:
    wealth = np.exp(rets_df[col].fillna(0.0).cumsum())
    cum_ret_df[col] = wealth - 1.0
    drawdown_df[col] = (wealth / wealth.cummax()) - 1.0

# 3. Realized rolling volatility (min_periods prevents holiday NaNs from wiping out windows)
vol_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for window, min_p in ((30, 25), (60, 50)):
    for col in active_cols:
        vol_df[f"{col}_vol_{window}d"] = (
            rets_df[col].rolling(window=window, min_periods=min_p).std()
        )

# 4. Save outputs to data/clean/
outputs = {
    "market_returns.csv": rets_df,
    "market_cumulative_returns.csv": cum_ret_df,
    "market_drawdowns.csv": drawdown_df,
    "market_volatility.csv": vol_df,
}

for filename, df_out in outputs.items():
    out_path = os.path.join(DATA_FOLDER, filename)
    temp = df_out.copy()
    temp[DATE_COL] = temp[DATE_COL].dt.strftime("%Y-%m-%d")
    temp.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(temp)} rows, {temp.shape[1]} cols)")