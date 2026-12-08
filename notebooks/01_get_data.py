import os
import numpy as np
import pandas as pd
import yfinance as yf

os.makedirs(os.path.join("data", "raw"), exist_ok=True)

Tickers = {
    "WTI": "CL=F",       # Crude oil benchmark for energy, fuel, and industrial/transport activity
    "COPPER": "HG=F",    # Industrial and construction demand indicator
    "GOLD": "GC=F",      # Precious metal and monetary / safe-haven asset
    "DXY": "DX-Y.NYB",   # US Dollar Index benchmark for broad USD strength and commodity pricing
    "AUD": "AUDUSD=X",   # Australian dollar (pure commodity exporter benchmark)
    "ZAR": "USDZAR=X",   # South African rand per USD (mixed exporter/importer; inverted in cleaning step)
    "JPY": "USDJPY=X",   # Japanese yen per USD (commodity importer & safe haven; inverted in cleaning step)
    "S&P500": "^GSPC",   # US large-cap equity benchmark for stock market stress and risk sentiment
}

START, END = "2007-01-01", "2026-01-01"
fails = []

for name, symbol in Tickers.items():
    try:
        df = yf.download(symbol, start=START, end=END, auto_adjust=True, progress=False)

        if df.empty:
            print(f"Warning: No data returned for {name} ({symbol})")
            fails.append((name, symbol))
            continue

        # Remove MultiIndex column headers if yfinance returns them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"

        out_file = os.path.join("data", "raw", f"{name}_raw.csv")
        df.to_csv(out_file, index=True)

        print(f"\n- {name.upper()} ({symbol})")
        print("Rows:", len(df), "| Columns:", list(df.columns))
        print("Dates:", df.index.min().date(), "to", df.index.max().date())
        print("Missing values:\n", df.isna().sum())
        print(df.head(5))

    except Exception as e:
        print(f"Error downloading {name} ({symbol}): {e}")
        fails.append((name, symbol))

ofr_file = os.path.join("data", "raw", "FSI_raw.csv")
if os.path.exists(ofr_file):
    ofr = pd.read_csv(ofr_file)
    print("\nOFR FINANCIAL STRESS INDEX")
    print("Rows:", len(ofr), "| Columns:", list(ofr.columns))
    print("Dates:", ofr.iloc[:, 0].min(), "to", ofr.iloc[:, 0].max())
    print("Missing values:\n", ofr.isna().sum())
    print(ofr.head(5))
else:
    fails.append("FSI_raw.csv not found in data/raw/ (download from financialresearch.gov)")

print("\nERRORS")
print(fails if fails else "All files loaded")