import os
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
os.makedirs(CLEAN_DIR, exist_ok=True)

DATE_COL = "Date"
START_DATE = pd.Timestamp("2007-01-01")
END_DATE = pd.Timestamp("2026-01-01")

raw_files = [
    "GOLD_raw.csv",
    "WTI_raw.csv",
    "COPPER_raw.csv",
    "AUD_raw.csv",
    "ZAR_raw.csv",
    "JPY_raw.csv",
    "DXY_raw.csv",
    "S&P500_raw.csv",]

clean_names = {
    "GOLD_raw.csv": ("GOLD_clean.csv", "gold_price"),
    "WTI_raw.csv": ("WTI_clean.csv", "wti_price"),
    "COPPER_raw.csv": ("COPPER_clean.csv", "copper_price"),
    "AUD_raw.csv": ("AUD_clean.csv", "aud_usd"),
    "ZAR_raw.csv": ("ZAR_clean.csv", "zar_usd"),
    "JPY_raw.csv": ("JPY_clean.csv", "jpy_usd"),
    "DXY_raw.csv": ("DXY_clean.csv", "dxy_price"),
    "S&P500_raw.csv": ("SP500_clean.csv", "sp500_price"),}

# AUDUSD=X is already USD per AUD.
# USDZAR=X and USDJPY=X are foreign currency per USD, so invert them to USD per unit of FX.
flip_currencies = {"ZAR_raw.csv", "JPY_raw.csv"}

for file in raw_files:
    raw_path = os.path.join(RAW_DIR, file)
    clean_filename, value_col = clean_names[file]
    clean_path = os.path.join(CLEAN_DIR, clean_filename)

    raw = pd.read_csv(raw_path)

    raw[DATE_COL] = pd.to_datetime(raw[DATE_COL], errors="coerce").dt.normalize()
    raw = (
        raw.dropna(subset=[DATE_COL])
        .drop_duplicates(subset=[DATE_COL])
        .sort_values(DATE_COL)
    )
    raw = raw[(raw[DATE_COL] >= START_DATE) & (raw[DATE_COL] < END_DATE)].copy()

    value = pd.to_numeric(raw["Close"], errors="coerce")
    # Non-positive prices (such as WTI's April 2020 negative print) are set to NaN for log returns
    value = value.where(value > 0)

    if file in flip_currencies:
        raw[value_col] = 1.0 / value
    else:
        raw[value_col] = value

    clean_data = raw[[DATE_COL, value_col]].copy()
    clean_data[DATE_COL] = clean_data[DATE_COL].dt.strftime("%Y-%m-%d")
    clean_data.to_csv(clean_path, index=False)
    print(f"Cleaned data saved to {clean_path}")

# Clean OFR Financial Stress Index data
fsi_raw_path = os.path.join(RAW_DIR, "FSI_raw.csv")
fsi_clean_path = os.path.join(CLEAN_DIR, "FSI_clean.csv")

fsi = pd.read_csv(fsi_raw_path)
fsi[DATE_COL] = pd.to_datetime(fsi[DATE_COL], errors="coerce").dt.normalize()
fsi = (
    fsi.dropna(subset=[DATE_COL])
    .drop_duplicates(subset=[DATE_COL])
    .sort_values(DATE_COL)
)
fsi = fsi[(fsi[DATE_COL] >= START_DATE) & (fsi[DATE_COL] < END_DATE)].reset_index(drop=True)

for col in fsi.columns:
    if col != DATE_COL:
        fsi[col] = pd.to_numeric(fsi[col], errors="coerce")

fsi = fsi.rename(
    columns={
        c: c.strip().lower().replace(" ", "_")
        for c in fsi.columns
        if c != DATE_COL
    }
)

fsi[DATE_COL] = fsi[DATE_COL].dt.strftime("%Y-%m-%d")
fsi.to_csv(fsi_clean_path, index=False)
print(f"FSI data cleaned and saved to {fsi_clean_path}")