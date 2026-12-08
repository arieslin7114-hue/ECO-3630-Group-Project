import os
import pandas as pd

CLEAN_DIR = os.path.join("data", "clean")
os.makedirs(CLEAN_DIR, exist_ok=True)

DATE_COL = "Date"

# List of cleaned files to merge into master_market_data.csv
merge_data = [
    ("gold", "GOLD_clean.csv", {"gold_price": "gold"}),
    ("wti", "WTI_clean.csv", {"wti_price": "wti"}),
    ("copper", "COPPER_clean.csv", {"copper_price": "copper"}),
    ("aud", "AUD_clean.csv", {"aud_usd": "aud"}),
    ("zar", "ZAR_clean.csv", {"zar_usd": "zar"}),
    ("jpy", "JPY_clean.csv", {"jpy_usd": "jpy"}),
    ("dxy", "DXY_clean.csv", {"dxy_price": "dxy"}),
    ("s&p500", "SP500_clean.csv", {"sp500_price": "sp500"}),
    ("fsi", "FSI_clean.csv", None),
]

master_df = None

for name, filename, rename_map in merge_data:
    path = os.path.join(CLEAN_DIR, filename)
    if not os.path.exists(path):
        print(f"Skipping {name}: {path} not found.")
        continue

    df = pd.read_csv(path)

    # Normalize dates and drop invalid rows
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y-%m-%d", errors="coerce").dt.normalize()
    df = df.dropna(subset=[DATE_COL])

    # Rename asset column and keep only Date + renamed column
    if rename_map:
        df = df.rename(columns=rename_map)
        keep_cols = [DATE_COL] + [c for c in rename_map.values() if c in df.columns]
        df = df[keep_cols]
    elif name == "fsi":
        df = df.rename(
            columns={
                c: c.strip().lower().replace(" ", "_")
                for c in df.columns
                if c != DATE_COL
            }
        )

    # Ensure numeric values on non-date columns and remove duplicate dates
    for col in df.columns:
        if col != DATE_COL:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates(subset=[DATE_COL])

    if master_df is None:
        master_df = df
    else:
        master_df = master_df.merge(df, on=DATE_COL, how="outer")

# Sort chronologically
master_df = master_df.sort_values(DATE_COL).reset_index(drop=True)

# Summary diagnostics
print("Columns:", list(master_df.columns))
print("Shape:", master_df.shape)
print("Duplicate dates:", master_df[DATE_COL].duplicated().sum())
if not master_df.empty:
    print("Date range:", master_df[DATE_COL].min().date(), "to", master_df[DATE_COL].max().date())
print("\nMissing values by column:\n", master_df.isna().sum())

# Format dates cleanly and save
out_df = master_df.copy()
out_df[DATE_COL] = out_df[DATE_COL].dt.strftime("%Y-%m-%d")
out_path = os.path.join(CLEAN_DIR, "master_market_data.csv")
out_df.to_csv(out_path, index=False)

print(f"\nMaster dataset saved to {out_path}")