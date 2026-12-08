import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "data/results"
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

COMMODITIES = ["gold", "wti", "copper"]
CURRENCIES = ["aud", "zar", "jpy"]

returns_compare = pd.read_csv(os.path.join(RESULTS_DIR, "returns_compare.csv"))
vol_compare = pd.read_csv(os.path.join(RESULTS_DIR, "volatility_compare.csv"))
corr_compare = pd.read_csv(os.path.join(RESULTS_DIR, "correlation_compare.csv"))
reg_df = pd.read_csv(os.path.join(RESULTS_DIR, "interaction_regressions.csv"))

plt.style.use("seaborn-v0_8-whitegrid")

# 1. Side-by-side heatmaps: calm vs. extreme stress correlations
calm_mat = (
    corr_compare.pivot(index="commodity", columns="currency", values="calm_corr")
    .reindex(index=COMMODITIES, columns=CURRENCIES)
)
stress_mat = (
    corr_compare.pivot(index="commodity", columns="currency", values="stress_corr")
    .reindex(index=COMMODITIES, columns=CURRENCIES)
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, mat, title in zip(
    axes,
    [calm_mat, stress_mat],
    ["Calm Days (FSI <= 95th Pct)", "Extreme Stress Days (FSI > 95th Pct)"],
):
    im = ax.imshow(mat.values, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(CURRENCIES)))
    ax.set_xticklabels([c.upper() for c in CURRENCIES])
    ax.set_yticks(range(len(COMMODITIES)))
    ax.set_yticklabels([c.upper() for c in COMMODITIES])
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(len(COMMODITIES)):
        for j in range(len(CURRENCIES)):
            val = mat.values[i, j]
            label = f"{val:.2f}" if pd.notna(val) else "N/A"
            ax.text(j, i, label, ha="center", va="center", color="black", fontsize=10)

fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Correlation")
fig.suptitle("Commodity-Currency Co-Movement: Calm vs. Stress", fontsize=13, fontweight="bold")
plt.savefig(os.path.join(CHARTS_DIR, "calm_vs_stress_correlations.png"), dpi=200, bbox_inches="tight")
plt.close()

# 2. 30-day currency volatility: calm vs. stress
x = np.arange(len(CURRENCIES))
width = 0.35

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.bar(x - width / 2, vol_compare["calm_vol_30d"], width, label="Calm Days")
ax.bar(x + width / 2, vol_compare["stress_vol_30d"], width, label="Extreme Stress Days")
ax.set_xticks(x)
ax.set_xticklabels([c.upper() for c in CURRENCIES])
ax.set_ylabel("Mean 30-Day Return Std. Dev.")
ax.set_title("Currency Realized Volatility During Stress", fontsize=12, fontweight="bold")
ax.legend()
plt.savefig(os.path.join(CHARTS_DIR, "currency_volatility_stress.png"), dpi=200, bbox_inches="tight")
plt.close()

# 3. Mean daily returns: calm vs. stress
assets = returns_compare["asset"].tolist()
x = np.arange(len(assets))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - width / 2, returns_compare["calm_mean"], width, label="Calm Days")
ax.bar(x + width / 2, returns_compare["stress_mean"], width, label="Extreme Stress Days")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([a.upper() for a in assets])
ax.set_ylabel("Mean Daily Log Return")
ax.set_title("Average Daily Returns: Calm vs. Extreme Stress", fontsize=12, fontweight="bold")
ax.legend()
plt.savefig(os.path.join(CHARTS_DIR, "returns_calm_vs_stress.png"), dpi=200, bbox_inches="tight")
plt.close()

# 4. Interaction term (delta) across all 9 commodity-currency pairs
reg_df["pair"] = reg_df["commodity"].str.upper() + " -> " + reg_df["currency"].str.upper()
reg_df = reg_df.sort_values("delta_interaction")

y_pos = np.arange(len(reg_df))
xerr_low = np.maximum(0, reg_df["delta_interaction"] - reg_df["ci_low"])
xerr_high = np.maximum(0, reg_df["ci_high"] - reg_df["delta_interaction"])

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.errorbar(
    reg_df["delta_interaction"],
    y_pos,
    xerr=[xerr_low, xerr_high],
    fmt="o",
    capsize=4,
)
ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(reg_df["pair"])
ax.set_xlabel("Interaction Coefficient (delta: Commodity x OFR FSI)")
ax.set_title("How Commodity Sensitivity Shifts With Systemic Stress", fontsize=12, fontweight="bold")
plt.savefig(os.path.join(CHARTS_DIR, "interaction_delta_coefficients.png"), dpi=200, bbox_inches="tight")
plt.close()

print("Saved charts to:", CHARTS_DIR)