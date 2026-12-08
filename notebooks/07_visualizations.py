import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TEAL = "#127E83"
GRAY = "#ADB9C4"
NAVY = "#112E3E"
ORANGE = "#C08048"
CURRENCIES = ["aud", "zar", "jpy"]

PAIRS = [
    ("copper", "aud"),
    ("copper", "zar"),
    ("copper", "jpy"),
    ("wti", "aud"),
    ("wti", "zar"),
    ("wti", "jpy"),
]


def find_project_root():

    script_folder = Path(__file__).resolve().parent
    for folder in (script_folder, script_folder.parent, Path.cwd()):
        if (folder / "data/clean/FSI_clean.csv").is_file():
            return folder
    return script_folder


def read_inputs(root):
    files = {
        "correlations": root / "data/results/correlation_compare.csv",
        "returns": root / "data/results/returns_compare.csv",
        "fsi": root / "data/clean/FSI_clean.csv",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing input CSV files:\n" + "\n".join(missing)
            + "\nUse --project-root to point to the extracted project folder."
        )
    correlations = pd.read_csv(files["correlations"])
    returns = pd.read_csv(files["returns"])
    fsi = pd.read_csv(files["fsi"])
    fsi["Date"] = pd.to_datetime(fsi["Date"], errors="raise")
    fsi["ofr_fsi"] = pd.to_numeric(fsi["ofr_fsi"], errors="raise")
    fsi = fsi.dropna(subset=["ofr_fsi"]).sort_values("Date")
    if fsi.empty:
        raise ValueError("The FSI input has no usable observations.")
    return correlations, returns, fsi


def clean_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CAD4DA")
    ax.tick_params(length=0, labelcolor=NAVY, pad=8)
    ax.set_axisbelow(True)


def draw_correlations(ax, correlations):
    
    selected = correlations.set_index(["commodity", "currency"]).loc[PAIRS]
    positions = np.arange(len(PAIRS))
    width = 0.36
    other = ax.bar(positions - width / 2, selected["calm_corr"], width,
                   label="Other days", color=GRAY)
    stress = ax.bar(positions + width / 2, selected["stress_corr"], width,
                    label="Stress days", color=TEAL)
    ax.bar_label(other, fmt="%.2f", padding=4, fontsize=10, color=NAVY)
    ax.bar_label(stress, fmt="%.2f", padding=4, fontsize=10, color=TEAL)
    names = {"copper": "Copper", "wti": "WTI"}
    ax.set_xticks(positions, [f"{names[c]} / {fx.upper()}" for c, fx in PAIRS])
    
    values = selected[["calm_corr", "stress_corr"]].to_numpy()
    ax.set_ylim(min(-0.25, np.nanmin(values) - 0.10),
                max(0.65, np.nanmax(values) + 0.10))
    ax.set_ylabel("Daily log-return correlation", labelpad=12)
    ax.set_title("Oil and copper links strengthen in stress", loc="left", pad=25)
    ax.axhline(0, color="#8C9DA7", linewidth=0.8)
    ax.grid(axis="y", color="#E2E8EC")
    ax.legend(frameon=False, loc="upper right")
    clean_axes(ax)


def draw_stress(ax, fsi):
    
    cutoff = fsi["ofr_fsi"].quantile(0.95)
    
    annual_peak = fsi.groupby(fsi["Date"].dt.year)["ofr_fsi"].max()
    ax.plot(annual_peak.index, annual_peak.values, color=TEAL, linewidth=2.5,
            label="Annual peak FSI")
    ax.axhline(cutoff, color=ORANGE, linewidth=2,
               label=f"Daily 95th percentile: {cutoff:.2f}")
    years = annual_peak.index.to_numpy()
    ax.set_xticks(years[::2])
    ax.set_xlabel("Year")
    ax.set_ylabel("OFR Financial Stress Index")
    ax.set_title("Annual peak financial stress", loc="left", pad=20)
    ax.grid(axis="y", color="#E2E8EC")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    clean_axes(ax)


def draw_volatility(ax, returns):
    selected = returns.set_index("asset").loc[CURRENCIES]
    if (selected["calm_std"] <= 0).any():
        raise ValueError("Calm-day standard deviations must be positive.")
    
    ratios = selected["stress_std"] / selected["calm_std"]
    bars = ax.barh([c.upper() for c in CURRENCIES], ratios, color=TEAL, height=0.65)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{v:.2f}x" for v in ratios], padding=7,
                 fontsize=12, color=NAVY)
    ax.set_xlim(0, max(4.1, ratios.max() + 0.55))
    ax.set_xlabel("Stress-day SD / calm-day SD", labelpad=12)
    ax.set_title("Daily currency volatility in stress", loc="left", pad=20)
    ax.grid(axis="x", color="#E2E8EC")
    clean_axes(ax)


def save_figure(fig, output, stem, source):
    fig.text(0.02, 0.015, source, fontsize=9, color="#536773")
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=2)
    for extension in ("png", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate the ECO 3630 visualization charts.")
    parser.add_argument("--project-root", type=Path, default=find_project_root(),
                        help="Folder containing data/clean and data/results")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where to save charts (default: PROJECT_ROOT/figures)")
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    output = (args.output_dir.expanduser().resolve() if args.output_dir
              else root / "figures")
    correlations, returns, fsi = read_inputs(root)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 12, "axes.titlesize": 19, "axes.labelsize": 12,
        "text.color": NAVY, "axes.labelcolor": NAVY,
    })

    fig, ax = plt.subplots(figsize=(13, 7))
    draw_correlations(ax, correlations)
    save_figure(fig, output, "01_correlations",
                "Source: project data/results/correlation_compare.csv. Six selected commodity-currency pairs.")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    draw_stress(ax, fsi)
    save_figure(fig, output, "02_financial_stress",
                "Source: project data/clean/FSI_clean.csv. Annual maxima of daily observations.")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    draw_volatility(ax, returns)
    save_figure(fig, output, "03_currency_volatility",
                "Source: project data/results/returns_compare.csv. Unannualized daily log-return standard deviations.")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    draw_stress(axes[0], fsi)
    draw_volatility(axes[1], returns)
    save_figure(fig, output, "04_stress_dashboard",
                "Sources: project FSI_clean.csv and returns_compare.csv. Stress = daily FSI above its full-sample 95th percentile.")

    cutoff = fsi["ofr_fsi"].quantile(0.95)
    print(f"FSI dates: {fsi['Date'].min().date()} to {fsi['Date'].max().date()}")
    print(f"Stress cutoff: {cutoff:.4f}; stress-index days: {(fsi['ofr_fsi'] > cutoff).sum()}")


if __name__ == "__main__":
    main()
