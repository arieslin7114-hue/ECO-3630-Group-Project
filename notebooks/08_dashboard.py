import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Commodities, Currencies & Market Stress",
    layout="wide",
)

CLEAN_DIR = os.path.join("data", "clean")
RESULTS_DIR = os.path.join("data", "results")

COMMODITIES = ["gold", "wti", "copper"]
CURRENCIES = ["aud", "zar", "jpy"]

st.title("Commodities, Currencies & Market Stress Dashboard")
st.caption(
    "USD-priced performance, drawdowns, rolling volatility, and OFR FSI stress shifts "
    "across AUD (exporter), ZAR (mixed), and JPY (importer)"
)

# 1. Load clean and results CSVs
cum_ret = pd.read_csv(os.path.join(CLEAN_DIR, "market_cumulative_returns.csv"), parse_dates=["Date"])
drawdowns = pd.read_csv(os.path.join(CLEAN_DIR, "market_drawdowns.csv"), parse_dates=["Date"])
vol = pd.read_csv(os.path.join(CLEAN_DIR, "market_volatility.csv"), parse_dates=["Date"])
roll_corr = pd.read_csv(os.path.join(CLEAN_DIR, "rolling_correlations_60d.csv"), parse_dates=["Date"])

stress_days = pd.read_csv(os.path.join(RESULTS_DIR, "stress_days.csv"), parse_dates=["Date"])
corr_compare = pd.read_csv(os.path.join(RESULTS_DIR, "correlation_compare.csv"))
reg_df = pd.read_csv(os.path.join(RESULTS_DIR, "interaction_regressions.csv"))

# 2. Sidebar filters
st.sidebar.header("Filters")
selected_com = st.sidebar.selectbox("Commodity", COMMODITIES, format_func=str.upper)
selected_cur = st.sidebar.selectbox("Currency (USD per 1 FX)", CURRENCIES, format_func=str.upper)

min_date = cum_ret["Date"].min().date()
max_date = cum_ret["Date"].max().date()
date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_date, max_date

mask = (cum_ret["Date"].dt.date >= start_d) & (cum_ret["Date"].dt.date <= end_d)
ret_sub = cum_ret.loc[mask]
dd_sub = drawdowns.loc[mask]
vol_sub = vol.loc[mask]
corr_sub = roll_corr.loc[mask]
fsi_sub = stress_days[(stress_days["Date"].dt.date >= start_d) & (stress_days["Date"].dt.date <= end_d)]

# 3. Top summary metrics for the selected pair
pair_corr = corr_compare[
    (corr_compare["commodity"] == selected_com) & (corr_compare["currency"] == selected_cur)
].iloc[0]
pair_reg = reg_df[
    (reg_df["commodity"] == selected_com) & (reg_df["currency"] == selected_cur)
].iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Calm Correlation", f"{pair_corr['calm_corr']:.2f}")
m2.metric("Stress Correlation", f"{pair_corr['stress_corr']:.2f}", f"{pair_corr['corr_change']:+.2f}")
m3.metric("Interaction δ (Com × FSI)", f"{pair_reg['delta_interaction']:.4f}")
m4.metric("HAC p-value (δ)", f"{pair_reg['p_value_delta']:.3f}")

# 4. Row 1: Cumulative returns in USD & drawdowns
left_col, right_col = st.columns(2)

with left_col:
    ret_cols = [c for c in [selected_com, selected_cur, "dxy", "sp500"] if c in ret_sub.columns]
    ret_pct = ret_sub[["Date"] + ret_cols].copy()
    for c in ret_cols:
        ret_pct[c] = ret_pct[c] * 100.0
    fig_ret = px.line(
        ret_pct,
        x="Date",
        y=ret_cols,
        title=f"Cumulative Returns (%): {selected_com.upper()} & {selected_cur.upper()}",
    )
    fig_ret.update_layout(yaxis_title="Cumulative Return (%)", legend_title="Series")
    st.plotly_chart(fig_ret, use_container_width=True)

with right_col:
    dd_cols = [c for c in [selected_cur, selected_com, "sp500"] if c in dd_sub.columns]
    dd_pct = dd_sub[["Date"] + dd_cols].copy()
    for c in dd_cols:
        dd_pct[c] = dd_pct[c] * 100.0
    fig_dd = px.line(
        dd_pct,
        x="Date",
        y=dd_cols,
        title=f"Drawdowns From Peak (%): {selected_cur.upper()} vs. {selected_com.upper()} & S&P 500",
    )
    fig_dd.update_layout(yaxis_title="Drawdown (%)", legend_title="Series")
    st.plotly_chart(fig_dd, use_container_width=True)

# 5. Row 2: 60-day rolling correlation & correlation shift heatmap
left_col2, right_col2 = st.columns(2)

with left_col2:
    roll_col = f"{selected_com}_{selected_cur}_corr_60d"
    if roll_col in corr_sub.columns:
        fig_roll = px.line(
            corr_sub,
            x="Date",
            y=roll_col,
            title=f"60-Day Rolling Correlation ({selected_com.upper()} vs. {selected_cur.upper()})",
        )
        fig_roll.update_layout(yaxis_title="Correlation", yaxis_range=[-1, 1])
        st.plotly_chart(fig_roll, use_container_width=True)

with right_col2:
    calm_mat = (
        corr_compare.pivot(index="commodity", columns="currency", values="calm_corr")
        .reindex(index=COMMODITIES, columns=CURRENCIES)
    )
    stress_mat = (
        corr_compare.pivot(index="commodity", columns="currency", values="stress_corr")
        .reindex(index=COMMODITIES, columns=CURRENCIES)
    )
    shift_mat = stress_mat - calm_mat
    fig_heat = px.imshow(
        shift_mat.values,
        x=[c.upper() for c in CURRENCIES],
        y=[c.upper() for c in COMMODITIES],
        color_continuous_scale="RdBu_r",
        zmin=-0.6,
        zmax=0.6,
        text_auto=".2f",
        title="Correlation Shift (Stress minus Calm)",
    )
    fig_heat.update_layout(xaxis_title="Currency", yaxis_title="Commodity")
    st.plotly_chart(fig_heat, use_container_width=True)

# 6. Row 3: 30-day volatility & OFR FSI stress regime
left_col3, right_col3 = st.columns(2)

with left_col3:
    vol_col = f"{selected_cur}_vol_30d"
    if vol_col in vol_sub.columns:
        vol_plot = vol_sub[["Date", vol_col]].copy()
        vol_plot[vol_col] = vol_plot[vol_col] * 100.0
        fig_vol = px.line(
            vol_plot,
            x="Date",
            y=vol_col,
            title=f"30-Day Realized Volatility ({selected_cur.upper()}, % Daily Std. Dev.)",
        )
        fig_vol.update_layout(yaxis_title="30-Day Volatility (%)")
        st.plotly_chart(fig_vol, use_container_width=True)

with right_col3:
    fsi_col = [c for c in fsi_sub.columns if c not in ("Date", "extreme_stress")][0]
    fig_fsi = px.line(
        fsi_sub,
        x="Date",
        y=fsi_col,
        title="OFR Financial Stress Index Over Time",
    )
    fig_fsi.update_layout(yaxis_title="OFR FSI")
    st.plotly_chart(fig_fsi, use_container_width=True)

# 7. Full regression table at bottom for reference
st.subheader("Commodity × Currency Stress Interaction Regressions (HAC Standard Errors)")
st.dataframe(reg_df.round(4), use_container_width=True)