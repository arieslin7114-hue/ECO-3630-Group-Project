from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Market Stress Dashboard", layout="wide")
st.title("Commodities, Currencies & Market Stress")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Load data
cum_ret = pd.read_csv(DATA / "clean" / "market_cumulative_returns.csv", parse_dates=["Date"])
returns = pd.read_csv(DATA / "clean" / "market_returns.csv", parse_dates=["Date"])
vol = pd.read_csv(DATA / "clean" / "market_volatility.csv", parse_dates=["Date"])
roll_corr = pd.read_csv(DATA / "clean" / "rolling_correlations_60d.csv", parse_dates=["Date"])
stress_df = pd.read_csv(DATA / "results" / "stress_days.csv", parse_dates=["Date"])
reg_df = pd.read_csv(DATA / "results" / "interaction_regressions.csv")

# Sidebar filters
com = st.sidebar.selectbox("Commodity", ["gold", "wti", "copper"], format_func=str.upper)
cur = st.sidebar.selectbox("Currency", ["aud", "zar", "jpy"], format_func=str.upper)
mode = st.sidebar.radio("Stress Indicator", ["OFR FSI (Top 5%)", "S&P 500 (Bottom 5%)"])

# Pick active stress column and compute calm vs. stress correlation
stress_col = "extreme_stress" if mode.startswith("OFR FSI") else "sp500_stress"
df = returns.merge(
    stress_df[["Date", "ofr_fsi", "extreme_stress", "sp500_stress"]],on="Date",how="left",).dropna(subset=[stress_col])
calm = df[df[stress_col] == 0]
stress = df[df[stress_col] == 1]

calm_corr = calm[com].corr(calm[cur])
stress_corr = stress[com].corr(stress[cur])
pair_reg = reg_df[(reg_df["commodity"] == com) & (reg_df["currency"] == cur)].iloc[0]

# Top KPIs
m1, m2, m3 = st.columns(3)
m1.metric("Calm Corr", f"{calm_corr:.2f}")
m2.metric("Stress Corr", f"{stress_corr:.2f}", f"{stress_corr - calm_corr:+.2f}")
m3.metric("Interaction δ (HAC p)", f"{pair_reg['delta_interaction']:.4f} (p={pair_reg['p_value_delta']:.3f})")

# Charts
st.subheader("Cumulative Returns")
st.plotly_chart(px.line(cum_ret, x="Date", y=[com, cur, "sp500", "dxy"]), use_container_width=True)

st.subheader(f"60-Day Rolling Correlation: {com.upper()} & {cur.upper()}")
st.plotly_chart(px.line(roll_corr, x="Date", y=f"{com}_{cur}_corr_60d"), use_container_width=True)

st.subheader(f"30-Day Volatility ({cur.upper()}) & Active Stress")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(px.line(vol, x="Date", y=f"{cur}_vol_30d", title=f"{cur.upper()} 30-Day Volatility"), use_container_width=True)
with c2:
    y_col = "ofr_fsi" if stress_col == "extreme_stress" else "sp500"
    st.plotly_chart(px.line(df, x="Date", y=y_col, title=mode), use_container_width=True)

st.subheader("Interaction Regression Table")
st.dataframe(reg_df.round(4), use_container_width=True)