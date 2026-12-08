from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Market Stress Dashboard", layout="wide")

st.title("Commodities, Currencies & Market Stress")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA = ROOT_DIR / "data"

cum_ret = pd.read_csv(DATA / "clean" / "market_cumulative_returns.csv", parse_dates=["Date"])
vol = pd.read_csv(DATA / "clean" / "market_volatility.csv", parse_dates=["Date"])
roll_corr = pd.read_csv(DATA / "clean" / "rolling_correlations_60d.csv", parse_dates=["Date"])
fsi_df = pd.read_csv(DATA / "results" / "stress_days.csv", parse_dates=["Date"])
corr_df = pd.read_csv(DATA / "results" / "correlation_compare.csv")
reg_df = pd.read_csv(DATA / "results" / "interaction_regressions.csv")

com = st.sidebar.selectbox("Commodity", ["gold", "wti", "copper"], format_func=str.upper)
cur = st.sidebar.selectbox("Currency", ["aud", "zar", "jpy"], format_func=str.upper)

pair_corr = corr_df[(corr_df["commodity"] == com) & (corr_df["currency"] == cur)].iloc[0]
pair_reg = reg_df[(reg_df["commodity"] == com) & (reg_df["currency"] == cur)].iloc[0]

m1, m2, m3 = st.columns(3)
m1.metric("Calm Correlation", f"{pair_corr['calm_corr']:.2f}")
m2.metric("Stress Correlation", f"{pair_corr['stress_corr']:.2f}", f"{pair_corr['corr_change']:+.2f}")
m3.metric("Interaction δ (HAC p)", f"{pair_reg['delta_interaction']:.4f} (p={pair_reg['p_value_delta']:.3f})")

st.subheader("Cumulative Returns")
st.plotly_chart(px.line(cum_ret, x="Date", y=[com, cur, "sp500", "dxy"]), use_container_width=True)

st.subheader(f"60-Day Rolling Correlation: {com.upper()} & {cur.upper()}")
st.plotly_chart(px.line(roll_corr, x="Date", y=f"{com}_{cur}_corr_60d"), use_container_width=True)

st.subheader(f"30-Day Volatility ({cur.upper()}) & OFR Stress")
c_left, c_right = st.columns(2)
with c_left:
    st.plotly_chart(px.line(vol, x="Date", y=f"{cur}_vol_30d", title=f"{cur.upper()} 30-Day Volatility"), use_container_width=True)
with c_right:
    st.plotly_chart(px.line(fsi_df, x="Date", y="ofr_fsi", title="OFR Stress Index"), use_container_width=True)

st.subheader("Interaction Regression Table")
st.dataframe(reg_df.round(4), use_container_width=True)