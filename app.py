# app.py — run with: streamlit run app.py
from pathlib import Path

import chainladder as cl_pkg
import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np

st.set_page_config(page_title="P&C Reserve Study", layout="wide")
st.title("Stochastic P&C Reserve Study")
st.caption("CAS Schedule P — Private Passenger Auto")

# Absolute path resolves relative to this file's directory, so the script
# works regardless of where streamlit is launched from.
DATA_PATH = Path(__file__).parent / "data" / "ppauto_pos.csv"


@st.cache_data
def load_company_list():
    df = pd.read_csv(DATA_PATH)[["GRCODE", "GRNAME"]].drop_duplicates()
    return df.sort_values("GRNAME").reset_index(drop=True)


companies = load_company_list()
default_grcode = 671 if 671 in companies["GRCODE"].values else companies["GRCODE"].iloc[0]
grcode = st.sidebar.selectbox(
    "Company",
    options=companies["GRCODE"].tolist(),
    index=int(companies.index[companies["GRCODE"] == default_grcode][0]),
    format_func=lambda c: f"{c} — {companies.loc[companies.GRCODE == c, 'GRNAME'].iloc[0]}",
)
tail_factor = st.sidebar.slider("Tail Factor", 1.000, 1.020, 1.003, 0.001)
n_sims = st.sidebar.slider("Bootstrap Simulations", 1000, 20000, 10000, 1000)
conf = st.sidebar.slider("Confidence Level (%)", 75, 99, 99)


@st.cache_data
def load(grcode, tail):
    df = pd.read_csv(DATA_PATH)
    df = df[df["GRCODE"] == grcode].copy()
    df = df[df["AccidentYear"] + df["DevelopmentLag"] - 1 <= 2007]
    df["DevDate"] = pd.to_datetime(df["DevelopmentYear"], format="%Y") + pd.offsets.YearEnd(0)

    T = cl_pkg.Triangle(
        data=df,
        origin="AccidentYear",
        development="DevDate",
        columns="CumPaidLoss",
        cumulative=True,
    )

    dev = cl_pkg.Development().fit_transform(T)
    dev = cl_pkg.TailConstant(tail=tail).fit_transform(dev)
    cl_m = cl_pkg.Chainladder().fit(dev)
    return T, dev, cl_m


@st.cache_data
def run_bootstrap(grcode, tail, n_sims):
    _, dev, _ = load(grcode, tail)
    boot = cl_pkg.BootstrapODPSample(n_sims=n_sims, random_state=42)
    bm = cl_pkg.Chainladder().fit(boot.fit_transform(dev))
    sims = bm.ibnr_.sum("origin").T.to_frame().squeeze()
    return sims


T, dev, cl_m = load(grcode, tail_factor)
sims = run_bootstrap(grcode, tail_factor, n_sims)

ibnr_total = float(cl_m.ibnr_.sum())
var_v = float(np.percentile(sims, conf))
tvar_v = float(sims[sims >= var_v].mean())

col1, col2, col3 = st.columns(3)
col1.metric("Chain-Ladder IBNR", f"${ibnr_total/1e3:.0f}K")
col2.metric(
    f"VaR {conf}%",
    f"${var_v/1e3:.0f}K",
    delta=f"+${(var_v - ibnr_total)/1e3:.0f}K vs CL",
)
col3.metric(
    f"TVaR {conf}%",
    f"${tvar_v/1e3:.0f}K",
    delta=f"+${(tvar_v - ibnr_total)/1e3:.0f}K vs CL",
)

fig = px.histogram(
    sims / 1e3,
    nbins=80,
    title="Simulated Reserve Distribution",
    labels={"value": "Total IBNR ($K)"},
    opacity=0.75,
)
fig.add_vline(x=ibnr_total / 1e3, line_color="red", line_dash="dash",
              annotation_text="Chain-Ladder")
fig.add_vline(x=var_v / 1e3, line_color="orange",
              annotation_text=f"VaR {conf}%")
fig.add_vline(x=tvar_v / 1e3, line_color="purple",
              annotation_text=f"TVaR {conf}%")
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Per-Accident-Year Detail")
detail = pd.DataFrame({
    "Year":     [d.year for d in cl_m.ultimate_.to_frame().index],
    "Ultimate": cl_m.ultimate_.to_frame().values.flatten().astype(int),
    "IBNR":     cl_m.ibnr_.to_frame().values.flatten().astype(int),
})
st.dataframe(detail, use_container_width=True)
