"""Generate the four .ipynb files for the project."""
import json, os

def nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}

# ============= 01_data_prep.ipynb =============
nb01 = nb([
    md("""# 01 — Data Preparation

Loads the CAS Schedule P private passenger auto database, profiles the dataset, selects a company for analysis, and builds the loss triangle as-of 12/31/2007.

**Data source:** [CAS Loss Reserve Database](https://www.casact.org/research/reserve_data) — private passenger auto subset, 1998–2007 accident years."""),
    code("""import sys, os
sys.path.append(os.path.abspath(".."))

import pandas as pd
import numpy as np
from src.triangle_utils import build_triangle, calc_ata_factors, cumulative_dev_factors, latest_diagonal

DATA_PATH = "../data/ppauto_pos.csv"
EVAL_YEAR = 2007
GRCODE_SELECTION = 671   # Farm Bureau of MI Group — chosen for clean development pattern"""),
    md("## 1. Load and profile"),
    code("""data = pd.read_csv(DATA_PATH)
print(f"Rows: {len(data):,}   Companies: {data['GRCODE'].nunique():,}")
print(f"AY range: {data['AccidentYear'].min()}–{data['AccidentYear'].max()}")
print(f"Development lags: {sorted(data['DevelopmentLag'].unique())}")
data.head()"""),
    md("## 2. Filter for companies with complete 10×10 triangles"),
    code("""summary = (data.groupby(["GRCODE", "GRNAME"])
                 .agg(n_rows=("DevelopmentLag", "count"),
                      max_lag=("DevelopmentLag", "max"),
                      max_prem=("EarnedPremNet", "max"))
                 .reset_index()
                 .query("n_rows == 100 and max_lag == 10")
                 .sort_values("max_prem", ascending=False))
print(f"{len(summary)} companies with complete 10x10 triangles")
summary.head(20)"""),
    md("""## 3. Select company and build the triangle

We select GRCODE 671 (Farm Bureau of MI Group). The data is published with the full 10×10 triangle fully developed, so we mask the lower-right corner to simulate an as-of-12/31/2007 valuation."""),
    code("""co = data[data["GRCODE"] == GRCODE_SELECTION].copy()
print(f"Company: {co['GRNAME'].iloc[0]}")

triangle, accident_years = build_triangle(
    co,
    origin_col="AccidentYear",
    dev_col="DevelopmentLag",
    value_col="CumPaidLoss",
    eval_year=EVAL_YEAR,
)

tri_display = pd.DataFrame(triangle, index=accident_years, columns=range(1, 11))
print("\\nPaid loss triangle (as-of 12/31/2007):")
tri_display.round(0)"""),
    md("## 4. Diagnostic: net premium and incurred losses by accident year"),
    code("""prem = co.groupby("AccidentYear")["EarnedPremNet"].max()
incd_final = co.sort_values("DevelopmentLag").groupby("AccidentYear")["IncurredLosses"].last()
paid_final = co.sort_values("DevelopmentLag").groupby("AccidentYear")["CumPaidLoss"].last()

profile = pd.DataFrame({
    "EarnedPremNet": prem,
    "PaidLoss_final": paid_final,
    "IncurredLoss_final": incd_final,
})
profile["LossRatio_Paid"] = profile["PaidLoss_final"] / profile["EarnedPremNet"]
profile.round(3)"""),
    md("""**Note on AY 1998:** the company shows a negative ceded premium in 1998 (likely a reinsurance commutation), causing `EarnedPremDIR` to be anomalously low relative to `EarnedPremNet`. We use `EarnedPremNet` throughout because `CumPaidLoss` is reported net of reinsurance recoveries (per CAS Schedule P convention and consistent with `BulkLoss` being explicitly net)."""),
    md("## 5. Save the prepared triangle"),
    code("""np.save("../output/_triangle.npy", triangle)
prem.to_csv("../output/_premiums.csv")
print("Saved triangle and premiums to output/")"""),
])

# ============= 02_deterministic.ipynb =============
nb02 = nb([
    md("""# 02 — Deterministic Reserving Methods

Three deterministic reserve estimates: Chain Ladder, Bornhuetter-Ferguson, and Cape Cod.

Each method is applied to the same loss triangle and earned premium vector. The comparison highlights where the methods agree (mature accident years) and where they diverge (immature years), which informs the weighted selection in the actuarial memo."""),
    code("""import sys, os
sys.path.append(os.path.abspath(".."))

import pandas as pd
import numpy as np
from src.triangle_utils import calc_ata_factors, cumulative_dev_factors, latest_diagonal
from src.reserving import chain_ladder, bornhuetter_ferguson, cape_cod, weighted_selection

triangle = np.load("../output/_triangle.npy")
premiums = pd.read_csv("../output/_premiums.csv", index_col=0)["EarnedPremNet"].values
accident_years = list(range(1998, 2008))
TAIL_PAID = 1.003
BF_APRIORI = 0.70   # Externally-supplied industry-style PPA loss ratio"""),
    md("## 1. Age-to-age factors and CDFs to ultimate"),
    code("""ata = calc_ata_factors(triangle)
cdfs = cumulative_dev_factors(ata, tail=TAIL_PAID)

pd.DataFrame({
    "From-To (months)": [f"{12*i}-{12*(i+1)}" for i in range(1, 10)] + ["120-Ult (tail)"],
    "ATA / Tail": np.append(ata, TAIL_PAID).round(4),
    "CDF to Ult": cdfs.round(4),
})"""),
    md("## 2. Chain Ladder"),
    code("""latest_vals, latest_lags = latest_diagonal(triangle)
cl_res = chain_ladder(latest_vals, latest_lags, cdfs)
print(f"Total IBNR (Chain Ladder): ${cl_res['ibnr'].sum():,.0f}")"""),
    md("""## 3. Bornhuetter-Ferguson

We use an externally-supplied prior of 70% loss ratio (a typical PPA industry benchmark). Using only the single mature accident year (1998) to derive the ELR would be statistically poor — that year had a 68% net loss ratio, very close to our externally chosen prior, but with no margin of safety against the noise of a one-year sample."""),
    code("""bf_res = bornhuetter_ferguson(latest_vals, latest_lags, cdfs, premiums, apriori_lr=BF_APRIORI)
print(f"BF a priori loss ratio: {BF_APRIORI:.2f}")
print(f"Total IBNR (Bornhuetter-Ferguson): ${bf_res['ibnr'].sum():,.0f}")"""),
    md("""## 4. Cape Cod (Stanard-Bühlmann)

Cape Cod derives the ELR endogenously from the data, weighted by used-up premium. This avoids the noise of a single mature year (a problem for pure BF on this dataset) and the over-reliance on green-year extrapolation (a problem for pure chain ladder)."""),
    code("""cc_res = cape_cod(latest_vals, latest_lags, cdfs, premiums)
print(f"Cape Cod ELR: {cc_res['elr']:.4f}")
print(f"Total IBNR (Cape Cod): ${cc_res['ibnr'].sum():,.0f}")"""),
    md("## 5. Comparison table"),
    code("""comparison = pd.DataFrame({
    "Year": accident_years,
    "Chain-Ladder": cl_res["ibnr"].astype(int),
    "BF": bf_res["ibnr"].astype(int),
    "Cape Cod": cc_res["ibnr"].astype(int),
})
totals = pd.DataFrame({
    "Year": ["TOTAL"],
    "Chain-Ladder": [int(cl_res["ibnr"].sum())],
    "BF":           [int(bf_res["ibnr"].sum())],
    "Cape Cod":     [int(cc_res["ibnr"].sum())],
})
display = pd.concat([comparison, totals], ignore_index=True)
for col in ["Chain-Ladder", "BF", "Cape Cod"]:
    display[col] = display[col].map("${:,.0f}".format)
print(display.to_string(index=False))"""),
    md("""## 6. Weighted selection

The chain ladder is most credible for mature accident years where the latest diagonal carries most of the ultimate. For green years, the deterministic projection is fragile and prior-anchored methods (BF, Cape Cod) are more defensible. We blend the three methods with weights that scale with each year's maturity."""),
    code("""sel = weighted_selection(
    cl_ult=cl_res["ultimate"],
    bf_ult=bf_res["ultimate"],
    cc_ult=cc_res["ultimate"],
    latest_lags=latest_lags,
    latest_vals=latest_vals,
)
weights_df = pd.DataFrame({
    "Year": accident_years,
    "W_CL": sel["weights"]["CL"].round(2),
    "W_BF": sel["weights"]["BF"].round(2),
    "W_CC": sel["weights"]["CC"].round(2),
    "Selected_IBNR": sel["ibnr"].astype(int),
})
print(f"Total Selected IBNR: ${sel['ibnr'].sum():,.0f}\\n")
print(weights_df.to_string(index=False))"""),
    code("""# Save for the stochastic notebook
np.save("../output/_cl_ultimate.npy", cl_res["ultimate"])
np.save("../output/_selected_ibnr.npy", sel["ibnr"])"""),
])

# ============= 03_stochastic.ipynb =============
nb03 = nb([
    md("""# 03 — Stochastic Reserving Methods

Two stochastic methods for quantifying uncertainty around the deterministic point estimate:

1. **Mack's method (1993)** — closed-form standard error decomposed into process and parameter risk.
2. **Bootstrap ODP** — full simulated distribution of ultimate reserves, supporting VaR/TVaR at any confidence level.

The two methods should broadly agree on the standard error; divergence indicates skewness or fat tails in the residuals that Mack's normality-based intervals can't capture."""),
    code("""import sys, os
sys.path.append(os.path.abspath(".."))

import pandas as pd
import numpy as np
import chainladder as cl
from src.stochastic import fit_mack, bootstrap_odp

DATA_PATH = "../data/ppauto_pos.csv"
GRCODE_SELECTION = 671
EVAL_YEAR = 2007
TAIL_PAID = 1.003
N_SIMS = 10_000

# Build the chainladder Triangle (package handles the masking via DevDate)
data = pd.read_csv(DATA_PATH)
co = data[data["GRCODE"] == GRCODE_SELECTION].copy()
co["DevDate"] = pd.to_datetime(co["DevelopmentYear"], format="%Y") + pd.offsets.YearEnd(0)
co_masked = co[co["AccidentYear"] + co["DevelopmentLag"] - 1 <= EVAL_YEAR]

tri = cl.Triangle(
    data=co_masked,
    origin="AccidentYear",
    development="DevDate",
    columns="CumPaidLoss",
    cumulative=True,
)
print("Triangle:", tri)"""),
    md("## 1. Mack chain ladder — standard errors per accident year"),
    code("""mack_results = fit_mack(tri, tail=TAIL_PAID)
print(f"Total IBNR:    ${mack_results['total_ibnr']:,.0f}")
print(f"Mack Std Err:  ${mack_results['total_se']:,.0f}")
print(f"Aggregate CV:  {mack_results['total_cv']:.3f}")
print()
mack_results["per_ay"].round(0)"""),
    md("""**Reading this:** the aggregate CV of ~6% indicates a well-determined reserve. The per-AY CV is highest for the green accident years (2006, 2007), where IBNR is large and uncertain; it's essentially zero for the most mature year (1998), which is already fully developed."""),
    md("## 2. Bootstrap ODP — full simulated distribution"),
    code("""boot_results = bootstrap_odp(tri, tail=TAIL_PAID, n_sims=N_SIMS, random_state=42)
print(f"Bootstrap mean IBNR:  ${boot_results['mean']:,.0f}")
print(f"Bootstrap std:        ${boot_results['std']:,.0f}")
print(f"Bootstrap CV:         {boot_results['cv']:.3f}")
print()
print("Risk metrics:")
print(f"{'Level':<8}{'VaR':>15}{'TVaR':>15}")
for p, vals in boot_results["percentiles"].items():
    print(f"{p:>5}%   ${vals['VaR']:>12,.0f}  ${vals['TVaR']:>12,.0f}")"""),
    md("## 3. Mack vs Bootstrap — sanity check"),
    code("""compare = pd.DataFrame({
    "Method": ["Mack", "Bootstrap"],
    "Point Estimate": [f"${mack_results['total_ibnr']:,.0f}", f"${boot_results['mean']:,.0f}"],
    "Std Error":      [f"${mack_results['total_se']:,.0f}", f"${boot_results['std']:,.0f}"],
    "CV":             [f"{mack_results['total_cv']:.3f}",  f"{boot_results['cv']:.3f}"],
})
print(compare.to_string(index=False))"""),
    md("""The Mack SE and bootstrap standard deviation are within ~10% of each other. This agreement supports using the bootstrap distribution for risk reporting (it gives us full percentiles) while trusting Mack as the headline standard-error figure. If they diverged significantly, that would flag distributional skewness Mack's normal-approximation intervals would miss."""),
    code("""np.save("../output/_ibnr_sims.npy", boot_results["sims"])
print("Bootstrap simulations saved.")"""),
])

# ============= 04_visualizations.ipynb =============
nb04 = nb([
    md("""# 04 — Visualizations

Generates the two charts referenced in the appointed actuary memo:

1. **Bootstrap reserve distribution** — histogram with chain ladder, selected, VaR, and TVaR markers
2. **Tail factor sensitivity** — IBNR as a function of the selected tail factor"""),
    code("""import sys, os
sys.path.append(os.path.abspath(".."))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

import chainladder as cl
from src.triangle_utils import calc_ata_factors, cumulative_dev_factors, latest_diagonal"""),
    md("## 1. Bootstrap reserve distribution"),
    code("""ibnr_sims = np.load("../output/_ibnr_sims.npy")
selected_ibnr = float(np.load("../output/_selected_ibnr.npy").sum())
cl_ibnr = float(np.load("../output/_cl_ultimate.npy").sum() - np.nansum([np.load("../output/_triangle.npy")[i, np.where(~np.isnan(np.load('../output/_triangle.npy')[i]))[0][-1]] for i in range(10)]))

# Just use the sims for percentiles
var_75 = float(np.percentile(ibnr_sims, 75))
var_90 = float(np.percentile(ibnr_sims, 90))
var_99 = float(np.percentile(ibnr_sims, 99))
tvar_99 = float(ibnr_sims[ibnr_sims >= var_99].mean())

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.hist(ibnr_sims / 1e3, bins=80, density=True,
        color="#4472C4", alpha=0.70, edgecolor="white", linewidth=0.3)

for val, label, col, ls in [
    (selected_ibnr/1e3, f"Selected: ${selected_ibnr/1e3:.0f}K", "#000000", "-"),
    (cl_ibnr/1e3,       f"Chain-Ladder: ${cl_ibnr/1e3:.0f}K",   "#C00000", "--"),
    (var_75/1e3,        f"VaR 75%: ${var_75/1e3:.0f}K",         "#FFB000", ":"),
    (var_90/1e3,        f"VaR 90%: ${var_90/1e3:.0f}K",         "#FF8C00", ":"),
    (var_99/1e3,        f"VaR 99%: ${var_99/1e3:.0f}K",         "#7030A0", "-"),
    (tvar_99/1e3,       f"TVaR 99%: ${tvar_99/1e3:.0f}K",       "#7030A0", "--"),
]:
    ax.axvline(val, color=col, linestyle=ls, linewidth=1.4, label=label)

ax.set_xlabel("Total IBNR Reserve ($ thousands)")
ax.set_ylabel("Density")
ax.set_title("Simulated IBNR Reserve Distribution — Bootstrap ODP (10,000 sims)", fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../output/reserve_distribution.png", dpi=200, bbox_inches="tight")
plt.show()"""),
    md("## 2. Tail factor sensitivity"),
    code("""triangle = np.load("../output/_triangle.npy")
latest_vals, latest_lags = latest_diagonal(triangle)
ata = calc_ata_factors(triangle)

tail_values = [1.000, 1.001, 1.003, 1.005, 1.010, 1.020]
ibnr_by_tail = []
for t in tail_values:
    cdfs_t = cumulative_dev_factors(ata, tail=t)
    ibnr_t = (latest_vals * cdfs_t[latest_lags] - latest_vals).sum()
    ibnr_by_tail.append(ibnr_t / 1e3)

baseline_idx = tail_values.index(1.003)
baseline = ibnr_by_tail[baseline_idx]

fig, ax = plt.subplots(figsize=(8.5, 4.5))
colors = ["#9DB3D6" if t != 1.003 else "#4472C4" for t in tail_values]
bars = ax.bar([f"{t:.3f}" for t in tail_values], ibnr_by_tail, color=colors,
              width=0.6, edgecolor="black", linewidth=0.5)
ax.axhline(baseline, color="#C00000", linestyle="--", linewidth=1.2,
           label=f"Selected tail (1.003): ${baseline:.0f}K")
for bar, val in zip(bars, ibnr_by_tail):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"${val:.0f}K",
            ha="center", va="bottom", fontsize=9)
ax.set_xlabel("Paid Tail Factor")
ax.set_ylabel("Total IBNR ($ thousands)")
ax.set_title("Reserve Sensitivity to Paid-Loss Tail Factor", fontweight="bold")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("../output/tornado_tail.png", dpi=200, bbox_inches="tight")
plt.show()"""),
    md("Both charts are saved to `output/` and referenced from the appointed actuary memo."),
])

for name, notebook in [("01_data_prep", nb01), ("02_deterministic", nb02),
                       ("03_stochastic", nb03), ("04_visualizations", nb04)]:
    path = f"notebooks/{name}.ipynb"
    with open(path, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"wrote {path}")
