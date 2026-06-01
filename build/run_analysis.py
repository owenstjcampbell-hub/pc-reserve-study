"""End-to-end analysis run to capture every number the memo needs."""
import pandas as pd
import numpy as np
import chainladder as cl
import json

DATA_PATH = "data/ppauto_pos.csv"
GRCODE = 671
TAIL_PAID = 1.003
TAIL_INCD = 1.001
BF_APRIORI = 0.70    # Industry-style prior for PPA
N_SIMS = 10_000

data = pd.read_csv(DATA_PATH)
co = data[data["GRCODE"] == GRCODE].copy()
company_name = co["GRNAME"].iloc[0]
print(f"Company: {company_name} (GRCODE {GRCODE})")

co["DevDate"] = pd.to_datetime(co["DevelopmentYear"], format="%Y") + pd.offsets.YearEnd(0)
co_masked = co[co["AccidentYear"] + co["DevelopmentLag"] - 1 <= 2007]

tri = cl.Triangle(
    data=co_masked,
    origin="AccidentYear",
    development="DevDate",
    columns=["CumPaidLoss", "IncurredLosses", "EarnedPremNet"],
    cumulative=True,
)

paid_dev = cl.Development().fit_transform(tri["CumPaidLoss"])
paid_dev = cl.TailConstant(tail=TAIL_PAID).fit_transform(paid_dev)
prem = tri["EarnedPremNet"].latest_diagonal

cl_model = cl.Chainladder().fit(paid_dev)
ata = cl.Development().fit(tri["CumPaidLoss"]).ldf_.to_frame().values.flatten()

cc_model = cl.CapeCod().fit(X=paid_dev, sample_weight=prem)
cc_elr_raw = cc_model.apriori_
cc_elr = float(cc_elr_raw.to_frame().values.flatten()[0]) if hasattr(cc_elr_raw, "to_frame") else float(cc_elr_raw)
print(f"Cape Cod ELR: {cc_elr:.4f}  (BF prior: {BF_APRIORI:.2f} — externally selected)")

bf_model = cl.BornhuetterFerguson(apriori=BF_APRIORI).fit(X=paid_dev, sample_weight=prem)

def to_series(tri_obj):
    df = tri_obj.to_frame()
    df.index = [d.year for d in df.index]
    return df.iloc[:, 0]

cl_ult = to_series(cl_model.ultimate_)
bf_ult = to_series(bf_model.ultimate_)
cc_ult = to_series(cc_model.ultimate_)
cl_ibnr = to_series(cl_model.ibnr_)
bf_ibnr = to_series(bf_model.ibnr_)
cc_ibnr = to_series(cc_model.ibnr_)
latest = to_series(tri["CumPaidLoss"].latest_diagonal)
prem_series = to_series(tri["EarnedPremNet"].latest_diagonal)

results = pd.DataFrame({
    "Year": cl_ult.index,
    "EarnedPrem": prem_series.values.astype(int),
    "PaidToDate": latest.values.astype(int),
    "Ult_CL": cl_ult.values.astype(int),
    "Ult_BF": bf_ult.values.astype(int),
    "Ult_CC": cc_ult.values.astype(int),
    "IBNR_CL": cl_ibnr.values.astype(int),
    "IBNR_BF": bf_ibnr.values.astype(int),
    "IBNR_CC": cc_ibnr.values.astype(int),
})

mack = cl.MackChainladder().fit(paid_dev)
mack_se_total = float(mack.total_mack_std_err_.values.flatten()[0])
mack_ibnr_total = float(mack.ibnr_.sum())
mack_cv = mack_se_total / mack_ibnr_total

mack_se_per_ay = to_series(mack.mack_std_err_).fillna(0)
results["MackSE"] = mack_se_per_ay.values.astype(int)

# Bootstrap
boot = cl.BootstrapODPSample(n_sims=N_SIMS, random_state=42).fit_transform(tri["CumPaidLoss"])
boot = cl.Development().fit_transform(boot)
boot = cl.TailConstant(tail=TAIL_PAID).fit_transform(boot)
boot_model = cl.Chainladder().fit(boot)
ibnr_sims = boot_model.ibnr_.sum("origin").T.to_frame().squeeze().values

percentiles = {}
for p in [50, 75, 90, 95, 99]:
    v = float(np.percentile(ibnr_sims, p))
    tv = float(ibnr_sims[ibnr_sims >= v].mean())
    percentiles[p] = {"VaR": v, "TVaR": tv}

# Weighted selection: CL for mature years, blend for green years
latest_lags = np.array([min(2007 - ay + 1, 10) for ay in cl_ult.index])
maturity = (latest_lags - 1) / 9
w_cl = 0.20 + 0.80 * maturity
w_bf = (1 - w_cl) / 2
w_cc = (1 - w_cl) / 2

selected_ult = w_cl * cl_ult.values + w_bf * bf_ult.values + w_cc * cc_ult.values
selected_ibnr = selected_ult - latest.values
results["W_CL"] = w_cl.round(2)
results["W_BF"] = w_bf.round(2)
results["W_CC"] = w_cc.round(2)
results["Ult_Sel"] = selected_ult.astype(int)
results["IBNR_Sel"] = selected_ibnr.astype(int)

print("\n=== Per-AY summary ===")
display_cols = ["Year","EarnedPrem","PaidToDate","IBNR_CL","IBNR_BF","IBNR_CC","IBNR_Sel"]
print(results[display_cols].to_string(index=False))

print(f"\n=== Totals ===")
print(f"CL IBNR:        ${results['IBNR_CL'].sum():,.0f}")
print(f"BF IBNR:        ${results['IBNR_BF'].sum():,.0f}")
print(f"CC IBNR:        ${results['IBNR_CC'].sum():,.0f}")
print(f"Selected IBNR:  ${selected_ibnr.sum():,.0f}")

print(f"\n=== Mack ===")
print(f"IBNR={mack_ibnr_total:,.0f}  SE={mack_se_total:,.0f}  CV={mack_cv:.3f}")

print(f"\n=== Bootstrap (n={N_SIMS}) ===")
print(f"Mean=${ibnr_sims.mean():,.0f}  Std=${ibnr_sims.std():,.0f}  CV={ibnr_sims.std()/ibnr_sims.mean():.3f}")
for p in [50, 75, 90, 95, 99]:
    print(f"  VaR {p}%:  ${percentiles[p]['VaR']:,.0f}    TVaR {p}%: ${percentiles[p]['TVaR']:,.0f}")

# Save for downstream
np.save("output/_ibnr_sims.npy", ibnr_sims)
results.to_csv("output/_results_table.csv", index=False)

# Save tail sensitivity
tail_values = [1.000, 1.001, 1.003, 1.005, 1.010, 1.020]
ibnr_by_tail = []
for t in tail_values:
    paid_dev_t = cl.Development().fit_transform(tri["CumPaidLoss"])
    paid_dev_t = cl.TailConstant(tail=t).fit_transform(paid_dev_t)
    cl_t = cl.Chainladder().fit(paid_dev_t)
    ibnr_by_tail.append(float(cl_t.ibnr_.sum()))

summary = {
    "company": company_name,
    "grcode": GRCODE,
    "valuation_date": "December 31, 2007",
    "tail_paid": TAIL_PAID,
    "tail_incd": TAIL_INCD,
    "bf_apriori": BF_APRIORI,
    "n_sims": N_SIMS,
    "cape_cod_elr": cc_elr,
    "ata_factors": ata.tolist(),
    "ibnr_cl_total": float(results['IBNR_CL'].sum()),
    "ibnr_bf_total": float(results['IBNR_BF'].sum()),
    "ibnr_cc_total": float(results['IBNR_CC'].sum()),
    "ibnr_selected_total": float(selected_ibnr.sum()),
    "mack_ibnr": mack_ibnr_total,
    "mack_se": mack_se_total,
    "mack_cv": mack_cv,
    "boot_mean": float(ibnr_sims.mean()),
    "boot_std": float(ibnr_sims.std()),
    "boot_cv": float(ibnr_sims.std() / ibnr_sims.mean()),
    "percentiles": percentiles,
    "tail_values": tail_values,
    "ibnr_by_tail": ibnr_by_tail,
    "per_ay": results.to_dict(orient="records"),
}
with open("output/_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print("\nSummary saved.")
