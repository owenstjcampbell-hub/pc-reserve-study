import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

with open("output/_summary.json") as f:
    s = json.load(f)
ibnr_sims = np.load("output/_ibnr_sims.npy")

# === Chart 1: bootstrap reserve distribution ===
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(ibnr_sims, bins=80, density=True,
        color="#4472C4", alpha=0.70, edgecolor="white", linewidth=0.3)

cl_est = s["ibnr_cl_total"]
sel_est = s["ibnr_selected_total"]
var_75 = s["percentiles"]["75"]["VaR"]
var_90 = s["percentiles"]["90"]["VaR"]
var_99 = s["percentiles"]["99"]["VaR"]
tvar_99 = s["percentiles"]["99"]["TVaR"]

for val, label, col, ls in [
    (sel_est,  f"Selected: ${sel_est:,.0f}", "#000000", "-"),
    (cl_est,   f"Chain-Ladder: ${cl_est:,.0f}", "#C00000", "--"),
    (var_75,   f"VaR 75%: ${var_75:,.0f}", "#FFB000", ":"),
    (var_90,   f"VaR 90%: ${var_90:,.0f}", "#FF8C00", ":"),
    (var_99,   f"VaR 99%: ${var_99:,.0f}", "#7030A0", "-"),
    (tvar_99,  f"TVaR 99%: ${tvar_99:,.0f}", "#7030A0", "--"),
]:
    ax.axvline(val, color=col, linestyle=ls, linewidth=1.4, label=label)

ax.set_xlabel("Total IBNR Reserve ($ thousands)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title(f"Simulated IBNR Reserve Distribution — Bootstrap ODP ({s['n_sims']:,} sims)\n{s['company']} | Valuation: {s['valuation_date']}",
             fontweight="bold", fontsize=12)
ax.legend(fontsize=9, loc="upper right")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/reserve_distribution.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved output/reserve_distribution.png")

# === Chart 2: tornado / tail factor sensitivity ===
tail_values = s["tail_values"]
ibnr_by_tail = list(s["ibnr_by_tail"])
baseline_idx = tail_values.index(s["tail_paid"])
baseline = ibnr_by_tail[baseline_idx]
tail_label = f"{s['tail_paid']:.3f}"

fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#9DB3D6" if t != s["tail_paid"] else "#4472C4" for t in tail_values]
bars = ax.bar([f"{t:.3f}" for t in tail_values], ibnr_by_tail, color=colors, width=0.6, edgecolor="black", linewidth=0.5)
ax.axhline(baseline, color="#C00000", linestyle="--", linewidth=1.2,
           label=f"Selected tail ({tail_label}): ${baseline:,.0f}")
for bar, val in zip(bars, ibnr_by_tail):
    ax.text(bar.get_x() + bar.get_width()/2, val + max(ibnr_by_tail)*0.015, f"${val:,.0f}",
            ha="center", va="bottom", fontsize=9)
ax.set_xlabel("Paid Tail Factor", fontsize=11)
ax.set_ylabel("Total IBNR ($ thousands)", fontsize=11)
ax.set_title(f"Reserve Sensitivity to Paid-Loss Tail Factor\n{s['company']} | Chain-Ladder Method",
             fontweight="bold", fontsize=12)
ax.legend(fontsize=9, loc="upper left")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, max(ibnr_by_tail) * 1.15)
plt.tight_layout()
plt.savefig("output/tornado_tail.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved output/tornado_tail.png")
