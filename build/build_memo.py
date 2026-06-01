"""Render the appointed actuary memo to PDF."""
import json
import re
from weasyprint import HTML

with open("output/_summary.json") as f:
    s = json.load(f)

def k(v):
    """Format a value that is already denominated in $ thousands.

    The CAS Schedule P source data is reported in thousands of dollars, so
    we display the numbers as-is. Column headers and intro text label the unit.
    """
    return f"${v:,.0f}"

# Per-AY table rows
per_ay = s["per_ay"]
rows = []
for r in per_ay:
    rows.append(
        f"<tr><td>{r['Year']}</td>"
        f"<td>{k(r['IBNR_CL'])}</td>"
        f"<td>{k(r['IBNR_BF'])}</td>"
        f"<td>{k(r['IBNR_CC'])}</td>"
        f"<td>{k(r['IBNR_Sel'])}</td></tr>"
    )
per_ay_rows = "\n    ".join(rows)

with open("build/memo_template.html") as f:
    html = f.read()

p = s["percentiles"]
replacements = {
    "{{PER_AY_ROWS}}": per_ay_rows,
    "{{TOTAL_CL}}":  k(s["ibnr_cl_total"]),
    "{{TOTAL_BF}}":  k(s["ibnr_bf_total"]),
    "{{TOTAL_CC}}":  k(s["ibnr_cc_total"]),
    "{{TOTAL_SEL}}": k(s["ibnr_selected_total"]),
    "{{VAR_75}}":  k(p["75"]["VaR"]),
    "{{VAR_90}}":  k(p["90"]["VaR"]),
    "{{VAR_99}}":  k(p["99"]["VaR"]),
    "{{TVAR_75}}": k(p["75"]["TVaR"]),
    "{{TVAR_90}}": k(p["90"]["TVaR"]),
    "{{TVAR_99}}": k(p["99"]["TVaR"]),
}
for tag, val in replacements.items():
    html = html.replace(tag, val)

with open("output/_memo_filled.html", "w") as f:
    f.write(html)

HTML("output/_memo_filled.html", base_url=".").write_pdf("output/appointed_actuary_memo.pdf")
print("Wrote output/appointed_actuary_memo.pdf")
