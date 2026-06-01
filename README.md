# P&C Reserve Study — Private Passenger Auto

A stochastic loss-reserving analysis on a real US insurer's paid-loss triangle from the [CAS Loss Reserve Database](https://www.casact.org/research/reserve_data). Produces deterministic point estimates (Chain Ladder, Bornhuetter-Ferguson, Cape Cod), stochastic uncertainty (Mack's method, ODP bootstrap), an appointed-actuary memo, and an interactive Streamlit dashboard for what-if exploration.

## Key Findings

| Metric | Value |
|---|---|
| **Selected IBNR Reserve** | **$95.7K** (thousands) |
| Chain Ladder IBNR | $101.9K |
| Bornhuetter-Ferguson IBNR | $94.2K |
| Cape Cod IBNR | $95.4K |
| Mack standard error | $6.1K (CV 6.0%) |
| Bootstrap standard deviation | $6.8K (CV 6.7%) |
| 75th-percentile VaR | $106.3K |
| 99th-percentile VaR | $118.4K |
| 99th-percentile TVaR | $121.1K |

Company: Farm Bureau of Michigan Group (CAS GRCODE 671). Valuation date: December 31, 2007. Line of business: Private Passenger Auto Liability, net of reinsurance recoveries.

## Dashboard

![Reserve Distribution](output/reserve_distribution.png)

Run the dashboard locally:
```bash
streamlit run app.py
```

The Streamlit app lets you switch companies (any GRCODE in the dataset), adjust the tail factor, change the simulation count, and explore VaR/TVaR at any confidence level. Bootstrap and chain-ladder fits are cached per-company, so slider changes are responsive.

## Methods

| Method | Type | Purpose |
|---|---|---|
| Chain Ladder | Deterministic | Point estimate, leverages full development history |
| Bornhuetter-Ferguson | Deterministic | Prior-anchored estimate, robust for green AYs |
| Cape Cod (Stanard-Bühlmann) | Deterministic | BF with data-derived ELR |
| Mack's method | Stochastic | Closed-form SE on chain ladder, splits process and parameter risk |
| ODP Bootstrap | Stochastic | Full simulated reserve distribution → VaR, TVaR, any percentile |

The selected reserve blends the three deterministic methods on a per-accident-year basis with weights that scale with each year's maturity (Chain Ladder weighted heavily for mature years, prior-anchored methods weighted more heavily for green years). Detailed rationale and weights are in the [appointed actuary memo](output/appointed_actuary_memo.pdf).

## Repository Structure

```
pc-reserve-study/
├── README.md                       # This file
├── data/
│   ├── ppauto_pos.csv              # CAS Schedule P, private passenger auto, 1998–2007
│   └── README.md                   # Data dictionary and citation
├── notebooks/
│   ├── 01_data_prep.ipynb          # Load, profile, build triangle
│   ├── 02_deterministic.ipynb      # Chain Ladder, BF, Cape Cod
│   ├── 03_stochastic.ipynb         # Mack, Bootstrap ODP
│   └── 04_visualizations.ipynb     # Chart generation
├── src/
│   ├── triangle_utils.py           # build_triangle, calc_ata_factors, CDFs
│   ├── reserving.py                # chain_ladder, bornhuetter_ferguson, cape_cod
│   └── stochastic.py               # fit_mack, bootstrap_odp
├── app.py                          # Streamlit dashboard
├── output/
│   ├── reserve_distribution.png    # Bootstrap distribution with VaR/TVaR markers
│   ├── tornado_tail.png            # Tail factor sensitivity
│   └── appointed_actuary_memo.pdf  # Formal 2-page memo
└── requirements.txt
```

## Getting Started

```bash
git clone https://github.com/owencampbell/pc-reserve-study
cd pc-reserve-study
pip install -r requirements.txt
```

Then either:

- **Read the memo:** open `output/appointed_actuary_memo.pdf`
- **Reproduce the analysis:** run the notebooks in order (`01_data_prep` → `04_visualizations`)
- **Explore interactively:** `streamlit run app.py`

## What This Project Demonstrates

- Practical application of US actuarial reserving methods (Chain Ladder, BF, Cape Cod) on real Schedule P data
- Stochastic methods (Mack, ODP bootstrap) for capital-relevant uncertainty quantification at 99%/99.5% VaR and TVaR
- Cross-validation between independent implementations (hand-rolled NumPy vs the `chainladder` package)
- Communication of actuarial results to a non-technical audience via a formal appointed-actuary memo
- An interactive dashboard for sensitivity analysis with caching and responsive controls

## Limitations and Honest Caveats

This is a portfolio project. The appointed-actuary opinion language is illustrative — the credentials, company sign-off, and ASOP compliance assertions are not real. The underlying loss data is genuine CAS Schedule P data. Reserve numbers should not be cited as authoritative for any actual reserving exercise.

## Data Citation

Meyers, Glenn G., and Peng Shi. 2011. "Loss Reserving Data Pulled From NAIC Schedule P." Casualty Actuarial Society. https://www.casact.org/research/reserve_data

## License

MIT
