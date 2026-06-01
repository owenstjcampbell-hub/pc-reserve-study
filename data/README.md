# Data Dictionary

## Source

CAS Loss Reserve Database, private passenger auto subset.

**Citation:** Meyers, Glenn G., and Peng Shi. 2011. *Loss Reserving Data Pulled From NAIC Schedule P.* Casualty Actuarial Society. https://www.casact.org/research/reserve_data

**File:** `ppauto_pos.csv`

## Structure

Long-format dataframe, one row per (company × accident year × development lag) combination. The dataset is constructed from NAIC Annual Statement Schedule P filings (1998–2017 evaluation dates) and provides a complete 10×10 cumulative-loss triangle per company, with all cells populated by the time of the database publication.

| Column | Description |
|---|---|
| `GRCODE` | NAIC company code (group or single-entity insurer) |
| `GRNAME` | NAIC company name |
| `AccidentYear` | Accident year (1998–2007) |
| `DevelopmentYear` | Calendar year of observation |
| `DevelopmentLag` | Development period in years (1 = 12 months, 10 = 120 months) |
| `IncurredLosses` | Incurred losses + ALAE, reported at year-end |
| `CumPaidLoss` | Cumulative paid losses + ALAE, net of ceded recoveries |
| `BulkLoss` | Bulk and IBNR reserves on **net** losses + DCC expenses |
| `EarnedPremDIR` | Premiums earned at incurral year — direct + assumed |
| `EarnedPremCeded` | Premiums earned at incurral year — ceded |
| `EarnedPremNet` | Premiums earned at incurral year — net (DIR − Ceded) |
| `PostedReserves2007` | Posted reserves from Underwriting and Investment Exhibit Part 2A |
| `Single` | 1 = single entity, 0 = group insurer |

## Basis Notes

- `BulkLoss` is explicitly net of reinsurance per the source documentation. `CumPaidLoss` and `IncurredLosses` are also net by Schedule P convention, though the variable descriptions don't state this explicitly. **Use `EarnedPremNet` (not `EarnedPremDIR`) as the premium denominator** when computing loss ratios against `CumPaidLoss`/`IncurredLosses` to maintain a consistent net basis.
- `EarnedPremDIR` includes both direct and assumed reinsurance premium per the source documentation. The identity `EarnedPremNet = EarnedPremDIR − EarnedPremCeded` holds across the dataset.
- A small number of rows (26 of 1,325 company-AYs) have `EarnedPremCeded < 0`, indicating reinsurance commutations, return premium adjustments, or similar one-off reporting effects. The most pronounced case in this analysis is GRCODE 671 / AY 1998, where ceded premium is −$37,998. Such rows are mathematically consistent but produce anomalous DIR-based loss ratios; net-basis ratios remain reasonable.

## As-of Date

The published data spans calendar years 1998–2017 of evaluations. For this study we treat the data as-of 12/31/2007 by masking cells where `AccidentYear + DevelopmentLag − 1 > 2007`. This simulates a real reserving exercise where only triangular (not square) data is available.

## Selected Company

`GRCODE = 671` (Farm Bureau of Michigan Group) was selected from the 65 companies with complete 10×10 triangles. This carrier shows a stable development pattern with no anomalous loss-ratio or development-factor years (apart from the 1998 ceded-premium quirk noted above), making it well-suited for an illustrative reserve study.

## License

The CAS Loss Reserve Database is distributed by the Casualty Actuarial Society for research and educational use. See [casact.org/research/reserve_data](https://www.casact.org/research/reserve_data) for terms.
