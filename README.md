# MultiRoute Optimizer — Maharashtra–Gujarat Freight Corridor

An auditable decision-support prototype for comparing freight paths across road and rail on a Maharashtra–Gujarat corridor. It minimizes a user-weighted combination of transport cost, transit time, and well-to-wheel greenhouse-gas emissions while respecting link capacities and handling at mode changes.

> **Research prototype:** the included network and commercial inputs are illustrative planning assumptions, not live carrier quotes, a rail timetable, or operational capacity data. Results are scenario outputs and must not be represented as observed savings. Replace the documented assumptions with dated, sourced observations before drawing empirical conclusions.

## What it does

- Builds a small, inspectable network between Mumbai, Surat, Vadodara, and Ahmedabad.
- Represents each road/rail location as a mode-specific state; transfer arcs model terminal handling.
- Uses a linear-programming single-commodity flow formulation (SciPy HiGHS) to allocate one daily OD shipment over feasible paths, with link capacity constraints.
- Allows the analyst to trade off cost, time, and emissions through normalized weights.
- Reports baseline and optimized indicators, mode split, selected legs, capacity use, and input provenance.
- Includes a Streamlit dashboard and downloadable result tables.

## Quick start

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app defaults to Mumbai → Ahmedabad. Choose an origin, destination, daily tonnes, and objective weights. Weights are normalized automatically to sum to one. Set one weight to zero to omit that objective.

## Companion project

[SupplyShield Planner](companion-projects/procurement-inventory-planner/README.md) combines supplier offer comparison with inventory planning and disruption simulation.

## Repository map

```text
.
├── app.py                         # Interactive Streamlit dashboard
├── data/
│   ├── nodes.csv                  # Corridor node coordinates and references
│   ├── links.csv                  # Illustrative candidate road/rail links
│   └── README.md                  # Data dictionary and replacement workflow
├── docs/
│   ├── project_synopsis.md        # Abstract, research question, contribution, and scope
│   ├── assumptions.md             # Assumption register and validation plan
│   ├── data_collection.md         # Real-data collection and evidence protocol
│   ├── model.md                   # Formulation, scope, and limitations
│   └── 15_day_plan.md             # Suggested winter-project work plan
├── src/multiroute/
│   ├── __init__.py
│   ├── data.py                    # Input loading and validation
│   ├── network.py                 # Mode-state and transfer network
│   └── optimizer.py               # Baselines and constrained flow optimization
├── requirements.txt
└── .gitignore
```

## Model and interpretation

The optimizer creates separate states for each `(place, mode)` pair. Road and rail legs connect these states; transfer arcs at selected terminals permit mode changes and add a handling-time/cost/emissions penalty. A shipment can be split fractionally across paths. The current model solves one OD shipment at a time; simultaneous OD demand competing for shared capacities is a future extension.

The scalar objective is a weighted sum of normalized cost, elapsed time, and CO₂e. Each metric is divided by its road-only baseline for the selected OD and demand. That makes weights interpretable as relative emphasis but does not remove the analyst's responsibility to justify them. Always compare the three raw indicators alongside the weighted score.

Read the [project synopsis](docs/project_synopsis.md), [model note](docs/model.md), [assumption register](docs/assumptions.md), and [data collection plan](docs/data_collection.md) before using results in a report.

## Data status

| Input | Included status | How to improve it |
|---|---|---|
| Node names and approximate coordinates | Publicly identifiable places; coordinates are approximate display points | Replace with terminal/station coordinates from verified operator or government sources |
| Road/rail access cost, time, and emissions | Zero placeholders for pickup/access and delivery/egress | Replace in `nodes.csv` with origin/destination-specific data |
| Link distance | Illustrative corridor segment length | Measure actual road route distance and rail route/operational distance from dated sources |
| Road/rail cost per tonne-km | Scenario assumptions | Collect written tariff/quote, commodity, service, date, accessorials, and load basis |
| Transit days | Scenario assumptions | Collect scheduled and actual door-to-door observations, including dwell and handling |
| Capacity | Scenario assumptions | Obtain daily/weekly capacity and its source/time period; otherwise remove capacity claims |
| Road/rail emissions | India-specific WTW reference factors: 66.3 g/t-km for the cited heavy truck class; 10.6 g/t-km average rail | Match the actual truck payload/service class and rail boundary; cite the chosen factor version |
| Terminal handling | Scenario assumptions | Obtain terminal, cargo, unit, and tariff/handling time observations |

## Reproducibility checklist

1. Keep untouched source files in `data/raw/` (create it when needed); record URL, publisher, access date, version, unit, and license in `data/source_log.csv`.
2. Preserve raw values; put cleaned values in a separate file and document every conversion.
3. Change `data_class` to `observed` only when the row has an auditable source and matching unit. Never relabel simulated values as observed.
4. Run the optimizer under cost-only, time-only, emissions-only, and balanced weights; discuss the resulting trade-offs.
5. Sensitivity-test rates, dwell, and emissions factors and report ranges, not just one preferred scenario.
6. Archive the input CSVs and app configuration used to produce each report.

## Sources to start with

- [DFCCIL Annual Report 2022–23](https://dfccil.com/images/uploads/img/DFCCIL_Annual-Report-2022-23_UTEY.pdf) — Western DFC route/state lengths and corridor map (historical infrastructure reference; confirm current operating status and access at the exact terminals used).
- [Smart Freight Centre India — India Default GHG Emission Values](https://smart-freight-centre-media.s3.amazonaws.com/documents/India_Default_GHG_Emission_Values_SFC_INDIA_V1_3.pdf) — India-specific road/rail freight emissions aligned with GLEC Framework v3.1 / ISO 14083. Use the relevant tables and disclose WTW/TTW boundary and vehicle class.
- [Economic Survey 2025–26, Statistical Appendix](https://www.indiabudget.gov.in/economicsurvey/doc/Statistical-Appendix-in-English.pdf) — national railway freight context and commodity loading; this is not lane-level OD data.
- [Ministry of Ports, Shipping and Waterways — Inland Water Transport](https://shipmin.gov.in/en/node/443) — national waterway operational context. No inland-waterway leg is assumed in this corridor starter network.

## Research contribution

The defensible contribution is a transparent corridor-level decision model that combines a feasible mode-transfer network, shipment-specific operating constraints, India-specific emissions factors, and explicit uncertainty/sensitivity analysis. A weighted-sum optimizer by itself is not novel. The research value should come from validated corridor inputs, a carefully defined door-to-door system boundary, and evidence that the modal-choice recommendation remains stable under plausible rate, dwell, and capacity variation.

## Limitations

- The CSV is an educational scenario, not evidence of actual service availability, tariffs, travel times, or capacity.
- Road/rail values are averages/scenarios and do not reflect vehicle class, commodity, backhaul, train service, terminal pair, congestion, weather, or shipment contracts.
- Emissions are operational transport estimates; current starter values omit separately measured terminal energy and infrastructure lifecycle emissions.
- Fractional flow can split one shipment. If shipments are indivisible or require a single route, formulate a mixed-integer path-choice model.
- The model has no stochastic delays, service calendars, frequency, missed connections, or reliability constraints.
- The user must verify terminal connectivity and current service availability before interpreting a multimodal path as actionable.

## Citation

When adapting this prototype, cite the source data you actually use and the Smart Freight Centre India emissions dataset version. Cite this repository as a student decision-support prototype; do not claim carrier validation unless you obtain it.
