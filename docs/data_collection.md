# Real-data collection plan

## Research question

For a specified freight commodity and shipment size between a defined Maharashtra origin and Gujarat destination, how do feasible road, rail, and road–rail alternatives compare on door-to-door cost, elapsed time, and well-to-wheel CO₂e, and how sensitive is the preferred alternative to operating assumptions?

## Scope boundary

Start with Mumbai-area origin to Ahmedabad-area destination (or one actual shipper lane). Record origin/destination terminal, commodity, tonnes, equipment, service level, observation dates, and whether each metric includes pickup, terminal dwell, transfer, last mile, tolls, fuel, taxes, and empty repositioning. The starter network is only a case-study scaffold.

## Collection matrix

| Field | Preferred source | Fallback | Evidence to retain |
|---|---|---|---|
| Node/terminal location and access | Operator terminal/station directory and written confirmation | Government corridor map; geocode only for display | Source URL, terminal name/code, coordinate method, access condition |
| Road route km/time | Carrier quote or dated route plan | OpenStreetMap routing export, marked estimated | Date/time, vehicle class, route profile, assumptions |
| Rail service, route km, scheduled transit | Indian Railways/CONCOR/terminal schedule or written operator response | DFCCIL reports for infrastructure context only | Station pair, service frequency, schedule, actual vs planned distinction |
| Road and rail price | Comparable written carrier/operator quote | Published tariff or structured survey | Quote date, shipment size, commodity, inclusions, validity, taxes |
| Handling cost and dwell | Terminal tariff and observed arrival/departure timestamps | Structured interview with explicit range | Terminal, cargo/equipment, sample count, unit, date |
| Capacity/availability | Operator slot/service capacity and utilization | Remove capacity constraint; run sensitivity only | Capacity unit/time window, source, other-demand caveat |
| Emissions | Smart Freight Centre India factors for the closest matching class, or primary fuel/energy data | India GHG Program factor with stated boundary | Factor version, page/table, class, WTW/TTW, gCO₂e/t-km |
| Demand volume | Shipper/commodity-specific records with permission | Public national totals for context only | Aggregation period, anonymization, missingness |

## Practical sequence (2–3 weeks)

1. Select one commodity and one OD lane; request written rates and service information from at least two providers per mode.
2. Gather official infrastructure and emissions references. Infrastructure existence does not prove service availability.
3. Record each parameter and evidence in `data/source_log.csv`; preserve source documents in `data/raw/` where licensing permits.
4. Normalize units into the `links.csv` schema, keeping raw input untouched.
5. Ask a logistics practitioner or faculty supervisor to review feasible terminals, handling assumptions, and inclusion boundaries.
6. Run three single-objective cases and at least three balanced weight scenarios. Perturb uncertain parameters and note mode/path changes.
7. Present data gaps, ranges, and assumptions beside every chart/table. Do not infer lane-specific rates from national averages.

## Starter source references

- DFCCIL Annual Report 2022–23: corridor alignment, state route length, and infrastructure context. It does not provide the end-to-end freight quote, capacity, schedule, or terminal access needed by this optimizer.
- Smart Freight Centre India, *India Default GHG Emission Values* (May 2025): India-specific freight emissions methodology/factors. Choose an applicable road vehicle class and rail service boundary from the actual tables.
- Economic Survey 2025–26 Statistical Appendix: national railway commodity-loading context only; it is not OD-level shipment data.
- MoPSW Inland Water Transport page: national IWT context. The current starter network intentionally does not invent a waterway connection for this corridor.
