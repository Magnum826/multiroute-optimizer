# Assumption register

| ID | Assumption in starter | Status | Validation needed |
|---|---|---|---|
| A1 | Four corridor nodes approximate a northbound Mumbai–Surat–Vadodara–Ahmedabad spine | Candidate corridor abstraction | Confirm exact shipper origin/destination and usable terminal/station pairs |
| A2 | Adjacent road and rail links exist between each listed pair | Candidate links only | Confirm service/track access, routing, terminal access, and availability for selected cargo |
| A3 | Distances represent plausible segment lengths | Scenario values | Obtain route-specific road km and actual rail operational km from dated evidence |
| A4 | Road/rail costs are ₹3.2/₹1.8 per tonne-km | Scenario values | Replace with comparable door-to-door quotes; include fuel, tolls, handling, tax, surcharges, minimums, and validity |
| A5 | Transit times are deterministic leg durations | Scenario values | Measure scheduled and actual elapsed door-to-door time; report sample size and percentiles |
| A6 | Road/rail emissions are 66.3/10.6 g CO₂e per tonne-km | Public reference factors applied illustratively: SFC India heavy commercial vehicle 30–50 MT GVW WTW road class; SFC India average WTW rail intensity | Confirm vehicle payload/class, rail service boundary, factor version/data period, and use lane-specific activity data where available |
| A7 | Link capacities are 800/1,200 tonnes/day | Scenario values | Source terminal/service/vehicle capacity and time horizon; consider utilization and competing demand |
| A8 | Transfer takes 0.30–0.35 day and emits 2 g CO₂e/tonne | Scenario values | Measure dwell and terminal energy; separate handling cost and emissions boundary |
| A9 | Shipment can be split fractionally across paths | Mathematical convenience | For an indivisible load, use integer variables or limit route count |
| A10 | Rate, time, and emissions add linearly by leg | Model simplification | Check for volume discounts, fixed fees, congestion, empty running, and nonlinear service constraints |
| A11 | Pickup/terminal access/last-mile values are zero at every starter node | Scenario placeholders | Replace with terminal-specific costs, times, and emissions; confirm serviceable terminal pairs |

## Validation rules

1. Keep a source and date for every observed parameter; include the source table/page and unit.
2. Compare like-for-like shipment size, commodity, packaging, service level, and door-to-door boundary.
3. Convert currencies, tonne-km, hours/days, and CO₂e units once in a documented cleaning script.
4. Test each factor against a second independent source or a stakeholder quote where practical.
5. Preserve the current scenario file as a baseline; save validated values in a separately named versioned dataset.
6. Run low/base/high sensitivity cases, at minimum ±20% rates and ±30% transit/dwell; report whether the preferred mode changes.

No numerical output from the starter CSV should be called a validated finding.
