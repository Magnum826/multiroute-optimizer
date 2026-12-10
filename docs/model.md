# Optimization model

## Network

Each physical place is expanded into one node per mode, e.g. `(SUR, road)` and `(SUR, rail)`. Each CSV transport row is a directed leg from its source place/mode to its destination place/mode. For every listed location, a transfer edge connects road to rail and rail to road. Transfer rows use configured handling cost, time, and emissions. A super-source can enter any mode state at the chosen origin and any available state at the destination can exit to a super-sink; endpoint connectors apply the mode-specific pickup/egress inputs from `nodes.csv`.

## Decision variables

`x[e]` = tonnes/day assigned to directed edge `e`. Continuous nonnegative variables allow split flows.

## Constraints

- Flow conservation: net outflow is the requested daily tonnes at the source, net inflow is the same at the sink, and zero at other states.
- Link capacity: total tonnes/day on each physical or transfer link is at most its configured capacity.
- Nonnegativity: `x[e] >= 0`.

The dashboard currently supports one OD at a time. A multi-OD extension should use commodity-specific flow variables and shared capacity constraints.

## Metrics

For transport edge `e` and flow `x[e]`:

- Cost (INR/day) = flow × (distance × INR/(tonne-km) + fixed INR/tonne), which includes a transfer handling placeholder.
- Time (tonne-days/day) = flow × leg elapsed days. When divided by total tonnes, this is the flow-weighted average transit days. It is an approximation for split paths; actual split shipments' elapsed service times should be reported by path.
- Emissions (kg CO₂e/day) = flow × distance × g CO₂e/(tonne-km) ÷ 1,000. Transfer and endpoint access factors are g CO₂e/tonne per handling/access event.

## Objective

For selected demand `Q`, calculate road-only baseline totals `C₀, T₀, E₀`. Given normalized nonnegative weights `wC, wT, wE` (sum to one), assign each edge a score coefficient:

`wC × edge_cost/C₀ + wT × edge_time/T₀ + wE × edge_emissions/E₀`.

Minimize the sum of edge score × flow. Since the constraints and objective are linear, solve with `scipy.optimize.linprog(method="highs")`.

Weights express decision-maker preference; they are not statistically estimated. Always report all raw metrics and include single-objective runs. If capacity makes a request infeasible, lower demand or obtain better capacity evidence. Never silently relax constraints.

## Limitations and next improvements

- Fixed terminal cost is omitted; add a per-transfer INR/tonne field when sourced.
- Deterministic average time does not model schedule frequency, dwell distributions, missed connections, or service reliability.
- Fractional shipments can be unrealistic; use integer route-choice variables or a limited number of route alternatives for indivisible shipments.
- Current OD-at-a-time interface does not model competition between several lanes. The optimization core should be generalized to a multi-commodity LP before making network-wide capacity claims.
- Replace zero pickup/access and final-delivery placeholders with verified terminal-specific costs, times, and emissions.
- Add Pareto-frontier enumeration and uncertainty scenarios for a stronger research analysis.
