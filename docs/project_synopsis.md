# Project synopsis

## Proposed title

**MultiRoute Optimizer: Cost–Time–Emissions Trade-offs for Multimodal Freight on the Maharashtra–Gujarat Corridor**

## Abstract

Freight planners often compare transport modes using one headline objective, even though shipment decisions also depend on elapsed time, transfer handling, access legs, service feasibility, and greenhouse-gas emissions. This project develops an auditable corridor-level decision-support prototype for a selected Maharashtra–Gujarat origin–destination lane. A mode-expanded network represents candidate road and rail links, endpoint access, and transfers. A linear program allocates daily shipment flow over feasible paths subject to link capacities. A normalized weighted objective lets the decision-maker explore cost, time, and emissions priorities, while single-objective comparisons and sensitivity scenarios expose trade-offs. The starter inputs are illustrative assumptions. A defensible empirical study requires replacing them with sourced, dated terminal, rate, transit, capacity, and India-specific emissions data and documenting the system boundary. The intended output is a reproducible Python model and interactive Streamlit dashboard, not a live routing service.

## Problem statement

For a chosen freight commodity, shipment volume, and OD pair, logistics teams need a transparent way to compare feasible door-to-door alternatives across cost, time, and emissions. National infrastructure statistics and average mode-level factors do not establish whether a particular terminal pair has a current service, what its contract rate is, or how long its actual transfer takes. The project therefore combines explicit input provenance with an optimization model and makes the uncertainty visible.

## Research question

How does the preferred road/rail allocation for a defined Maharashtra–Gujarat freight lane change as the decision-maker changes the relative importance of cost, elapsed transit time, and well-to-wheel CO₂e, and how robust is that allocation to plausible variation in rates, dwell, emissions factors, and capacity?

## Objectives

1. Define one reproducible OD lane, commodity, shipment size, and door-to-door measurement boundary.
2. Build a mode-expanded corridor graph with feasible road/rail legs, terminal transfers, and endpoint access.
3. Obtain and document lane-specific distance, rate, time, capacity, and emissions inputs from traceable sources.
4. Formulate a capacity-constrained linear flow model with a transparent normalized multi-objective score.
5. Compare cost-only, time-only, emissions-only, and selected balanced scenarios.
6. Quantify sensitivity to uncertain inputs and document when a recommendation changes.
7. Publish the code, assumptions, data dictionary, and reproducible dashboard on GitHub.

## Project contribution and novelty

The contribution should be framed as **applied decision support and data integration**, not a claim that weighted-sum optimization is new. The project can be useful through:

- An explicitly mode-expanded network that charges for transfers and pickup/final access rather than comparing line-haul rates alone.
- Joint cost, elapsed-time, and India-specific WTW CO₂e reporting on one corridor with a disclosed system boundary.
- Provenance labels and an assumption register separating public context, observed lane inputs, and scenario values.
- Sensitivity analysis showing whether a preferred mode is robust to uncertain rate, dwell, emissions, and capacity assumptions.

The exact academic novelty depends on a targeted literature review. Before claiming a gap, search recent transport optimization work for multimodal OD routing, emissions-aware objectives, India-specific emissions factors, and this corridor; record the search dates, databases, keywords, and closest comparable methods.

## Methodology

1. **Define case:** select the actual shipper lane, commodity, packaging, shipment size, terminal pair, and inclusion boundary.
2. **Collect evidence:** request dated, comparable road and rail service, price, transit, and terminal data; choose matching India emissions factors.
3. **Normalize:** document units, currencies, factor boundary, and any missing-value treatment; preserve raw records.
4. **Construct graph:** create separate location–mode states, feasible transport links, access edges, and transfer edges.
5. **Solve:** use a linear program to satisfy daily demand while respecting link capacities and minimizing the chosen normalized objective.
6. **Compare:** solve cost-only, time-only, emissions-only, and balanced-weight cases; report raw indicators for each.
7. **Stress-test:** vary uncertain rates, elapsed times, emissions factors, and capacity; identify mode/path switches and binding links.
8. **Interpret:** review the model and service feasibility with a supervisor or logistics practitioner; state data limitations and avoid causal or generalizable claims beyond the case.

## Outputs

- Python source package and editable input templates.
- Streamlit dashboard with route allocation, modal tonne-km, objective trade-offs, and sensitivity cases.
- Data-source log, assumption register, and collection protocol.
- Final report with literature review, model, data quality, scenario findings, sensitivity results, limitations, and recommendations.
- Short presentation and one-page portfolio summary.

## Starter data warning

The included corridor node points, distances, rates, times, access inputs, capacities, transfer charges, and transport emissions intensities are not empirical lane observations. Several access values are deliberately zero placeholders. The case is not ready for a real recommendation until exact terminal/service feasibility and the inputs are validated.
