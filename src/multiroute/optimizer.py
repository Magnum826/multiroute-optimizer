import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .network import Edge, build_edges


METRICS = ("cost", "time", "emissions")


def _edge_metrics(edge: Edge, flow: float) -> tuple[float, float, float]:
    cost = flow * (edge.distance_km * edge.cost_inr_per_tkm + edge.fixed_cost_inr_per_tonne)
    time_tonnes_days = flow * edge.time_days
    emissions_kg = flow * edge.distance_km * edge.emissions_gco2e_per_tkm / 1000.0
    if edge.mode in {"transfer", "access"}:
        emissions_kg = flow * edge.emissions_gco2e_per_tkm / 1000.0
    return cost, time_tonnes_days, emissions_kg


def _road_baseline(links: pd.DataFrame, nodes: pd.DataFrame, origin: str, destination: str, tonnes_per_day: float) -> dict[str, float]:
    road = links[links["mode"] == "road"].copy()
    node_ids = sorted(set(road["from_node"]) | set(road["to_node"]))
    distance = {node: float("inf") for node in node_ids}
    path = {node: [] for node in node_ids}
    distance[origin] = 0.0
    # Small nonnegative network; Bellman-Ford-style relaxation avoids extra graph dependencies.
    for _ in range(max(0, len(nodes) - 1)):
        changed = False
        for row in road.to_dict("records"):
            left, right = row["from_node"], row["to_node"]
            candidate = distance.get(left, float("inf")) + float(row["distance_km"])
            if candidate < distance.get(right, float("inf")):
                distance[right] = candidate
                path[right] = path.get(left, []) + [row]
                changed = True
        if not changed:
            break
    if not path.get(destination):
        raise ValueError(f"No road-only baseline path exists for {origin} → {destination}")
    totals = {"cost": 0.0, "time": 0.0, "emissions": 0.0}
    for row in path[destination]:
        totals["cost"] += tonnes_per_day * (float(row["distance_km"]) * float(row["cost_inr_per_tkm"]) + float(row.get("fixed_cost_inr_per_tonne", 0)))
        totals["time"] += tonnes_per_day * float(row["time_days"])
        totals["emissions"] += tonnes_per_day * float(row["distance_km"]) * float(row["emissions_gco2e_per_tkm"]) / 1000.0
    node_data = nodes.set_index("node_id")
    origin_node, destination_node = node_data.loc[origin], node_data.loc[destination]
    totals["cost"] += tonnes_per_day * (float(origin_node["road_access_cost_inr_per_tonne"]) + float(destination_node["road_access_cost_inr_per_tonne"]))
    totals["time"] += tonnes_per_day * (float(origin_node["road_access_time_days"]) + float(destination_node["road_access_time_days"]))
    totals["emissions"] += tonnes_per_day * (float(origin_node["road_access_emissions_gco2e_per_tonne"]) + float(destination_node["road_access_emissions_gco2e_per_tonne"])) / 1000.0
    totals["road_path"] = " → ".join([origin] + [row["to_node"] for row in path[destination]])
    return totals


def optimize(
    links: pd.DataFrame,
    nodes: pd.DataFrame,
    origin: str,
    destination: str,
    tonnes_per_day: float,
    weights: dict[str, float],
) -> dict:
    if tonnes_per_day <= 0:
        raise ValueError("Daily shipment tonnes must be positive")
    raw_weights = np.array([float(weights.get(metric, 0.0)) for metric in METRICS])
    if np.any(raw_weights < 0) or not np.isfinite(raw_weights).all() or raw_weights.sum() <= 0:
        raise ValueError("Objective weights must be finite, nonnegative, and have a positive sum")
    normalized = raw_weights / raw_weights.sum()

    baseline = _road_baseline(links, nodes, origin, destination, tonnes_per_day)
    scales = {metric: max(float(baseline[metric]), 1e-9) for metric in METRICS}
    edges, source, sink = build_edges(links, nodes, origin, destination)
    states = sorted({edge.tail for edge in edges} | {edge.head for edge in edges})
    state_index = {state: i for i, state in enumerate(states)}

    objective = []
    for edge in edges:
        edge_cost, edge_time, edge_emissions = _edge_metrics(edge, 1.0)
        objective.append(
            normalized[0] * edge_cost / scales["cost"]
            + normalized[1] * edge_time / scales["time"]
            + normalized[2] * edge_emissions / scales["emissions"]
        )

    a_eq = np.zeros((len(states), len(edges)))
    b_eq = np.zeros(len(states))
    b_eq[state_index[source]] = tonnes_per_day
    b_eq[state_index[sink]] = -tonnes_per_day
    for j, edge in enumerate(edges):
        a_eq[state_index[edge.tail], j] += 1.0
        a_eq[state_index[edge.head], j] -= 1.0
    bounds = [(0, None)] * len(edges)
    capacity_indices = [j for j, edge in enumerate(edges) if np.isfinite(edge.capacity_tonnes_per_day)]
    a_ub = np.eye(len(edges))[capacity_indices]
    b_ub = np.array([edges[j].capacity_tonnes_per_day for j in capacity_indices])
    result = linprog(
        c=np.asarray(objective), A_eq=a_eq, b_eq=b_eq,
        bounds=bounds,
        method="highs",
        # One inequality row per finite-capacity edge.
        A_ub=a_ub,
        b_ub=b_ub,
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}. Check link connectivity, capacities, and demand.")

    selected = []
    totals = {"cost": 0.0, "time": 0.0, "emissions": 0.0}
    mode_tonne_km = {"road": 0.0, "rail": 0.0}
    for edge, flow in zip(edges, result.x):
        flow = float(flow)
        if flow <= max(1e-7, tonnes_per_day * 1e-8):
            continue
        cost, time, emissions = _edge_metrics(edge, flow)
        totals["cost"] += cost
        totals["time"] += time
        totals["emissions"] += emissions
        if edge.mode in {"road", "rail"}:
            mode_tonne_km[edge.mode] += flow * edge.distance_km
        selected.append({
            "link_id": edge.edge_id, "from_state": edge.tail, "to_state": edge.head,
            "mode": edge.mode, "tonnes_per_day": flow, "distance_km": edge.distance_km,
            "cost_inr_per_day": cost, "tonne_days_per_day": time,
            "emissions_kgco2e_per_day": emissions, "data_class": edge.data_class,
            "capacity_tonnes_per_day": edge.capacity_tonnes_per_day,
            "capacity_utilization_pct": (flow / edge.capacity_tonnes_per_day * 100) if np.isfinite(edge.capacity_tonnes_per_day) else 0,
        })

    baseline_per_tonne = {m: baseline[m] / tonnes_per_day for m in METRICS}
    optimized_per_tonne = {m: totals[m] / tonnes_per_day for m in METRICS}
    reductions = {
        m: (1 - optimized_per_tonne[m] / baseline_per_tonne[m]) * 100 if baseline_per_tonne[m] else 0.0
        for m in METRICS
    }
    legs = pd.DataFrame(selected)
    return {
        "status": result.message,
        "objective_score": float(result.fun),
        "weights": {metric: float(weight) for metric, weight in zip(METRICS, normalized)},
        "baseline": baseline,
        "baseline_per_tonne": baseline_per_tonne,
        "optimized": totals,
        "optimized_per_tonne": optimized_per_tonne,
        "reduction_pct": reductions,
        "mode_tonne_km_per_day": mode_tonne_km,
        "legs": legs,
        "has_nonobserved_inputs": bool((links["data_class"] != "observed").any() or (nodes["access_data_class"] != "observed").any()),
        "raw_weights": dict(zip(METRICS, raw_weights.tolist())),
    }
