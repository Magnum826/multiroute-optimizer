from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Edge:
    edge_id: str
    tail: str
    head: str
    mode: str
    distance_km: float
    cost_inr_per_tkm: float
    fixed_cost_inr_per_tonne: float
    time_days: float
    emissions_gco2e_per_tkm: float
    capacity_tonnes_per_day: float
    data_class: str


def build_edges(links: pd.DataFrame, nodes: pd.DataFrame, origin: str, destination: str) -> tuple[list[Edge], str, str]:
    modes = sorted(set(links.loc[links["mode"] != "transfer", "mode"]))
    city_ids = set(nodes["node_id"])
    if origin not in city_ids or destination not in city_ids:
        raise ValueError("Origin and destination must exist in nodes.csv")
    if origin == destination:
        raise ValueError("Origin and destination must differ")
    edges: list[Edge] = []
    for row in links.to_dict("records"):
        mode = row["mode"]
        if mode == "transfer":
            for mode_from in modes:
                for mode_to in modes:
                    if mode_from != mode_to:
                        edges.append(Edge(
                            f"{row['link_id']}-{mode_from}-{mode_to}",
                            f"{row['from_node']}|{mode_from}", f"{row['to_node']}|{mode_to}",
                            "transfer", 0.0, float(row["cost_inr_per_tkm"]), float(row["fixed_cost_inr_per_tonne"]),
                            float(row["time_days"]), float(row["emissions_gco2e_per_tkm"]), float(row["capacity_tonnes_per_day"]), row["data_class"],
                        ))
            continue
        edges.append(Edge(
            str(row["link_id"]), f"{row['from_node']}|{mode}", f"{row['to_node']}|{mode}", mode,
            float(row["distance_km"]), float(row["cost_inr_per_tkm"]), float(row["fixed_cost_inr_per_tonne"]),
            float(row["time_days"]), float(row["emissions_gco2e_per_tkm"]), float(row["capacity_tonnes_per_day"]), row["data_class"],
        ))

    source, sink = "__SOURCE__", "__SINK__"
    node_data = nodes.set_index("node_id")
    for mode in modes:
        edges.append(Edge(
            f"ACCESS-{origin}-{mode}", source, f"{origin}|{mode}", "access", 0.0, 0.0,
            float(node_data.loc[origin, f"{mode}_access_cost_inr_per_tonne"]),
            float(node_data.loc[origin, f"{mode}_access_time_days"]),
            float(node_data.loc[origin, f"{mode}_access_emissions_gco2e_per_tonne"]), float("inf"),
            str(node_data.loc[origin, "access_data_class"]),
        ))
        edges.append(Edge(
            f"EXIT-{destination}-{mode}", f"{destination}|{mode}", sink, "access", 0.0, 0.0,
            float(node_data.loc[destination, f"{mode}_access_cost_inr_per_tonne"]),
            float(node_data.loc[destination, f"{mode}_access_time_days"]),
            float(node_data.loc[destination, f"{mode}_access_emissions_gco2e_per_tonne"]), float("inf"),
            str(node_data.loc[destination, "access_data_class"]),
        ))
    return edges, source, sink
