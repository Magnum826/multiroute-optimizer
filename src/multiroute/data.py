from pathlib import Path

import pandas as pd


REQUIRED_NODE_COLUMNS = {
    "node_id", "name", "state", "latitude", "longitude", "node_type", "data_class", "access_data_class",
    "road_access_cost_inr_per_tonne", "road_access_time_days", "road_access_emissions_gco2e_per_tonne",
    "rail_access_cost_inr_per_tonne", "rail_access_time_days", "rail_access_emissions_gco2e_per_tonne",
}
REQUIRED_LINK_COLUMNS = {
    "link_id", "from_node", "to_node", "mode", "distance_km", "cost_inr_per_tkm",
    "time_days", "emissions_gco2e_per_tkm", "capacity_tonnes_per_day", "fixed_cost_inr_per_tonne", "data_class",
}
MODES = {"road", "rail", "transfer"}


def load_inputs(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    nodes = pd.read_csv(data_dir / "nodes.csv")
    links = pd.read_csv(data_dir / "links.csv")
    validate_inputs(nodes, links)
    return nodes, links


def validate_inputs(nodes: pd.DataFrame, links: pd.DataFrame) -> None:
    missing_nodes = REQUIRED_NODE_COLUMNS - set(nodes.columns)
    missing_links = REQUIRED_LINK_COLUMNS - set(links.columns)
    if missing_nodes or missing_links:
        raise ValueError(f"Missing columns — nodes: {sorted(missing_nodes)}; links: {sorted(missing_links)}")
    if nodes["node_id"].duplicated().any():
        raise ValueError("node_id values must be unique")
    if links["link_id"].duplicated().any():
        raise ValueError("link_id values must be unique")
    unknown = (set(links["from_node"]) | set(links["to_node"])) - set(nodes["node_id"])
    if unknown:
        raise ValueError(f"Link endpoints absent from nodes.csv: {sorted(unknown)}")
    invalid_modes = set(links["mode"]) - MODES
    if invalid_modes:
        raise ValueError(f"Unsupported modes: {sorted(invalid_modes)}")
    numeric = ["distance_km", "cost_inr_per_tkm", "fixed_cost_inr_per_tonne", "time_days", "emissions_gco2e_per_tkm", "capacity_tonnes_per_day"]
    if links[numeric].isna().any().any():
        raise ValueError("Numeric link attributes cannot be blank")
    if (links[["distance_km", "cost_inr_per_tkm", "fixed_cost_inr_per_tonne", "time_days", "emissions_gco2e_per_tkm"]] < 0).any().any():
        raise ValueError("Distance, cost, time, and emissions must be nonnegative")
    if (links["capacity_tonnes_per_day"] <= 0).any():
        raise ValueError("Every link capacity must be greater than zero")
    access_columns = [
        "road_access_cost_inr_per_tonne", "road_access_time_days", "road_access_emissions_gco2e_per_tonne",
        "rail_access_cost_inr_per_tonne", "rail_access_time_days", "rail_access_emissions_gco2e_per_tonne",
    ]
    if nodes[access_columns].isna().any().any() or (nodes[access_columns] < 0).any().any():
        raise ValueError("Access costs, times, and emissions must be present and nonnegative")
    transfer = links[links["mode"] == "transfer"]
    if (transfer["distance_km"] != 0).any():
        raise ValueError("Transfer links must have zero distance")
