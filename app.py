from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from multiroute.data import load_inputs, validate_inputs  # noqa: E402
from multiroute.optimizer import optimize  # noqa: E402


st.set_page_config(page_title="MultiRoute Optimizer", page_icon="🚚", layout="wide")


@st.cache_data
def load_default_data():
    return load_inputs(ROOT / "data")


def read_upload(upload, fallback):
    return pd.read_csv(upload) if upload is not None else fallback.copy()


def run_solution(links, nodes, origin, destination, demand, weights):
    return optimize(links, nodes, origin, destination, demand, weights)


st.title("MultiRoute Optimizer")
st.caption("Maharashtra–Gujarat corridor | Cost · time · emissions | Research prototype")
st.warning(
    "The included lane costs, times, capacities, transfer values, and distances are scenario assumptions. "
    "The dashboard does not provide live carrier quotes or prove that each candidate terminal pair has a bookable service. "
    "Replace these inputs with dated, sourced observations before reporting real-world savings.",
    icon="⚠️",
)

try:
    default_nodes, default_links = load_default_data()
except Exception as exc:
    st.error(f"Could not load the repository data: {exc}")
    st.stop()

with st.sidebar:
    st.header("Scenario")
    uploaded_nodes = st.file_uploader("Optional replacement nodes.csv", type="csv", key="nodes")
    uploaded_links = st.file_uploader("Optional replacement links.csv", type="csv", key="links")
    try:
        nodes = read_upload(uploaded_nodes, default_nodes)
        links = read_upload(uploaded_links, default_links)
        validate_inputs(nodes, links)
    except Exception as exc:
        st.error(f"Uploaded data did not pass validation: {exc}")
        st.stop()

    node_names = nodes.set_index("node_id")["name"].to_dict()
    ids = list(nodes["node_id"])
    preferred_origin = "MUM" if "MUM" in ids else ids[0]
    preferred_destination = "AHM" if "AHM" in ids else ids[-1]
    origin = st.selectbox("Origin", ids, index=ids.index(preferred_origin), format_func=lambda x: f"{node_names[x]} ({x})")
    destination_choices = [node_id for node_id in ids if node_id != origin]
    preferred_dest = preferred_destination if preferred_destination in destination_choices else destination_choices[-1]
    destination = st.selectbox("Destination", destination_choices, index=destination_choices.index(preferred_dest), format_func=lambda x: f"{node_names[x]} ({x})")
    demand = st.number_input("Shipment volume (tonnes/day)", min_value=1.0, max_value=5000.0, value=100.0, step=10.0)
    st.divider()
    st.subheader("Objective weights")
    w_cost = st.slider("Cost importance", 0, 100, 40)
    w_time = st.slider("Time importance", 0, 100, 30)
    w_emissions = st.slider("Emissions importance", 0, 100, 30)
    st.caption("Weights are relative preferences and are normalized automatically.")
    cost_mult = st.slider("Cost sensitivity (%)", 0, 40, 20, 5)
    time_mult = st.slider("Time sensitivity (%)", 0, 50, 30, 5)
    emissions_mult = st.slider("Emissions sensitivity (%)", 0, 50, 30, 5)

weights = {"cost": w_cost, "time": w_time, "emissions": w_emissions}
if sum(weights.values()) == 0:
    st.error("Set at least one objective weight above zero.")
    st.stop()

try:
    selected = run_solution(links, nodes, origin, destination, demand, weights)
except (ValueError, RuntimeError) as exc:
    st.error(str(exc))
    st.info("Check that the selected origin and destination are connected and that daily demand fits the configured link capacities.")
    st.stop()

st.subheader(f"Recommended allocation: {node_names[origin]} → {node_names[destination]}")
st.caption(
    f"LP status: {selected['status']} · normalized weights — "
    f"cost {selected['weights']['cost']:.0%}, time {selected['weights']['time']:.0%}, "
    f"emissions {selected['weights']['emissions']:.0%}"
)

baseline = selected["baseline_per_tonne"]
optimized = selected["optimized_per_tonne"]
col1, col2, col3 = st.columns(3)
col1.metric("Transport cost / tonne", f"₹{optimized['cost']:,.0f}", f"{selected['reduction_pct']['cost']:+.1f}% vs road-only")
col2.metric("Flow-weighted time / tonne", f"{optimized['time']:.2f} days", f"{selected['reduction_pct']['time']:+.1f}% vs road-only")
col3.metric("Transport emissions / tonne", f"{optimized['emissions']:.2f} kg CO₂e", f"{selected['reduction_pct']['emissions']:+.1f}% vs road-only")
st.caption(
    f"Road-only reference: ₹{baseline['cost']:,.0f}/tonne · {baseline['time']:.2f} days/tonne · "
    f"{baseline['emissions']:.2f} kg CO₂e/tonne. A negative change indicates a worse result than that reference."
)

tab_explain, tab_network, tab_compare, tab_data, tab_method = st.tabs(["How it works", "Network & allocation", "Trade-offs & sensitivity", "Input data", "Method & sources"])

with tab_explain:
    st.markdown("### Follow one shipment through the model")
    st.caption("This walkthrough updates whenever you change the shipment, route, or objective weights in the sidebar.")
    step1, step2, step3, step4 = st.columns(4)
    step1.markdown(f"**1 · Shipment**\n\n{node_names[origin]} → {node_names[destination]}\n\n{demand:,.0f} tonnes/day")
    step2.markdown("**2 · Candidate paths**\n\nRoad and rail links connect mode-specific city nodes. Transfer links let freight change mode.")
    step3.markdown("**3 · Optimization**\n\nMeet the full shipment demand, respect link capacities, and minimize the weighted objective.")
    step4.markdown("**4 · Read the result**\n\nFlow width shows tonnes/day. The table below shows how each selected link contributes.")

    explain_left, explain_right = st.columns([1.35, 1])
    with explain_left:
        st.markdown("#### Your shipment allocation")
        legs = selected["legs"]
        states = list(dict.fromkeys(legs["from_state"].tolist() + legs["to_state"].tolist()))
        state_index = {state: index for index, state in enumerate(states)}

        def state_label(state):
            if state == "__SOURCE__":
                return "Shipment starts"
            if state == "__SINK__":
                return "Shipment delivered"
            node_id, mode = state.split("|", 1)
            return f"{node_names.get(node_id, node_id)} · {mode.title()}"

        sankey = go.Figure(go.Sankey(
            arrangement="snap",
            node={"label": [state_label(state) for state in states], "pad": 18, "thickness": 18, "color": "#315d78"},
            link={
                "source": [state_index[state] for state in legs["from_state"]],
                "target": [state_index[state] for state in legs["to_state"]],
                "value": legs["tonnes_per_day"].tolist(),
                "label": [f"{row.link_id} · {row.mode}" for row in legs.itertuples()],
                "color": ["rgba(223,123,34,0.55)" if mode == "road" else "rgba(37,112,168,0.55)" if mode == "rail" else "rgba(110,110,110,0.45)" for mode in legs["mode"]],
                "customdata": legs[["capacity_utilization_pct", "cost_inr_per_day", "emissions_kgco2e_per_day"]].to_numpy(),
                "hovertemplate": "%{label}<br>Flow: %{value:.1f} tonnes/day<br>Capacity used: %{customdata[0]:.1f}%<br>Cost: ₹%{customdata[1]:,.0f}/day<br>Emissions: %{customdata[2]:.2f} kg CO₂e/day<extra></extra>",
            },
        ))
        sankey.update_layout(height=480, margin={"l": 5, "r": 5, "t": 10, "b": 10}, font={"size": 12})
        st.plotly_chart(sankey, use_container_width=True)
        st.caption("Hover over a band for tonnes/day, link capacity use, daily cost, and daily emissions. Gray bands indicate transfers or endpoint access.")

    with explain_right:
        st.markdown("#### How the weights form the score")
        ratios = []
        weighted_sum = 0.0
        for metric, display in [("cost", "Cost"), ("time", "Time"), ("emissions", "Emissions")]:
            ratio = selected["optimized_per_tonne"][metric] / max(selected["baseline_per_tonne"][metric], 1e-9)
            contribution = selected["weights"][metric] * ratio
            weighted_sum += contribution
            ratios.append({
                "Measure": display,
                "Weight": selected["weights"][metric],
                "Result / road reference": ratio,
                "Weighted contribution": contribution,
            })
        st.latex(r"\text{Score}=w_C\frac{C}{C_0}+w_T\frac{T}{T_0}+w_E\frac{E}{E_0}")
        st.dataframe(
            pd.DataFrame(ratios).style.format({"Weight": "{:.0%}", "Result / road reference": "{:.2f}×", "Weighted contribution": "{:.3f}"}),
            hide_index=True, use_container_width=True,
        )
        st.metric("Weighted score for this allocation", f"{weighted_sum:.3f}")
        st.caption("C₀, T₀, and E₀ are the road-only reference for the same shipment. A lower score is preferred under these selected weights; it is not money or a percentage saving.")
        st.markdown("#### Where the three numbers come from")
        st.markdown(
            f"- **Cost:** ₹{optimized['cost']:,.0f} per tonne, added across the selected links and access/transfer events.\n"
            f"- **Time:** {optimized['time']:.2f} flow-weighted days per tonne, added across legs and handling.\n"
            f"- **Emissions:** {optimized['emissions']:.2f} kg CO₂e per tonne, from link tonne-km factors plus access/handling factors."
        )
        st.info("The starter data is mainly scenario input. The rail access and first/last-mile fields start at zero, so add real terminal access values before relying on a road-versus-rail comparison.")

with tab_network:
    left, right = st.columns([1.45, 1])
    with left:
        fig = go.Figure()
        locations = nodes.set_index("node_id")
        for mode, color in [("road", "#df7b22"), ("rail", "#2570a8")]:
            mode_links = links[links["mode"] == mode]
            for _, row in mode_links.iterrows():
                a = locations.loc[row["from_node"]]
                b = locations.loc[row["to_node"]]
                fig.add_trace(go.Scattermap(
                    lon=[a["longitude"], b["longitude"]], lat=[a["latitude"], b["latitude"]],
                    mode="lines", line={"width": 4, "color": color}, opacity=0.7,
                    name=f"{mode.title()} candidate link", legendgroup=mode,
                    hovertemplate=f"{node_names[row['from_node']]} → {node_names[row['to_node']]}<br>{mode.title()} · {row['distance_km']} km<br>Status: {row['data_class']}<extra></extra>",
                ))
        for _, row in nodes.iterrows():
            fig.add_trace(go.Scattermap(
                lon=[row["longitude"]], lat=[row["latitude"]], mode="markers+text",
                marker={"size": 12, "color": "#17324d"}, text=[row["name"]], textposition="top right",
                name="Places", hovertemplate=f"{row['name']}, {row['state']}<br>Approximate display coordinate<extra></extra>",
                showlegend=False,
            ))
        fig.update_layout(
            map={"style": "open-street-map", "zoom": 5, "center": {"lat": float(nodes["latitude"].mean()), "lon": float(nodes["longitude"].mean())}},
            height=500, margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend={"orientation": "h", "y": 1.03},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Lines are candidate links in the starter graph. Their presence does not confirm a bookable service; city points are approximate.")

    with right:
        st.markdown("#### Daily mode allocation")
        mode_values = selected["mode_tonne_km_per_day"]
        mode_frame = pd.DataFrame([{"Mode": mode.title(), "Tonne-km/day": tonnes} for mode, tonnes in mode_values.items()])
        if mode_frame.empty:
            st.info("No transport flow was assigned.")
        else:
            bar = px.bar(mode_frame, x="Mode", y="Tonne-km/day", color="Mode", color_discrete_map={"Road": "#df7b22", "Rail": "#2570a8"})
            bar.update_layout(showlegend=False, margin={"l": 0, "r": 0, "t": 10, "b": 0})
            st.plotly_chart(bar, use_container_width=True)
        st.markdown("#### Selected legs and transfers")
        st.dataframe(
            selected["legs"].rename(columns={"from_state": "From (place|mode)", "to_state": "To (place|mode)", "mode": "Mode", "tonnes_per_day": "Tonnes/day", "distance_km": "Km", "cost_inr_per_day": "₹/day", "emissions_kgco2e_per_day": "kg CO₂e/day", "capacity_utilization_pct": "Capacity used %"})[["link_id", "From (place|mode)", "To (place|mode)", "Mode", "Tonnes/day", "Km", "₹/day", "kg CO₂e/day", "Capacity used %"]],
            hide_index=True, use_container_width=True,
        )
        csv_bytes = selected["legs"].to_csv(index=False).encode("utf-8")
        st.download_button("Download allocation CSV", csv_bytes, "multiroute_allocation.csv", "text/csv")

with tab_compare:
    st.markdown("#### Single-objective reference cases")
    profiles = {
        "Cost only": {"cost": 1, "time": 0, "emissions": 0},
        "Time only": {"cost": 0, "time": 1, "emissions": 0},
        "Emissions only": {"cost": 0, "time": 0, "emissions": 1},
        "Selected weights": weights,
    }
    comparison = []
    profile_results = {}
    for name, profile in profiles.items():
        try:
            result = run_solution(links, nodes, origin, destination, demand, profile)
            profile_results[name] = result
            comparison.append({
                "Scenario": name,
                "Cost (₹/tonne)": result["optimized_per_tonne"]["cost"],
                "Time (days/tonne)": result["optimized_per_tonne"]["time"],
                "Emissions (kg CO₂e/tonne)": result["optimized_per_tonne"]["emissions"],
            })
        except (ValueError, RuntimeError) as exc:
            st.warning(f"{name} case did not solve: {exc}")
    comparison_df = pd.DataFrame(comparison)
    st.dataframe(comparison_df.style.format({"Cost (₹/tonne)": "₹{:,.0f}", "Time (days/tonne)": "{:.2f}", "Emissions (kg CO₂e/tonne)": "{:.2f}"}), hide_index=True, use_container_width=True)
    if not comparison_df.empty:
        metric_columns = st.columns(3)
        for column, metric, title, color in zip(
            metric_columns,
            ["Cost (₹/tonne)", "Time (days/tonne)", "Emissions (kg CO₂e/tonne)"],
            ["Cost per tonne", "Transit days per tonne", "CO₂e kg per tonne"],
            ["#2570a8", "#df7b22", "#418b62"],
        ):
            chart = px.bar(comparison_df, x="Scenario", y=metric, title=title, color_discrete_sequence=[color])
            chart.update_layout(margin={"l": 0, "r": 0, "t": 45, "b": 0}, xaxis_title=None, yaxis_title=None)
            column.plotly_chart(chart, use_container_width=True)
    st.markdown("#### Joint uncertainty range")
    st.caption("Stress test applies the selected low/high multipliers uniformly to all candidate transport rates, times, and emissions intensities. This is a scenario envelope, not a statistical confidence interval.")
    sensitivity_rows = []
    for name, factor in [("Low", (1-cost_mult/100, 1-time_mult/100, 1-emissions_mult/100)), ("Base", (1, 1, 1)), ("High", (1+cost_mult/100, 1+time_mult/100, 1+emissions_mult/100))]:
        adjusted = links.copy()
        adjusted_nodes = nodes.copy()
        adjusted["cost_inr_per_tkm"] = adjusted["cost_inr_per_tkm"] * factor[0]
        adjusted["fixed_cost_inr_per_tonne"] = adjusted["fixed_cost_inr_per_tonne"] * factor[0]
        adjusted["time_days"] = adjusted["time_days"] * factor[1]
        adjusted["emissions_gco2e_per_tkm"] = adjusted["emissions_gco2e_per_tkm"] * factor[2]
        for access_column in ["road_access_cost_inr_per_tonne", "rail_access_cost_inr_per_tonne"]:
            adjusted_nodes[access_column] *= factor[0]
        for access_column in ["road_access_time_days", "rail_access_time_days"]:
            adjusted_nodes[access_column] *= factor[1]
        for access_column in ["road_access_emissions_gco2e_per_tonne", "rail_access_emissions_gco2e_per_tonne"]:
            adjusted_nodes[access_column] *= factor[2]
        try:
            result = run_solution(adjusted, adjusted_nodes, origin, destination, demand, weights)
            sensitivity_rows.append({"Case": name, "Cost (₹/tonne)": result["optimized_per_tonne"]["cost"], "Time (days/tonne)": result["optimized_per_tonne"]["time"], "Emissions (kg CO₂e/tonne)": result["optimized_per_tonne"]["emissions"]})
        except (ValueError, RuntimeError) as exc:
            st.warning(f"{name} sensitivity case did not solve: {exc}")
    st.dataframe(pd.DataFrame(sensitivity_rows).style.format({"Cost (₹/tonne)": "₹{:,.0f}", "Time (days/tonne)": "{:.2f}", "Emissions (kg CO₂e/tonne)": "{:.2f}"}), hide_index=True, use_container_width=True)
    st.info("The weighted objective can choose a different mode mix as weights change. Report raw cost, time, and emissions together, and explain the weights used.")

with tab_data:
    input_classes = pd.concat([links["data_class"], nodes["access_data_class"]], ignore_index=True)
    data_class_counts = input_classes.value_counts().rename_axis("Data class").reset_index(name="Rows")
    st.markdown("#### Input provenance status")
    st.dataframe(data_class_counts, hide_index=True, use_container_width=True)
    if selected["has_nonobserved_inputs"]:
        st.warning("At least one link or endpoint access value is not marked observed. Treat the result as scenario-based. A user may upload replacement CSVs in the sidebar.")
    st.markdown("#### Candidate links currently loaded")
    st.dataframe(links, hide_index=True, use_container_width=True)
    st.markdown("#### Nodes currently loaded")
    st.dataframe(nodes, hide_index=True, use_container_width=True)
    st.download_button("Download links input", links.to_csv(index=False).encode("utf-8"), "links_used.csv", "text/csv")

with tab_method:
    st.markdown("""
    #### Model in brief
    A mode-expanded directed network routes tonnes/day from origin to destination. Road and rail links connect location–mode states; transfer links allow mode changes and add handling time, cost, and emissions. A linear program minimizes the weighted sum of normalized cost, time, and emissions subject to flow conservation and shared link capacity. Continuous flow means a shipment may split over more than one path.

    The dashboard compares the selected weighted solution with three single-objective cases and shows a low/base/high joint sensitivity scenario. It uses the shortest road-only path as the normalization baseline.

    #### Read before interpreting
    - [Assumption register](docs/assumptions.md)
    - [Real-data collection plan](docs/data_collection.md)
    - [Mathematical formulation and limitations](docs/model.md)
    - [15-day project plan](docs/15_day_plan.md)

    #### Reference sources
    - [DFCCIL Annual Report 2022–23](https://dfccil.com/images/uploads/img/DFCCIL_Annual-Report-2022-23_UTEY.pdf) — infrastructure/corridor context, not a service schedule or rate.
    - [Smart Freight Centre India GHG factors](https://smart-freight-centre-media.s3.amazonaws.com/documents/India_Default_GHG_Emission_Values_SFC_INDIA_V1_3.pdf) — use the exact table/freight class appropriate to your study.
    - [Economic Survey 2025–26 Statistical Appendix](https://www.indiabudget.gov.in/economicsurvey/doc/Statistical-Appendix-in-English.pdf) — national freight context, not shipment-level corridor observations.
    - [MoPSW Inland Water Transport](https://shipmin.gov.in/en/node/443) — waterway context; no waterway route is assumed by this starter model.
    """)

st.divider()
st.caption("Built for an IIT Kharagpur M.Tech IEM winter-project prototype. Document model choices and data quality in any report or portfolio post.")
