from pathlib import Path
import os
import re
import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import linprog
from research_models import (
    apuv_inspired_select,
    estimate_pcs,
    formal_check,
    landed_offer_metrics,
    llm_extract_offer,
    optimize_fado,
    optimize_taso_ga,
    read_offer_document,
    rule_extract_offer,
    simulate_inventory_policy,
)


ROOT = Path(__file__).resolve().parent
SUPPLIERS_PATH = ROOT / "data" / "suppliers.csv"
SCENARIOS = {
    "Normal operations": {"demand": 1.0, "capacity": 1.0, "delay": 0, "reliability": 0.0},
    "Demand spike": {"demand": 1.25, "capacity": 1.0, "delay": 0, "reliability": 0.0},
    "Supplier disruption": {"demand": 1.0, "capacity": 0.65, "delay": 5, "reliability": 0.10},
    "Combined disruption": {"demand": 1.20, "capacity": 0.65, "delay": 5, "reliability": 0.10},
}
REQUIRED_COLUMNS = {
    "supplier", "unit_price_inr", "lead_time_days", "on_time_probability",
    "max_capacity_units", "quality_pass",
}


st.set_page_config(page_title="SupplyShield Planner", page_icon="📦", layout="wide")


@st.cache_data
def load_suppliers():
    return pd.read_csv(SUPPLIERS_PATH)


def validate_suppliers(frame):
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    clean = frame.copy()
    for column in ["unit_price_inr", "lead_time_days", "on_time_probability", "max_capacity_units"]:
        clean[column] = pd.to_numeric(clean[column], errors="raise")
    if (clean[["unit_price_inr", "max_capacity_units"]] < 0).any().any():
        raise ValueError("Prices and capacities must be zero or greater.")
    if not clean["on_time_probability"].between(0, 1).all():
        raise ValueError("On-time probabilities must be between 0 and 1.")
    clean["quality_pass"] = clean["quality_pass"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "pass"])
    return clean


def optimize_orders(suppliers, target_units, horizon_days, weights, scenario):
    """Minimize a normalized cost/lead-time/risk score with a shortage slack variable."""
    data = suppliers.copy().reset_index(drop=True)
    n = len(data)
    if n == 0:
        return pd.DataFrame(columns=["supplier", "recommended_units"]), 0.0

    spec_ok = data["quality_pass"].astype(bool).to_numpy()
    reliability = np.clip(data["on_time_probability"].to_numpy() - scenario["reliability"], 0.0, 1.0)
    capacity = data["max_capacity_units"].to_numpy() * scenario["capacity"]
    adjusted_lead = data["lead_time_days"].to_numpy() + scenario["delay"]
    can_arrive = adjusted_lead <= horizon_days
    capacity = np.where(spec_ok & can_arrive, capacity, 0.0)
    prices = data["unit_price_inr"].to_numpy()

    normalized_weights = np.array([weights["cost"], weights["speed"], weights["reliability"]], dtype=float)
    if normalized_weights.sum() == 0:
        normalized_weights[0] = 1.0
    normalized_weights /= normalized_weights.sum()
    score = (
        normalized_weights[0] * prices / max(float(prices.max()), 1.0)
        + normalized_weights[1] * adjusted_lead / max(float(horizon_days), 1.0)
        + normalized_weights[2] * (1.0 - reliability)
    )

    # The final variable is unmet expected demand; its penalty makes the model report
    # infeasible supply transparently instead of silently claiming the target is met.
    result = linprog(
        c=np.append(score, 2.0),
        A_ub=np.append(-reliability, -1.0).reshape(1, -1),
        b_ub=np.array([-max(float(target_units), 0.0)]),
        bounds=[(0.0, float(cap)) for cap in capacity] + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"The optimizer could not find a plan: {result.message}")

    data["adjusted_lead_days"] = adjusted_lead
    data["scenario_reliability"] = reliability
    data["scenario_capacity"] = capacity
    data["recommended_units"] = np.maximum(result.x[:n], 0.0)
    data["expected_delivered_units"] = data["recommended_units"] * reliability
    return data, float(result.x[-1])


def simulate_plan(orders, daily_demand, demand_sd, horizon_days, initial_stock, trials=400):
    """Monte Carlo stress test; each supplier order arrives as one on-time/late lot."""
    rng = np.random.default_rng(2026)
    stockouts = np.zeros(trials)
    fill_rates = np.zeros(trials)
    for trial in range(trials):
        demand = np.maximum(rng.normal(daily_demand, demand_sd, horizon_days), 0.0)
        arrivals = {}
        for row in orders.itertuples():
            qty = float(row.recommended_units)
            probability = float(row.scenario_reliability)
            arrival_day = int(np.ceil(row.adjusted_lead_days))
            if qty > 0 and arrival_day < horizon_days and rng.random() < probability:
                arrivals[arrival_day] = arrivals.get(arrival_day, 0.0) + qty
        inventory = float(initial_stock)
        unmet = 0.0
        demanded = 0.0
        for day, need in enumerate(demand):
            inventory += arrivals.get(day, 0.0)
            supplied = min(inventory, need)
            inventory -= supplied
            unmet += need - supplied
            demanded += need
        stockouts[trial] = unmet
        fill_rates[trial] = 1.0 - unmet / max(demanded, 1e-9)
    return {
        "mean_shortage": float(stockouts.mean()),
        "p95_shortage": float(np.percentile(stockouts, 95)),
        "stockout_probability": float((stockouts > 0).mean()),
        "mean_fill_rate": float(fill_rates.mean()),
    }


def plan_summary(orders, shortage_slack, scenario, horizon_days, daily_demand, demand_sd, initial_stock):
    nonzero = orders[orders["recommended_units"] > 1e-6]
    spend = float((nonzero["recommended_units"] * nonzero["unit_price_inr"]).sum())
    expected_receipt = float(nonzero["expected_delivered_units"].sum())
    return {
        "Planned spend (₹)": spend,
        "Expected units received": expected_receipt,
        "Expected target shortfall": shortage_slack,
        "Suppliers selected": int(len(nonzero)),
        "Simulation": simulate_plan(
            orders, daily_demand * scenario["demand"], demand_sd * scenario["demand"],
            horizon_days, initial_stock,
        ),
    }


st.title("SupplyShield Planner")
st.caption("Supplier bid comparison · inventory planning · disruption simulation")
st.warning(
    "This is an educational prototype. The supplier records are fictional sample data, and the disruption and demand models are simplified scenarios. "
    "Use verified quotes, demand history, and supplier performance data before making purchasing decisions.",
    icon="⚠️",
)

try:
    base_suppliers = validate_suppliers(load_suppliers())
except Exception as exc:
    st.error(f"Could not load the sample suppliers: {exc}")
    st.stop()

with st.sidebar:
    st.header("Planning inputs")
    uploaded = st.file_uploader("Replace supplier data (CSV)", type="csv")
    try:
        suppliers = validate_suppliers(pd.read_csv(uploaded)) if uploaded else base_suppliers.copy()
    except Exception as exc:
        st.error(f"Supplier data could not be used: {exc}")
        st.stop()
    mean_demand = st.number_input("Average demand (units/day)", min_value=1, max_value=100000, value=100, step=10)
    demand_volatility_pct = st.slider("Daily demand variability (% of average)", min_value=0, max_value=100, value=20, step=5)
    horizon = st.slider("Planning horizon (days)", min_value=7, max_value=120, value=30, step=1)
    initial_stock = st.number_input("Current usable stock (units)", min_value=0, max_value=1000000, value=500, step=50)
    safety_days = st.slider("Safety stock (demand days)", min_value=0, max_value=30, value=5)
    scenario_name = st.selectbox("Disruption scenario", list(SCENARIOS))
    st.divider()
    st.subheader("Recommendation priorities")
    cost_weight = st.slider("Price importance", 0, 100, 50)
    speed_weight = st.slider("Lead-time importance", 0, 100, 25)
    reliability_weight = st.slider("Reliability importance", 0, 100, 25)

scenario = SCENARIOS[scenario_name]
weights = {"cost": cost_weight, "speed": speed_weight, "reliability": reliability_weight}
scenario_demand = mean_demand * scenario["demand"]
gross_need = scenario_demand * horizon + mean_demand * safety_days
net_target = max(gross_need - initial_stock, 0.0)
demand_sd = mean_demand * demand_volatility_pct / 100

try:
    recommended, expected_shortfall = optimize_orders(suppliers, net_target, horizon, weights, scenario)
    metrics = plan_summary(recommended, expected_shortfall, scenario, horizon, mean_demand, demand_sd, initial_stock)
except Exception as exc:
    st.error(str(exc))
    st.stop()

tab_walkthrough, tab_plan, tab_scenarios, tab_human, tab_bids, tab_inventory, tab_benchmark, tab_data = st.tabs([
    "How it works", "Recommended orders", "Disruption scenarios", "Human vs optimizer",
    "Bid document lab", "Inventory policy lab", "Research benchmark", "Data & method",
])

with tab_walkthrough:
    st.subheader("From your inputs to an order plan")
    st.write("The planner first estimates how much stock is needed, filters suppliers, chooses order quantities, then stress-tests the result.")

    steps = st.columns(4)
    steps[0].markdown("**1 · Forecast need**\n\nAverage daily demand × scenario factor × planning days")
    steps[1].markdown("**2 · Add buffer**\n\nAdd safety stock, then subtract current usable inventory")
    steps[2].markdown("**3 · Choose suppliers**\n\nExclude failed quality checks and offers that arrive too late")
    steps[3].markdown("**4 · Stress-test**\n\nSimulate demand variation and whether each order arrives")

    forecast_units = scenario_demand * horizon
    safety_units = mean_demand * safety_days
    math_left, math_right = st.columns([1, 1.3])
    with math_left:
        st.markdown("#### Your replenishment calculation")
        st.markdown(
            f"**Forecast demand:** {scenario_demand:,.0f} units/day × {horizon} days = **{forecast_units:,.0f} units**  \n"
            f"**Safety stock:** {mean_demand:,.0f} units/day × {safety_days} days = **{safety_units:,.0f} units**  \n"
            f"**Current inventory:** −{initial_stock:,.0f} units"
        )
        st.latex(r"\text{Order target}=\max(0,\text{forecast demand}+\text{safety stock}-\text{current stock})")
        st.metric("Net order target", f"{net_target:,.0f} units")
    with math_right:
        st.markdown("#### Order recommendation by supplier")
        plot_data = recommended[recommended["scenario_capacity"] > 0].copy()
        if not plot_data.empty:
            plot_data = plot_data.melt(
                id_vars="supplier", value_vars=["recommended_units", "expected_delivered_units"],
                var_name="Measure", value_name="Units",
            )
            plot_data["Measure"] = plot_data["Measure"].map({
                "recommended_units": "Units ordered", "expected_delivered_units": "Expected units received",
            })
            order_chart = px.bar(
                plot_data, x="supplier", y="Units", color="Measure", barmode="group",
                color_discrete_map={"Units ordered": "#315d78", "Expected units received": "#56a786"},
            )
            order_chart.update_layout(xaxis_title="Supplier", yaxis_title="Units", legend_title="", margin={"l": 0, "r": 0, "t": 10, "b": 0})
            st.plotly_chart(order_chart, use_container_width=True)
            st.caption("Expected units received = order quantity × scenario-adjusted delivery probability. It is an expected value, not a guarantee.")
        else:
            st.info("No suppliers are eligible to deliver within this planning horizon.")

    st.markdown("#### Why these suppliers were considered")
    eligibility = suppliers.copy()
    eligibility["Scenario lead time (days)"] = eligibility["lead_time_days"] + scenario["delay"]
    eligibility["Scenario capacity (units)"] = eligibility["max_capacity_units"] * scenario["capacity"]
    eligibility["Eligible"] = eligibility["quality_pass"] & (eligibility["Scenario lead time (days)"] <= horizon)
    eligibility["Reason"] = np.where(
        ~eligibility["quality_pass"], "Quality requirement not met",
        np.where(eligibility["Scenario lead time (days)"] > horizon, "Arrives after planning horizon", "Included in optimization"),
    )
    st.dataframe(
        eligibility[["supplier", "quality_pass", "Scenario lead time (days)", "Scenario capacity (units)", "Eligible", "Reason"]]
        .rename(columns={"supplier": "Supplier", "quality_pass": "Passes quality?"}),
        hide_index=True, use_container_width=True,
    )

    st.markdown("#### How the optimizer ranks offers")
    norm_weights = np.array([cost_weight, speed_weight, reliability_weight], dtype=float)
    if norm_weights.sum() == 0:
        norm_weights[0] = 1
    norm_weights /= norm_weights.sum()
    w1, w2, w3 = st.columns(3)
    w1.metric("Price weight", f"{norm_weights[0]:.0%}")
    w2.metric("Lead-time weight", f"{norm_weights[1]:.0%}")
    w3.metric("Reliability weight", f"{norm_weights[2]:.0%}")
    st.latex(r"\text{Offer score}=w_p\frac{\text{price}}{\text{highest price}}+w_t\frac{\text{lead time}}{\text{planning days}}+w_r(1-\text{delivery probability})")
    st.caption("The linear program chooses quantities that meet the expected order target at the lowest weighted score, within each supplier's capacity. If capacity is insufficient, it reports the remaining target gap.")

    st.markdown("#### What the simulation means")
    sim_columns = st.columns(4)
    sim_columns[0].metric("Average demand filled", f"{metrics['Simulation']['mean_fill_rate']:.1%}")
    sim_columns[1].metric("Runs with a stockout", f"{metrics['Simulation']['stockout_probability']:.1%}")
    sim_columns[2].metric("Average shortage", f"{metrics['Simulation']['mean_shortage']:,.1f} units")
    sim_columns[3].metric("95th-percentile shortage", f"{metrics['Simulation']['p95_shortage']:,.1f} units")
    st.caption("These estimates come from 400 simulated runs. Daily demand varies around your average, and each supplier's order arrives as one lot with its scenario-adjusted probability.")

with tab_plan:
    st.subheader(f"Recommended orders · {scenario_name}")
    st.caption(
        f"Expected net replenishment target: {net_target:,.0f} units, based on demand over {horizon} days, "
        f"{safety_days} safety-stock days, and current stock of {initial_stock:,.0f} units."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Planned spend", f"₹{metrics['Planned spend (₹)']:,.0f}")
    k2.metric("Expected receipt", f"{metrics['Expected units received']:,.0f} units")
    k3.metric("Expected target gap", f"{metrics['Expected target shortfall']:,.0f} units")
    k4.metric("Simulated fill rate", f"{metrics['Simulation']['mean_fill_rate']:.1%}")
    if expected_shortfall > 1:
        st.error("Supplier capacity cannot cover the target in this scenario. Increase the horizon, reduce the target, or add suppliers with verified capacity.")
    view = recommended[recommended["recommended_units"] > 1e-6].copy()
    if view.empty:
        st.info("No purchase is required for this input combination, or no eligible supplier can deliver within the planning horizon.")
    else:
        view["expected_delivered_units"] = view["expected_delivered_units"].round(1)
        view["recommended_units"] = view["recommended_units"].round(1)
        st.dataframe(
            view[["supplier", "unit_price_inr", "adjusted_lead_days", "scenario_reliability", "recommended_units", "expected_delivered_units"]]
            .rename(columns={
                "supplier": "Supplier", "unit_price_inr": "Price (₹/unit)",
                "adjusted_lead_days": "Scenario lead time (days)",
                "scenario_reliability": "Delivery probability",
                "recommended_units": "Order units", "expected_delivered_units": "Expected receipt (units)",
            })
            .style.format({"Price (₹/unit)": "₹{:,.2f}", "Scenario lead time (days)": "{:,.0f}", "Delivery probability": "{:.0%}", "Order units": "{:,.1f}", "Expected receipt (units)": "{:,.1f}"}),
            hide_index=True, use_container_width=True,
        )
        st.download_button(
            "Download recommended orders CSV",
            view[["supplier", "unit_price_inr", "adjusted_lead_days", "scenario_reliability", "recommended_units", "expected_delivered_units"]].to_csv(index=False).encode("utf-8"),
            "recommended_orders.csv", "text/csv",
        )
    sim = metrics["Simulation"]
    st.info(
        f"In 400 illustrative simulations: stockout in {sim['stockout_probability']:.0%} of runs; "
        f"average unmet demand {sim['mean_shortage']:,.1f} units; 95th-percentile unmet demand {sim['p95_shortage']:,.1f} units. "
        "Each supplier order is modeled as one delivery that arrives with its stated scenario-adjusted probability."
    )

with tab_scenarios:
    st.subheader("Automated plan across disruption scenarios")
    rows = []
    for name, scenario_case in SCENARIOS.items():
        demand_case = mean_demand * scenario_case["demand"]
        target_case = max(demand_case * horizon + mean_demand * safety_days - initial_stock, 0.0)
        plan, slack = optimize_orders(suppliers, target_case, horizon, weights, scenario_case)
        summary = plan_summary(plan, slack, scenario_case, horizon, mean_demand, demand_sd, initial_stock)
        rows.append({
            "Scenario": name,
            "Order target (units)": target_case,
            "Expected shortfall (units)": slack,
            "Spend (₹)": summary["Planned spend (₹)"],
            "Simulated fill rate": summary["Simulation"]["mean_fill_rate"],
            "Stockout probability": summary["Simulation"]["stockout_probability"],
        })
    scenarios_frame = pd.DataFrame(rows)
    st.dataframe(scenarios_frame.style.format({
        "Order target (units)": "{:,.0f}", "Expected shortfall (units)": "{:,.0f}",
        "Spend (₹)": "₹{:,.0f}", "Simulated fill rate": "{:.1%}", "Stockout probability": "{:.1%}",
    }), hide_index=True, use_container_width=True)
    chart = px.bar(scenarios_frame, x="Scenario", y="Simulated fill rate", color="Scenario", range_y=[0, 1], title="Simulated demand fill rate by scenario")
    chart.update_layout(showlegend=False, yaxis_tickformat=".0%")
    st.plotly_chart(chart, use_container_width=True)
    st.caption("This scenario comparison is analogous to a two-stage simulation/optimization workflow: define a scenario, then re-optimize the order plan.")

with tab_human:
    st.subheader("Compare your order plan with the optimizer")
    st.write("Set order quantities yourself for suppliers that pass the quality requirement and can arrive within the horizon.")
    manual_rows = []
    for row in suppliers.itertuples():
        eligible = bool(row.quality_pass) and row.lead_time_days + scenario["delay"] <= horizon
        max_qty = float(row.max_capacity_units * scenario["capacity"]) if eligible else 0.0
        order_qty = st.number_input(
            f"{row.supplier} · maximum {max_qty:,.0f} units · ₹{row.unit_price_inr:,.2f}/unit",
            min_value=0.0, max_value=max_qty, value=0.0, step=100.0, key=f"human_{row.supplier}",
        )
        manual_rows.append({
            "supplier": row.supplier,
            "unit_price_inr": row.unit_price_inr,
            "adjusted_lead_days": row.lead_time_days + scenario["delay"],
            "scenario_reliability": max(0.0, row.on_time_probability - scenario["reliability"]),
            "recommended_units": order_qty,
            "expected_delivered_units": order_qty * max(0.0, row.on_time_probability - scenario["reliability"]),
        })
    manual = pd.DataFrame(manual_rows)
    manual_spend = float((manual["unit_price_inr"] * manual["recommended_units"]).sum())
    manual_receipt = float(manual["expected_delivered_units"].sum())
    manual_sim = simulate_plan(manual, scenario_demand, demand_sd * scenario["demand"], horizon, initial_stock)
    auto_sim = metrics["Simulation"]
    compare = pd.DataFrame([
        {"Plan": "Automated recommendation", "Spend (₹)": metrics["Planned spend (₹)"], "Expected receipt (units)": metrics["Expected units received"], "Simulated fill rate": auto_sim["mean_fill_rate"], "Stockout probability": auto_sim["stockout_probability"]},
        {"Plan": "Human-specified", "Spend (₹)": manual_spend, "Expected receipt (units)": manual_receipt, "Simulated fill rate": manual_sim["mean_fill_rate"], "Stockout probability": manual_sim["stockout_probability"]},
    ])
    st.dataframe(compare.style.format({"Spend (₹)": "₹{:,.0f}", "Expected receipt (units)": "{:,.0f}", "Simulated fill rate": "{:.1%}", "Stockout probability": "{:.1%}"}), hide_index=True, use_container_width=True)
    st.caption("The comparison uses the same demand distribution and simulation assumptions for both plans. It is an educational scenario comparison, not a controlled human-subject experiment.")

with tab_bids:
    st.subheader("Three-stage supplier bid workflow")
    st.caption("Formal offer check → offer analysis → offer comparison. Each extracted value should be checked against its cited source text.")
    uploads = st.file_uploader(
        "Upload supplier offers (PDF, TXT, MD, or CSV)",
        type=["pdf", "txt", "md", "csv"], accept_multiple_files=True, key="bid_uploads",
    )
    if uploads:
        documents = []
        for upload in uploads:
            try:
                pages = read_offer_document(upload.name, upload.getvalue())
                documents.append({"filename": upload.name, "pages": pages})
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")
    else:
        demo_folder = ROOT / "data" / "offers"
        documents = []
        for path in sorted(demo_folder.glob("*.txt")):
            documents.append({"filename": path.name, "pages": read_offer_document(path.name, path.read_bytes())})
        st.info("No files uploaded, so the three included example offers are loaded. Their values are fictional.")

    left_req, right_req = st.columns(2)
    with left_req:
        required_quantity = st.number_input("Required order quantity for cost comparison", min_value=1, value=2000, step=100, key="bid_required_quantity")
        required_cert = st.text_input("Required certification", value="ISO 9001:2015", key="bid_required_cert")
    with right_req:
        required_terms_text = st.text_input("Terms that must appear (comma separated)", value="payment, delivery", key="bid_required_terms")
    required_terms = [x.strip() for x in required_terms_text.split(",") if x.strip()]

    with st.expander("Optional LLM extraction settings", expanded=False):
        st.caption("LLM extraction is opt-in. Supplier document text is sent to the endpoint only when you press the LLM analysis button.")
        api_style = st.selectbox("API style", ["OpenAI Responses", "OpenAI-compatible Chat Completions"], key="llm_api_style")
        default_base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        llm_base = st.text_input("API base URL", value=default_base, key="llm_base_url")
        llm_model = st.text_input("Model name", value=os.getenv("LLM_MODEL", "gpt-4o-mini"), key="llm_model")
        llm_key = st.text_input("API key (kept for this session only)", value=os.getenv("LLM_API_KEY", ""), type="password", key="llm_api_key")

    run_local, run_llm = st.columns(2)
    with run_local:
        if st.button("Extract with offline rules", type="secondary", key="run_local_offer_extract"):
            local_results = []
            for doc in documents:
                local_results.append({"filename": doc["filename"], "pages": doc["pages"], "analysis": rule_extract_offer(doc["filename"], doc["pages"]), "latency": None})
            st.session_state["bid_analyses"] = local_results
            st.session_state["bid_analysis_method"] = "Offline rule extraction"
    with run_llm:
        if st.button("Send offers to the configured LLM", type="primary", key="run_llm_offer_extract"):
            if not llm_key:
                st.error("Enter an API key in the LLM settings first.")
            else:
                st.session_state["bid_analyses"] = []
                failures = []
                with st.spinner("Analyzing supplier documents and verifying source quotes…"):
                    for doc in documents:
                        try:
                            analysis, latency = llm_extract_offer(
                                doc["filename"], doc["pages"], api_key=llm_key,
                                model=llm_model, base_url=llm_base, api_style=api_style,
                            )
                            st.session_state["bid_analyses"].append({"filename": doc["filename"], "pages": doc["pages"], "analysis": analysis, "latency": latency})
                        except Exception as exc:
                            failures.append(f"{doc['filename']}: {exc}")
                st.session_state["bid_analysis_method"] = f"LLM extraction · {llm_model}"
                for failure in failures:
                    st.error(failure)

    analyses = st.session_state.get("bid_analyses", [])
    if analyses:
        st.markdown(
            f"#### Stage 1 · Formal offer check  \n"
            f"**Extraction source:** {st.session_state.get('bid_analysis_method', 'Not recorded')}"
        )
        for row in analyses:
            analysis = row["analysis"]
            st.markdown(f"##### {analysis.get('supplier') or row['filename']}")
            checks = formal_check(analysis, required_cert, required_terms)
            if checks:
                st.dataframe(pd.DataFrame(checks), hide_index=True, use_container_width=True)
            else:
                st.info("No mandatory checks were configured.")

        st.markdown("#### Stage 2 · Offer analysis")
        editable_rows = []
        for row in analyses:
            x = row["analysis"]
            editable_rows.append({
                "supplier": x.get("supplier", row["filename"]),
                "unit_price_inr": float(x.get("unit_price_inr") or 0),
                "quantity_units": float(x.get("quantity_units") or 0),
                "tooling_cost_inr": float(x.get("tooling_cost_inr") or 0),
                "freight_inr": float(x.get("freight_inr") or 0),
                "lead_time_days": float(x.get("lead_time_days") or 0),
                "payment_terms": x.get("payment_terms", ""),
                "delivery_terms": x.get("delivery_terms", ""),
                "certifications": ", ".join(x.get("certifications", [])),
                "missing_fields": ", ".join(x.get("missing_fields", [])),
            })
        edited_offers = st.data_editor(
            pd.DataFrame(editable_rows), hide_index=True, use_container_width=True,
            num_rows="fixed", key="bid_analysis_editor",
            column_config={
                "unit_price_inr": st.column_config.NumberColumn("Unit price (₹)", min_value=0),
                "tooling_cost_inr": st.column_config.NumberColumn("One-time tooling (₹)", min_value=0),
                "freight_inr": st.column_config.NumberColumn("Freight (₹)", min_value=0),
            },
        )
        comparisons = []
        for edited in edited_offers.to_dict("records"):
            metrics_row = landed_offer_metrics(edited, required_quantity)
            effective_analysis = {
                "supplier": edited["supplier"],
                "certifications": [item.strip() for item in str(edited["certifications"]).split(",") if item.strip()],
                "payment_terms": edited["payment_terms"],
                "delivery_terms": edited["delivery_terms"],
                "lead_time_days": edited["lead_time_days"],
                "missing_fields": [item.strip() for item in str(edited["missing_fields"]).split(",") if item.strip()],
            }
            checks = formal_check(effective_analysis, required_cert, required_terms)
            metrics_row["Formal check"] = "Pass" if checks and all(item["Status"] == "Pass" for item in checks) else "Review required"
            comparisons.append(metrics_row)
        comparison_frame = pd.DataFrame(comparisons).sort_values("Total cost at required quantity (₹)")
        st.markdown("#### Stage 3 · Supplier comparison")
        st.dataframe(comparison_frame.style.format({
            "Quoted unit price (₹)": "₹{:,.2f}", "Tooling allocated / unit (₹)": "₹{:,.2f}",
            "Freight allocated / unit (₹)": "₹{:,.2f}", "Landed unit cost (₹)": "₹{:,.2f}",
            "Total cost at required quantity (₹)": "₹{:,.0f}", "Quantity basis (units)": "{:,.0f}",
        }), hide_index=True, use_container_width=True)
        st.download_button(
            "Download bid comparison CSV", comparison_frame.to_csv(index=False).encode("utf-8"),
            "bid_comparison.csv", "text/csv",
        )

        st.markdown("#### Evidence and citation checks")
        for row in analyses:
            analysis = row["analysis"]
            with st.expander(f"{analysis.get('supplier', row['filename'])} · source evidence"):
                st.caption(f"Source document: {row['filename']} · extraction method: {analysis.get('extraction_method', 'unknown')}")
                evidence = analysis.get("evidence", [])
                if not evidence:
                    st.warning("No source quotations were returned. Review the extracted values manually.")
                for item in evidence:
                    verified = item.get("verified", True)
                    mark = "Verified" if verified else "Quote not found in extracted source text"
                    st.markdown(f"- **{item.get('field', 'Offer field')}** · {row['filename']}, p. {item.get('page', '?')} · {mark}: “{item.get('quote', '')}”")
                if row.get("latency") is not None:
                    st.caption(f"LLM request time: {row['latency']:.2f} seconds")
        st.caption("Extraction is decision support. Review offer terms and source text before selecting a supplier; a model quotation that does not match the extracted page is marked unverified.")

with tab_inventory:
    st.subheader("Multi-period disruption inventory policy lab")
    st.caption("Compares a direct policy grid (FADO-style), simulator plus genetic search (TASO-style), and a human-specified policy with sequential selection (SHSO-style).")
    st.info("This is a research prototype, not a faithful reproduction of Wu et al.'s complete model. The selector is an APUV-inspired approximation; see the method note for scope.")
    with st.form("inventory_research_form"):
        st.markdown("##### Demand, supply, and disruption inputs")
        p1, p2, p3 = st.columns(3)
        with p1:
            inv_horizon = st.number_input("Horizon (periods)", min_value=10, max_value=365, value=60, step=5)
            inv_demand = st.number_input("Mean demand / period", min_value=1.0, value=100.0, step=10.0)
            inv_demand_sd = st.number_input("Demand standard deviation", min_value=0.0, value=20.0, step=5.0)
            inv_initial = st.number_input("Initial inventory", min_value=0.0, value=300.0, step=50.0)
        with p2:
            inv_capacity = st.number_input("Capacity per order", min_value=1.0, value=800.0, step=100.0)
            inv_lead = st.number_input("Regular lead time (periods)", min_value=1, max_value=30, value=3)
            inv_disruption_probability = st.slider("Per-period disruption warning probability", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
            inv_disruption_days = st.number_input("Disruption duration (periods)", min_value=1, max_value=30, value=7)
        with p3:
            inv_price = st.number_input("Sales revenue per unit (p)", min_value=0.0, value=500.0, step=25.0)
            inv_cost = st.number_input("Regular procurement cost (c)", min_value=0.0, value=250.0, step=25.0)
            inv_holding = st.number_input("Holding cost per unit-period (h)", min_value=0.0, value=1.0, step=0.5)
            inv_lost_penalty = st.number_input("Lost-sales penalty per unit (b)", min_value=0.0, value=100.0, step=10.0)
        p4, p5, p6 = st.columns(3)
        with p4:
            inv_regular_fixed = st.number_input("Regular fixed order cost (Fᵣ)", min_value=0.0, value=500.0, step=100.0)
            inv_emergency_fixed = st.number_input("Emergency fixed order cost (Fₑ)", min_value=0.0, value=2000.0, step=250.0)
        with p5:
            inv_emergency_multiplier = st.number_input("Emergency unit-cost multiplier", min_value=1.0, max_value=10.0, value=1.5, step=0.1)
            search_reps = st.number_input("Search replications per candidate", min_value=50, max_value=5000, value=200, step=50)
        with p6:
            oracle_reps = st.number_input("High-precision reference replications", min_value=1000, max_value=100000, value=10000, step=1000)
            macro_reps = st.number_input("PCS macro-replications", min_value=20, max_value=1000, value=200, step=20)

        st.markdown("##### Human-specified SHSO policy (units)")
        h1, h2, h3, h4 = st.columns(4)
        with h1:
            human_sr = st.number_input("Regular reorder point sᵣ", min_value=0.0, value=200.0, step=50.0)
        with h2:
            human_Sr = st.number_input("Regular order-up-to Sᵣ", min_value=1.0, value=700.0, step=50.0)
        with h3:
            human_se = st.number_input("Emergency reorder point sₑ", min_value=0.0, value=100.0, step=50.0)
        with h4:
            human_Se = st.number_input("Emergency order-up-to Sₑ", min_value=1.0, value=500.0, step=50.0)
        run_inventory = st.form_submit_button("Run FADO / TASO / SHSO comparison", type="primary")

    if run_inventory:
        params = {
            "horizon": int(inv_horizon), "daily_demand": float(inv_demand), "demand_sd": float(inv_demand_sd),
            "initial_stock": float(inv_initial), "order_capacity": float(inv_capacity), "regular_lead_days": int(inv_lead),
            "disruption_probability": float(inv_disruption_probability), "disruption_days": int(inv_disruption_days),
            "selling_price": float(inv_price), "unit_cost": float(inv_cost), "holding_cost": float(inv_holding),
            "lost_sales_penalty": float(inv_lost_penalty), "regular_fixed_cost": float(inv_regular_fixed),
            "emergency_fixed_cost": float(inv_emergency_fixed), "emergency_cost_multiplier": float(inv_emergency_multiplier),
        }
        if human_Sr <= human_sr or human_Se <= human_se:
            st.error("Each order-up-to level must be larger than its reorder point.")
        else:
            with st.spinner("Searching policies and running the disruption simulations…"):
                fado_policy, fado_search = optimize_fado(params, int(search_reps))
                taso_policy, taso_search = optimize_taso_ga(params, max(50, int(search_reps) // 2))
                human_policy = {"s_r": float(human_sr), "S_r": float(human_Sr), "s_e": float(human_se), "S_e": float(human_Se)}
                mean = float(inv_demand)
                human_candidates = [
                    human_policy,
                    {"s_r": max(0.0, human_sr - mean), "S_r": max(human_Sr, human_sr + mean), "s_e": max(0.0, human_se - mean / 2), "S_e": max(human_Se, human_se + mean)},
                    {"s_r": human_sr + mean / 2, "S_r": max(human_Sr + mean, human_sr + 1.5 * mean), "s_e": human_se + mean / 2, "S_e": max(human_Se + mean, human_se + 1.5 * mean)},
                ]
                shso_policy, shso_selection = apuv_inspired_select(params, human_candidates, max_replications=min(1000, int(search_reps) * 4), batch_size=max(50, min(100, int(search_reps))), seed=701)
                chosen_policies = {"FADO · direct grid search": fado_policy, "TASO · simulator + GA": taso_policy, "SHSO · human policy + R&S": shso_policy}
                evaluation = {}
                for idx, (name, policy) in enumerate(chosen_policies.items()):
                    evaluation[name] = simulate_inventory_policy(policy, params, int(oracle_reps), seed=4001 + idx * 97)
                pcs = estimate_pcs(evaluation, int(macro_reps))
                st.session_state["inventory_research_result"] = {
                    "params": params, "policies": chosen_policies, "evaluation": evaluation,
                    "pcs": pcs, "fado_search": fado_search, "taso_search": taso_search,
                    "shso_selection": shso_selection, "oracle_reps": int(oracle_reps),
                }

    research_result = st.session_state.get("inventory_research_result")
    if research_result:
        rows = []
        for name, result in research_result["evaluation"].items():
            policy = research_result["policies"][name]
            rows.append({
                "Mode": name, "sᵣ": policy["s_r"], "Sᵣ": policy["S_r"], "sₑ": policy["s_e"], "Sₑ": policy["S_e"],
                "Mean profit": result["mean_profit"], "95% CI low": result["profit_ci_low"], "95% CI high": result["profit_ci_high"],
                "Service level": result["mean_service_level"], "Stockout probability": result["stockout_probability"],
                "Regular orders": result["mean_regular_orders"], "Emergency orders": result["mean_emergency_orders"],
            })
        method_frame = pd.DataFrame(rows)
        st.markdown("#### Policy outcomes")
        st.dataframe(method_frame.style.format({
            "sᵣ": "{:,.0f}", "Sᵣ": "{:,.0f}", "sₑ": "{:,.0f}", "Sₑ": "{:,.0f}",
            "Mean profit": "₹{:,.0f}", "95% CI low": "₹{:,.0f}", "95% CI high": "₹{:,.0f}",
            "Service level": "{:.1%}", "Stockout probability": "{:.1%}", "Regular orders": "{:.1f}", "Emergency orders": "{:.1f}",
        }), hide_index=True, use_container_width=True)
        best_result = research_result["evaluation"][research_result["pcs"]["reference_best"]]
        ci = research_result["pcs"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Best evaluated mode", ci["reference_best"])
        m2.metric("Estimated PCS", f"{ci['pcs']:.1%}", f"95% interval {ci['ci_low']:.1%}–{ci['ci_high']:.1%}")
        m3.metric("High-precision replications / policy", f"{research_result['oracle_reps']:,}")
        st.caption("PCS is estimated by bootstrap macro-replications against the highest mean among these three evaluated modes; it is not a global proof of optimality. Profit intervals are normal-approximation 95% CIs from the displayed simulation replications.")
        st.markdown("#### Policy profit comparison")
        profit_chart = px.bar(method_frame, x="Mode", y="Mean profit", error_y=method_frame["95% CI high"] - method_frame["Mean profit"], error_y_minus=method_frame["Mean profit"] - method_frame["95% CI low"], title="Expected cumulative profit with 95% confidence intervals")
        st.plotly_chart(profit_chart, use_container_width=True)
        with st.expander("Search details and sequential selection"):
            st.write(f"FADO evaluated {len(research_result['fado_search'])} grid policies. TASO evaluated {len(research_result['taso_search'])} genetic-search candidates.")
            st.caption("SHSO starts from the policy you specified and compares nearby policies using a fixed-precision sequential ranking-and-selection approximation. It is APUV-inspired, not the exact published APUV procedure.")
            st.dataframe(pd.DataFrame(research_result["shso_selection"]), hide_index=True, use_container_width=True)

with tab_benchmark:
    st.subheader("Human and model evaluation bench")
    st.caption("Use the sample offers to measure task time and correctness against a small answer key. This is a student demonstration, not the paper's professional-participant experiment.")
    benchmark_tasks = [
        {"id": "cert", "question": "Which supplier does not provide the required ISO 9001 certification?", "expected": ["value manufacturing", "value"]},
        {"id": "payment", "question": "Which supplier omits payment terms?", "expected": ["value manufacturing", "value"]},
        {"id": "tooling", "question": "What is Northstar's tooling cost allocated per unit? Enter the INR amount.", "expected": ["10", "₹10", "inr 10"]},
        {"id": "landed", "question": "Which supplier has the lowest landed unit cost after tooling and freight at 2,000 units?", "expected": ["rapid parts", "rapid"]},
        {"id": "compliant", "question": "Which compliant supplier has the lowest landed unit cost?", "expected": ["rapid parts", "rapid"]},
    ]
    task = st.selectbox("Benchmark task", benchmark_tasks, format_func=lambda x: x["question"], key="benchmark_task_choice")
    task_id = task["id"]
    if st.button("Start task timer", key="start_benchmark_task"):
        st.session_state[f"benchmark_start_{task_id}"] = time.perf_counter()
        st.session_state["benchmark_active_task"] = task_id
    if st.session_state.get("benchmark_active_task") == task_id:
        st.success("Timer running. Enter your answer, then submit it.")
    answer = st.text_input("Your answer", key=f"benchmark_answer_{task_id}")
    if st.button("Submit answer", key="submit_benchmark_answer"):
        started = st.session_state.get(f"benchmark_start_{task_id}")
        elapsed = time.perf_counter() - started if started else 0.0
        normalized = re.sub(r"[^a-z0-9.]+", " ", answer.casefold()).strip()
        correct = any(re.sub(r"[^a-z0-9.]+", " ", choice.casefold()).strip() in normalized for choice in task["expected"])
        st.session_state.setdefault("human_benchmark_log", []).append({"Task": task["question"], "Answer": answer, "Correct": correct, "Time (seconds)": elapsed})
        st.session_state.pop(f"benchmark_start_{task_id}", None)
        st.session_state.pop("benchmark_active_task", None)
        st.info("Correct" if correct else "Not correct; check the source offer and try another task.")
    human_log = st.session_state.get("human_benchmark_log", [])
    if human_log:
        log_frame = pd.DataFrame(human_log)
        col_a, col_b = st.columns(2)
        col_a.metric("Human accuracy", f"{log_frame['Correct'].mean():.1%}", f"{len(log_frame)} tasks completed")
        col_b.metric("Human task time", f"{log_frame['Time (seconds)'].sum():.1f} seconds total")
        st.dataframe(log_frame, hide_index=True, use_container_width=True)
        if st.button("Clear this session's benchmark", key="clear_benchmark"):
            st.session_state.pop("human_benchmark_log", None)
            st.rerun()

    st.markdown("#### Extraction accuracy on the built-in answer key")
    st.write("This compares extracted numbers and terms with the three synthetic sample offers. It reports field-level accuracy and model request latency when LLM extraction is selected.")
    if st.session_state.get("bid_analyses"):
        bench_analyses = st.session_state["bid_analyses"]
        if st.button("Score current extraction against demo key", key="score_current_extract"):
            expected_by_supplier = {
                "Northstar Components": {"unit_price_inr": 118, "tooling_cost_inr": 20000, "freight_inr": 5000, "lead_time_days": 12, "payment": True, "cert": True},
                "Rapid Parts Ltd": {"unit_price_inr": 126, "tooling_cost_inr": 0, "freight_inr": 0, "lead_time_days": 6, "payment": True, "cert": True},
                "Value Manufacturing": {"unit_price_inr": 109, "tooling_cost_inr": 40000, "freight_inr": 0, "lead_time_days": 18, "payment": False, "cert": False},
            }
            scores = []
            latencies = []
            for entry in bench_analyses:
                found = entry["analysis"]
                expected = expected_by_supplier.get(found.get("supplier"))
                if not expected:
                    continue
                checks = {
                    "unit price": float(found.get("unit_price_inr") or 0) == expected["unit_price_inr"],
                    "tooling": float(found.get("tooling_cost_inr") or 0) == expected["tooling_cost_inr"],
                    "freight": float(found.get("freight_inr") or 0) == expected["freight_inr"],
                    "lead time": float(found.get("lead_time_days") or 0) == expected["lead_time_days"],
                    "payment terms present": bool(str(found.get("payment_terms", "")).strip()) == expected["payment"],
                    "required certification": ("ISO 9001:2015" in " ".join(found.get("certifications", []))) == expected["cert"],
                }
                scores.append({"Supplier": found.get("supplier"), **checks, "Accuracy": sum(checks.values()) / len(checks)})
                if entry.get("latency") is not None:
                    latencies.append(float(entry["latency"]))
            if scores:
                st.dataframe(pd.DataFrame(scores).style.format({"Accuracy": "{:.1%}"}), hide_index=True, use_container_width=True)
                st.metric("Mean field accuracy", f"{np.mean([x['Accuracy'] for x in scores]):.1%}")
                if latencies:
                    st.metric("Mean LLM extraction time", f"{np.mean(latencies):.2f} seconds per offer")
                st.caption("The answer key is synthetic and visible in the source code; scores are a software demo, not an independent model evaluation.")
            else:
                st.warning("The current analyses do not match the built-in sample suppliers. Load the demo offers to use this answer key.")
    else:
        st.info("Run extraction in the Bid document lab first. The built-in examples are available there.")

with tab_data:
    st.subheader("Supplier offers used by the planner")
    st.dataframe(suppliers, hide_index=True, use_container_width=True)
    st.download_button("Download sample supplier CSV", base_suppliers.to_csv(index=False).encode("utf-8"), "suppliers.csv", "text/csv")
    st.markdown("""
    **How the recommendation works**

    - Quality failures and suppliers whose adjusted lead time exceeds the planning horizon are excluded.
    - A linear program allocates order quantities within supplier capacity. It balances normalized price, lead time, and delivery risk using the selected weights.
    - The target is forecast demand plus safety stock minus current inventory. Expected receipts account for the supplier's delivery probability.
    - A Monte Carlo simulation varies daily demand and whether each supplier order arrives. It estimates fill rate, stockout probability, and shortage ranges.

    **Limitations:** orders are treated as single lots; demand is normally distributed and clipped at zero; supplier delivery outcomes are independent; the model does not include minimum order sizes, cash-flow timing, perishability, multiple products, or live LLM calls. A human remains responsible for validating inputs and approving any real purchase.
    """)
