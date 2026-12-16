from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import linprog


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

tab_walkthrough, tab_plan, tab_scenarios, tab_human, tab_data = st.tabs([
    "How it works", "Recommended orders", "Disruption scenarios", "Human vs optimizer", "Data & method",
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
