"""Run bounded offline inventory sensitivity experiments and write CSV and HTML."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_models import (apuv_inspired_select, estimate_pcs, optimize_fado,
                             optimize_taso_ga, simulate_inventory_policy)


def numbers(value: str) -> list[float]:
    """Parse a comma-separated list of positive finite values."""
    result = [float(x) for x in value.split(",")]
    if not result or any(not math.isfinite(x) or x <= 0 for x in result):
        raise argparse.ArgumentTypeError("Values must be positive and finite.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=numbers, default=numbers("200,400"))
    parser.add_argument("--sigma2", type=numbers, default=numbers("100,400"))
    parser.add_argument("--alpha", type=numbers, default=numbers("10,20"),
                        help="Mean normal supply duration in periods")
    parser.add_argument("--beta", type=numbers, default=numbers("3,7"),
                        help="Mean disrupted supply duration in periods")
    parser.add_argument("--search-reps", type=int, default=100)
    parser.add_argument("--eval-reps", type=int, default=1000)
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results"))
    args = parser.parse_args()
    if min(args.search_reps, args.eval_reps, args.max_candidates) < 2 or args.seed < 0:
        parser.error("Replication counts and candidate cap must be at least two, and seed non-negative.")
    if min(args.alpha + args.beta) < 1:
        parser.error("Mean supply durations must be at least one period.")
    args.output.mkdir(parents=True, exist_ok=True)
    base = {
        "horizon": 60, "daily_demand": 100.0, "initial_stock": 300.0,
        "order_capacity": 800.0, "regular_lead_days": 3, "emergency_lead_days": 0,
        "disruption_probability": 0.05, "disruption_days": 7, "supply_mode": "alternating",
        "selling_price": 500.0, "unit_cost": 250.0, "holding_cost": 1.0,
        "lost_sales_penalty": 100.0, "regular_fixed_cost": 500.0,
        "emergency_fixed_cost": 2000.0, "emergency_cost_multiplier": 1.5,
    }
    rows = []
    for index, (gamma, variance, alpha, beta) in enumerate(
            itertools.product(args.gamma, args.sigma2, args.alpha, args.beta)):
        if gamma > base["order_capacity"]:
            parser.error("Gamma cannot exceed capacity.")
        params = {**base, "demand_sd": math.sqrt(variance), "normal_duration": alpha,
                  "disrupted_duration": beta}
        seed = args.seed + index
        fado, _ = optimize_fado(params, args.search_reps, seed, gamma=gamma,
                                max_candidates=args.max_candidates)
        taso, _ = optimize_taso_ga(params, args.search_reps, seed + 10000, gamma=gamma)
        human = {"s_r": 200.0, "S_r": 700.0, "s_e": 100.0, "S_e": 500.0}
        shso, _ = apuv_inspired_select(params, [human, {**human, "S_e": 600.0}],
                                       max_replications=max(20, args.search_reps),
                                       batch_size=20, seed=seed + 20000)
        policies = {"FADO style": fado, "TASO style": taso, "SHSO style": shso}
        results = {name: simulate_inventory_policy(policy, params, args.eval_reps, seed + 30000)
                   for name, policy in policies.items()}
        stability = estimate_pcs(results, 200, min(50, args.eval_reps), seed + 40000, paired=True)
        for name, result in results.items():
            rows.append({"gamma": gamma, "sigma2": variance, "alpha": alpha, "beta": beta,
                         "method": name, "seed": seed, **policies[name],
                         **{k: result[k] for k in ("mean_profit", "profit_ci_low", "profit_ci_high",
                                                     "mean_service_level", "stockout_probability")},
                         "portfolio_win_rate": stability["win_rate"],
                         "portfolio_reference_best": stability["reference_best"]})
        print(f"Completed scenario {index + 1}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "sensitivity.csv", index=False)
    for parameter in ("gamma", "sigma2", "alpha", "beta"):
        means = frame.groupby([parameter, "method"], as_index=False)["mean_profit"].mean()
        fig = px.line(means, x=parameter, y="mean_profit", color="method", markers=True,
                      title=f"Mean profit by {parameter}, averaged over other settings")
        fig.write_html(args.output / f"{parameter}.html", include_plotlyjs=True)
    (args.output / "settings.json").write_text(json.dumps({
        **vars(args), "output": str(args.output), "base": base,
        "note": "Prototype searches and within-portfolio bootstrap stability. No global oracle."
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
