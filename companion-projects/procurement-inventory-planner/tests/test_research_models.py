"""Unit tests for procurement checks and inventory research methods."""

import unittest
from unittest.mock import patch

import numpy as np

from research_models import (
    GOVERNANCE_CASES, apuv_inspired_select, benchmark_summary, estimate_pcs,
    formal_check, governance_review, landed_offer_metrics, optimize_fado,
    optimize_taso_ga, policy_candidates, rule_extract_offer,
    simulate_inventory_policy, validate_model_proposal, validate_policy,
)


def scenario() -> dict:
    return {
        "horizon": 12, "daily_demand": 10.0, "demand_sd": 2.0, "initial_stock": 20.0,
        "order_capacity": 40.0, "regular_lead_days": 2, "emergency_lead_days": 1,
        "disruption_probability": 0.25, "disruption_days": 3, "supply_mode": "alternating",
        "normal_duration": 4.0, "disrupted_duration": 3.0, "selling_price": 20.0,
        "normal_duration_sd": 1.0, "disrupted_duration_sd": 1.0,
        "unit_cost": 8.0, "holding_cost": 1.0, "lost_sales_penalty": 3.0,
        "regular_fixed_cost": 5.0, "emergency_fixed_cost": 10.0,
        "emergency_cost_multiplier": 1.5,
    }


POLICY = {"s_r": 8.0, "S_r": 30.0, "s_e": 5.0, "S_e": 25.0}


class ProcurementTests(unittest.TestCase):
    def test_formal_check_rejects_missing_and_unverified_terms(self) -> None:
        analysis = {"certifications": ["ISO 90010"], "payment_terms": "Not provided",
                    "delivery_terms": "", "lead_time_days": 5, "missing_fields": [],
                    "evidence": [{"quote": "warranty", "verified": False}]}
        checks = formal_check(analysis, "ISO 9001", ["payment", "delivery", "incoterm", "warranty"])
        self.assertEqual([x["Status"] for x in checks],
                         ["Needs review", "Missing / review", "Pass", "Missing / review", "Missing / review"])

    def test_landed_cost_allocates_fixed_costs(self) -> None:
        metrics = landed_offer_metrics({"supplier": "A", "unit_price_inr": 100,
                                        "tooling_cost_inr": 200, "freight_inr": 100}, 10)
        self.assertEqual(metrics["Landed unit cost (₹)"], 130)
        self.assertEqual(metrics["Total cost at required quantity (₹)"], 1300)

    def test_multiple_lines_are_visible(self) -> None:
        result = rule_extract_offer("a.txt", [{"page": 1, "text": "Unit price: INR 10\nUnit price: INR 20"}])
        self.assertTrue(result["warnings"])
        self.assertEqual(len([x for x in result["line_items"] if x["field"] == "unit_price"]), 2)

    def test_governance_cases_and_quotes(self) -> None:
        for case in GOVERNANCE_CASES:
            with self.subTest(case=case["case"]):
                self.assertIn(case["expected"], governance_review(case["text"]))
        self.assertIn("Unverified source quotation", governance_review("source", [{"quote": "invented"}]))

    def test_benchmark_aggregation(self) -> None:
        rows = [{"participant": "A", "method": "human", "seconds": 10, "accuracy": 1},
                {"participant": "A", "method": "human", "seconds": 20, "accuracy": 0.5}]
        summary = benchmark_summary(rows)[0]
        self.assertEqual(summary["mean_seconds"], 15)
        self.assertEqual(summary["mean_accuracy"], 0.75)
        self.assertAlmostEqual(summary["efficiency_30_70"], (1 + 0.5 * 0.3 + 0.5 * 0.7) / 2)
        with self.assertRaises(ValueError):
            benchmark_summary([{**rows[0], "seconds": 0}])


class InventoryTests(unittest.TestCase):
    def test_simulator_invariants_and_reproducibility(self) -> None:
        for mode in ("hazard", "alternating"):
            with self.subTest(mode=mode):
                params = {**scenario(), "supply_mode": mode}
                first = simulate_inventory_policy(POLICY, params, 50, 42)
                second = simulate_inventory_policy(POLICY, params, 50, 42)
                np.testing.assert_array_equal(first["profits"], second["profits"])
                self.assertGreaterEqual(first["invariants"]["min_inventory"], 0)
                self.assertLessEqual(first["invariants"]["max_order"], params["order_capacity"])
                self.assertEqual(first["invariants"]["disrupted_receipts"], 0)
                self.assertTrue(0 <= first["mean_service_level"] <= 1)
                if mode == "alternating":
                    self.assertLessEqual(first["invariants"]["max_inventory"], params["order_capacity"])

    def test_zero_lead_and_capacity(self) -> None:
        params = {**scenario(), "regular_lead_days": 0, "emergency_lead_days": 0}
        result = simulate_inventory_policy({**POLICY, "S_r": 1000, "S_e": 1000}, params, 100, 9)
        self.assertLessEqual(result["invariants"]["max_inventory"], params["order_capacity"])
        self.assertLessEqual(result["invariants"]["max_order"], params["order_capacity"])

    def test_invalid_policy_and_proposal(self) -> None:
        with self.assertRaises(ValueError):
            validate_policy({**POLICY, "S_r": 1})
        self.assertEqual(validate_model_proposal(scenario())["horizon"], 12)
        with self.assertRaises(ValueError):
            validate_model_proposal({**scenario(), "order_capacity": -1})
        with self.assertRaises(ValueError):
            validate_model_proposal({**scenario(), "code": "unexpected"})

    def test_grid_seeds_and_offset(self) -> None:
        params = scenario()
        with patch("research_models.simulate_inventory_policy", return_value={"mean_profit": 1}) as simulation:
            optimize_fado(params, 5, seed=7, gamma=20, max_candidates=3, common_random_numbers=False)
            seeds = [call.args[3] for call in simulation.call_args_list]
            self.assertEqual(len({tuple(s.spawn_key) for s in seeds}), 3)
        with patch("research_models.simulate_inventory_policy", return_value={"mean_profit": 1}) as simulation:
            optimize_fado(params, 5, seed=7, run_offset=2, gamma=20, max_candidates=3)
            self.assertTrue(all(list(call.args[3].entropy) == [7, 2, 0]
                                for call in simulation.call_args_list))

    def test_ga_and_grid_feasibility(self) -> None:
        params = scenario()
        for policy in policy_candidates(10, 40, 10, max_candidates=5):
            validate_policy(policy)
            self.assertLessEqual(max(policy.values()), 40)
        best, rows = optimize_taso_ga(params, 8, seed=1, population_size=4, generations=2, gamma=10)
        validate_policy(best)
        self.assertEqual(len(rows), 8)
        for row in rows:
            validate_policy(row)

    def test_sequential_selection_and_bootstrap(self) -> None:
        best, rows = apuv_inspired_select(scenario(), [POLICY, {**POLICY, "S_e": 20}],
                                         max_replications=12, batch_size=4, seed=3)
        validate_policy(best)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(2 <= row["replications"] <= 12 for row in rows))
        results = {"A": {"mean_profit": 2, "profits": np.array([2, 2])},
                   "B": {"mean_profit": 1, "profits": np.array([1, 1])}}
        stability = estimate_pcs(results, 20, 5, seed=4)
        self.assertEqual(stability["reference_best"], "A")
        self.assertEqual(stability["win_rate"], 1)
        self.assertEqual(stability["wins"]["A"], 20)
        paired = estimate_pcs(results, 20, 5, seed=4, paired=True)
        self.assertTrue(paired["paired"])
        self.assertEqual(paired["win_rate"], 1)
        tied = estimate_pcs({"A": results["A"], "B": results["A"]}, 20, 5, seed=4, paired=True)
        self.assertEqual(tied["reference_ties"], ["A", "B"])
        self.assertEqual(tied["win_rate"], 1)

    def test_selection_uses_distinct_batch_streams(self) -> None:
        with patch("research_models.simulate_inventory_policy",
                   return_value={"profits": np.array([0.0, 100.0])}) as simulation:
            apuv_inspired_select(scenario(), [POLICY, {**POLICY, "S_e": 20}],
                                 max_replications=6, batch_size=2, delta=0.01, seed=7)
            streams = [call.args[3] for call in simulation.call_args_list]
            self.assertEqual(len(streams), len({tuple(s.spawn_key) for s in streams}))


if __name__ == "__main__":
    unittest.main()
