import copy
import itertools

import pytest

from lora_budget.baseline_search import restricted_candidates
from lora_budget.benchmark_protocol import candidate_grid

from lora_budget.profiled_planner import search
from lora_budget.profiled_simulator import nonnegative_fit, predict, union_storage
from lora_budget.simulator import ACTIONS


def model_fixture():
    templates = {}
    for action in ACTIONS:
        templates[action] = {
            "retained": [{f"boundary.{i}": 8, **({f"local.{i}": 80} if action == "KEEP" else {})} for i in range(4)],
            "forward_increment_bytes": [100]*4,
            "backward_increment_bytes": [40 if action == "CHECKPOINT" else 20]*4}
    return {"regions": [{"replay_seconds": .2+i*.01, "copy_seconds": .5,
                         "pinned_buffers": {"torch.float16:80": 2}} for i in range(4)],
        "memory_templates": templates, "baseline_requested_bytes": 100,
        "head_increment_bytes": 120, "optimizer_increment_bytes": 30,
        "startup_requested_bytes": 180, "reservation_residual_bytes": 10,
        "external_allowance_bytes": 20, "host_baseline_bytes": 200,
        "host_margin_bytes": 10, "memory_margin_bytes": 16,
        "config": {"train": {"host_limit_bytes": 2000, "pinned_pool_limit_bytes": 2000}},
        "timing": {"baseline_seconds": 1., "coefficients": [1., .3, 1., .2, .4],
                   "feature_names": ["replay", "checkpoint_host", "copy", "offload_host", "hooks"]}}


def test_union_counts_aliases_once_and_rejects_inconsistent_generations():
    assert sum(union_storage([{"boundary.1": 8, "local": 20}, {"boundary.1": 8}]).values()) == 28
    with pytest.raises(ValueError, match="Inconsistent"):
        union_storage([{"boundary.1": 8}, {"boundary.1": 16}])


def test_real_model_common_peak_migrates_to_head_and_charges_boundary_owners():
    model = model_fixture()
    model["memory_templates"]["KEEP"]["retained"][1]["boundary.0"] = 8
    keep = predict(model, ("KEEP",)*4)
    checkpoint = predict(model, ("CHECKPOINT",)*4)
    assert keep["predicted_peak_requested_bytes"] == 100+4*88+120
    assert checkpoint["predicted_peak_requested_bytes"] == 100+4*8+120
    assert keep["bottleneck"]["phase"] == "head_loss_backward"
    assert all(point["live_requested_bytes"] == sum(point[name] for name in (
        "persistent_and_conservative_gradient_baseline_bytes", "retained_unique_bytes", "phase_increment_bytes"))
        for point in keep["memory_points"])


def test_timing_serializes_blocking_costs_and_pool_counts_handles_not_aliases():
    model = model_fixture()
    actions = ("KEEP", "CHECKPOINT", "OFFLOAD", "OFFLOAD")
    result = predict(model, actions, 4*2**20)
    assert result["predicted_update_seconds"] == pytest.approx(1.+.21+.3/4+1.+.2/2+.4)
    assert result["schedule"][-1]["end_seconds"] == pytest.approx(result["predicted_update_seconds"])
    assert all(a["end_seconds"] == b["start_seconds"] for a, b in zip(result["schedule"], result["schedule"][1:]))
    assert result["predicted_pinned_bytes"] == 2*2*80
    model["config"]["train"]["pinned_pool_limit_bytes"] = 100
    assert "pinned_pool" in predict(model, actions, 4*2**20)["violations"]


def test_nonnegative_wall_time_fit_handles_collinear_features_without_negative_costs():
    matrix = [[0, 0, 0], [1, 2, 0], [2, 4, 0], [0, 0, 1], [1, 2, 1]]
    target = [0, 3, 6, 4, 7]
    coefficients = nonnegative_fit(matrix, target)
    assert min(coefficients) >= 0
    for row, expected in zip(matrix, target):
        assert sum(a*b for a, b in zip(row, coefficients)) == pytest.approx(expected)


def test_anchored_schedule_contains_real_replays_and_copies_in_dependency_order():
    model = model_fixture()
    model["config"]["train"]["accumulation"] = 4
    model["timing"]["physical_costs_anchored"] = True
    for region in model["regions"]:
        region.update(forward_seconds=.01, D2H_seconds=.2, H2D_seconds=.3)
    result = predict(model, ("KEEP", "CHECKPOINT", "OFFLOAD", "KEEP"))
    assert result["schedule"][-1]["end_seconds"] == pytest.approx(result["predicted_update_seconds"])
    assert sum(row["end_seconds"]-row["start_seconds"] for row in result["schedule"] if row["phase"] == "D2H") == pytest.approx(.2)
    assert sum(row["end_seconds"]-row["start_seconds"] for row in result["schedule"] if row["phase"] == "replay") == pytest.approx(.21)
    for micro in range(4):
        phases = [row["phase"] for row in result["schedule"] if row["region"] == 2 and row["microstep"] == micro]
        assert phases.index("forward") < phases.index("D2H") < phases.index("H2D") < phases.index("backward")


def test_real_search_reports_heuristic_infeasibility_and_enforces_shortlist_bound():
    model = model_fixture()
    result = search(model, 1, width=32)
    assert not result["globally_optimal"]
    assert result["status"] == "no_feasible_candidate_found"
    assert result["infeasibility"]["budget_total_bytes"] == 1
    result = search(model, 4*2**20, width=32)
    assert result["status"] == "predicted_feasible" and len(result["shortlist"]) <= 12
    assert result["GPU_validation_required"]
    assert result["shortlist"][0]["actions"] == ("KEEP",)*4
    assert len({tuple(row["actions"]) for row in result["shortlist"]}) == len(result["shortlist"])


@pytest.mark.parametrize("budget_mib", [350, 450, 700])
def test_production_beam_matches_exhaustive_four_region_fixture(budget_mib):
    """All 3^4 plans can be enumerated here, so the search must find the optimum."""
    model = model_fixture()
    scale = 2**20
    for key in ("baseline_requested_bytes", "head_increment_bytes", "optimizer_increment_bytes",
                "startup_requested_bytes", "reservation_residual_bytes", "external_allowance_bytes",
                "host_baseline_bytes", "host_margin_bytes", "memory_margin_bytes"):
        model[key] *= scale
    for key in ("host_limit_bytes", "pinned_pool_limit_bytes"):
        model["config"]["train"][key] *= scale
    for template in model["memory_templates"].values():
        template["retained"] = [{name: size*scale for name, size in group.items()} for group in template["retained"]]
        for key in ("forward_increment_bytes", "backward_increment_bytes"):
            template[key] = [size*scale for size in template[key]]
    for region in model["regions"]:
        region["pinned_buffers"] = {f"torch.float16:{80*scale}": 2}
    budget = budget_mib*scale
    complete = [predict(model, actions, budget) for actions in itertools.product(ACTIONS, repeat=4)]
    optimum = min(row["predicted_update_seconds"] for row in complete if row["feasible"])
    beam = search(model, budget, width=81)
    winner = predict(model, beam["best_predicted_actions"], budget)
    assert winner["feasible"] and winner["predicted_update_seconds"] == pytest.approx(optimum)
    assert not beam["globally_optimal"]  # No claim outside the declared fixture.
    for action in ("CHECKPOINT", "OFFLOAD"):
        restricted = [row for row in complete if row["feasible"] and set(row["actions"]).issubset({"KEEP", action})]
        greedy = beam["family_results"][f"greedy_{action.lower()}"]
        if greedy["feasible"]:
            assert greedy["predicted_update_seconds"] >= min(row["predicted_update_seconds"] for row in restricted)-1e-10
        proposals = restricted_candidates(model, budget, action, width=16)
        feasible = [predict(model, actions, budget) for actions in proposals["actions"]]
        feasible = [row for row in feasible if row["feasible"]]
        if restricted:
            assert min(row["predicted_update_seconds"] for row in feasible) == pytest.approx(min(row["predicted_update_seconds"] for row in restricted))


def test_baseline_grids_are_bounded_and_exercise_thresholds_for_both_searches():
    grid = candidate_grid(model_fixture(), 4*2**20)
    assert set(grid["families"]) == {"B0", "B1", "B2", "B3", "B4", "B5", "B6", "J"}
    assert all(len(values) <= 12 for values in grid["families"].values())
    for family in ("B2", "B4", "B6", "J"):
        thresholds = {policy["minimum_offload_bytes"] for policy in grid["families"][family] if "OFFLOAD" in policy["actions"]}
        assert thresholds == {256*1024, 2**20, 4*2**20}
    assert all(set(policy["actions"]).issubset({"KEEP", "CHECKPOINT"}) for policy in grid["families"]["B5"])
    assert all(set(policy["actions"]).issubset({"KEEP", "OFFLOAD"}) for policy in grid["families"]["B6"])


@pytest.mark.parametrize("actions,budget", [(("KEEP",), 1), (("KEEP",)*3+("CHECKPOINT_OFFLOAD",), 1), (("KEEP",)*4, 0)])
def test_unsupported_action_shape_or_budget_is_rejected(actions, budget):
    with pytest.raises(ValueError):
        predict(model_fixture(), actions, budget)
