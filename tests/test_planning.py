import copy

import pytest

from lora_budget.io import fingerprint, read_json
from lora_budget.planning import key_differences, make_budgets, normalized_key, validate_profile_config


def test_budget_change_is_the_only_accepted_workload_key_normalization():
    key = {"sha256": "unused", "gpu": {"uuid": "one"}, "training": {"budget_total_bytes": 1200},
           "placement": {"cpu_affinity": [8, 9]}, "runtime": {"version": 1}}
    same = copy.deepcopy(key)
    same["training"]["budget_total_bytes"] = 800
    assert normalized_key(key, 1200) == normalized_key(same, 1200)
    same["gpu"]["uuid"] = "two"
    assert normalized_key(key, 1200) != normalized_key(same, 1200)
    same = copy.deepcopy(key)
    same["placement"]["cpu_affinity"] = [10, 11]
    assert normalized_key(key, 1200) != normalized_key(same, 1200)


def test_preflight_differences_identify_real_changes_and_exclude_allowed_cap():
    expected = {"sha256": "one", "gpu": {"uuid": "gpu-one"},
                "placement": {"cpu_affinity": [8, 9], "topology": {"stdout": "8-15"}},
                "training": {"budget_total_bytes": 1200}}
    actual = copy.deepcopy(expected)
    actual["sha256"] = "two"
    actual["training"]["budget_total_bytes"] = 800
    actual["gpu"]["uuid"] = "gpu-two"
    actual["placement"]["topology"]["stdout"] = "8-23"
    differences = key_differences(actual, expected, 1200)
    assert {row["field"] for row in differences} == {"gpu.uuid", "placement.topology.stdout"}
    assert actual["training"]["budget_total_bytes"] == 800


def test_configuration_cannot_hide_shape_or_external_allowance_changes():
    cfg = {"model": {"precision": "fp16"}, "data": {"sequence_length": 512},
           "train": {"budget_total_bytes": 1200, "external_allowance_bytes": 100}}
    model = {"config": cfg, "external_allowance_bytes": 100}
    changed = copy.deepcopy(cfg)
    changed["train"]["budget_total_bytes"] = 800
    validate_profile_config(model, changed, 800)
    changed["data"]["sequence_length"] = 1024
    with pytest.raises(ValueError, match="Stale"):
        validate_profile_config(model, changed, 800)
    with pytest.raises(ValueError, match="allowance"):
        validate_profile_config(model, cfg, 50)


def test_budgets_freeze_plan_quantiles_and_refuse_rewrite(tmp_path):
    gib = 2**30
    model = {"memory_margin_bytes": gib//4, "profile_fingerprint": "one", "calibration_residuals": [
        {"policy": "keep", "measured_process_envelope_bytes": 6*gib},
        {"policy": "checkpoint", "measured_process_envelope_bytes": 3*gib},
        {"policy": "offload", "measured_process_envelope_bytes": 4*gib}]}
    path = tmp_path / "budgets.json"
    result = make_budgets(model, path)
    assert result == read_json(path)
    assert result["budgets"]["middle"]["budget_total_bytes"] == 4.5*gib
    assert set(result["budgets"]) == {"tight", "middle", "loose"}
    assert all(value["budget_total_bytes"] % (16*2**20) == 0 for value in result["budgets"].values())
    with pytest.raises(FileExistsError):
        make_budgets(model, path)


def test_uncertainty_can_reject_a_narrow_budget_interval(tmp_path):
    model = {"memory_margin_bytes": 100, "calibration_residuals": [
        {"policy": "keep", "measured_process_envelope_bytes": 500},
        {"policy": "checkpoint", "measured_process_envelope_bytes": 400}]}
    with pytest.raises(ValueError, match="too small"):
        make_budgets(model, tmp_path / "budgets.json")


def test_validation_selects_measured_winner_and_preserves_numerical_and_oom_failures(tmp_path, monkeypatch):
    import subprocess
    from lora_budget import planning
    from lora_budget.io import write_json

    cfg = {"data": {"sequence_length": 512}, "train": {"budget_total_bytes": 1000, "external_allowance_bytes": 100}}
    calibration_cfg = copy.deepcopy(cfg)
    calibration_cfg["train"]["budget_total_bytes"] = 5000
    key = {"gpu": {"uuid": "one"}, "training": {"budget_total_bytes": 5000}}
    reference = tmp_path / "profile/runs/keep_benchmark/inventory.json"
    write_json(reference, {"adapters_after_sha256": "correct"})
    model = {"config": calibration_cfg, "external_allowance_bytes": 100,
             "profile_root": str(tmp_path / "profile"), "profile_fingerprint": fingerprint(key)}
    monkeypatch.setattr(planning, "load_validated_model", lambda *args: model)
    candidates = []
    for i, predicted in enumerate((.1, 1.5, .9, .2)):
        candidates.append({"candidate_id": f"candidate_{i}", "runtime_policy": {"actions": ["KEEP"]},
            "prediction": {"predicted_update_seconds": predicted, "predicted_process_peak_bytes": 650},
            "unseen_policy_prediction": True, "profiled_split": None})
    path = tmp_path / "plan.json"
    write_json(path, {"config": cfg, "model_path": "unused", "prediction_validation_path": "unused",
        "budget_total_bytes": 1000, "calibration_budget_total_bytes": 5000,
        "budget_id": "tight", "candidates": candidates})
    def run(argv, **kwargs):
        if "scripts/check_placement.py" in argv:
            return subprocess.CompletedProcess(argv, 0)
        directory = tmp_path / "validation/runs" / Path(argv[argv.index("--plan")+1]).stem
        index = int(directory.name.split("_")[-1])
        if index == 3:
            write_json(directory / "failure.json", {"status": "oom", "message": "synthetic OOM"})
            return subprocess.CompletedProcess(argv, 1)
        actual = {"status": "passed", "adapters_after_sha256": "wrong" if index == 2 else "correct",
            "envelope": {"passed": True}, "memory": {"max_reserved_bytes": 500, "max_allocated_bytes": 400},
            "sampling": {"peak_owned_pinned_pool_bytes": 0}, "seconds_per_update": (2., 1., .5)[index]}
        write_json(directory / "inventory.json", actual)
        actual_key = copy.deepcopy(key)
        actual_key["training"]["budget_total_bytes"] = 1000
        write_json(directory / "workload_key.json", actual_key)
        return subprocess.CompletedProcess(argv, 0)
    from pathlib import Path
    monkeypatch.setattr(planning.subprocess, "run", run)
    def stage(name, argv, root, ceiling, deadline):
        result = run(argv)
        if result.returncode:
            raise planning.StageFailure(name, result.returncode)
        return {"status": "passed"}
    monkeypatch.setattr(planning, "run_stage", stage)
    monkeypatch.delenv("LORA_BUDGET_DEADLINE", raising=False)
    result = planning.validate_plan(path, tmp_path / "validation")
    assert result["selected_candidate_id"] == "candidate_1"
    rows = read_json(tmp_path / "validation/validation.json")["rows"]
    assert rows[2]["status"] == "rejected" and not rows[2]["checks"]["adapters_bitwise_match_KEEP"]
    assert rows[3]["status"] == "oom"
