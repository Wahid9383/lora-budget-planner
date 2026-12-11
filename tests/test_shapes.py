import copy
import json

import pytest

from lora_budget.cli import main
from lora_budget.config import ROOT, load_config, write_config
from lora_budget.shape_protocol import packed_data_path, pilot_budgets, shape_id


@pytest.mark.parametrize("length", [512, 1024, 2048])
@pytest.mark.parametrize("command", ["train", "inventory", "validate-policy"])
def test_cli_routes_default_packed_blocks_to_configured_shape(length, command, tmp_path, capsys):
    cfg = load_config(ROOT/"configs/seq512.yaml", resolved=True)
    cfg["data"]["sequence_length"] = length
    path = tmp_path/"config.yaml"
    write_config(path, cfg)
    argv = [command, "--config", str(path), "--output", str(tmp_path/"unused"), "--dry-run"]
    if command == "validate-policy":
        argv += ["--policy", "keep"]
    main(argv)
    result = json.loads(capsys.readouterr().out)
    assert result["data"] == str(ROOT/f"artifacts/data/seq{length}")
    assert result["shape"]["sequence_length"] == length
    assert shape_id(cfg) == f"seq{length}_mb1_acc4"
    assert packed_data_path(cfg) == ROOT/f"artifacts/data/seq{length}"


def test_pilot_budgets_use_only_correct_measured_seeds_and_freeze_interior_caps():
    runs = {"keep": {"status": "passed", "process_envelope_bytes": 8*2**30},
            "checkpoint": {"status": "passed", "process_envelope_bytes": 4*2**30},
            "offload": {"status": "rejected", "process_envelope_bytes": 1}}
    result = pilot_budgets(runs)
    assert result["status"] == "frozen_for_future_matched_benchmark"
    assert result["Mmin_observed_seed_bytes"] == 4*2**30
    amounts = [row["budget_total_bytes"] for row in result["budgets"].values()]
    assert amounts == sorted(set(amounts))
    assert all(4*2**30 < amount < 8*2**30 and amount % (16*2**20) == 0 for amount in amounts)
    assert result["final_timings_observed"] is False


def test_pilot_does_not_invent_KEEP_peak_or_freeze_unresolvable_budget_interval():
    assert pilot_budgets({"keep": {"status": "oom"}})["budgets"] == {}
    runs = {"keep": {"status": "passed", "process_envelope_bytes": 4*2**30},
            "checkpoint": {"status": "passed", "process_envelope_bytes": 4*2**30-128*2**20}}
    assert pilot_budgets(runs)["status"] == "insufficient_measured_headroom"
