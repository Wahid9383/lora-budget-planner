import copy

import numpy as np
import pytest
import torch

from lora_budget.quality_protocol import (compare_training_states, compare_trajectories,
                                         epoch_groups, token_target)
from lora_budget.quality_train import gradient_digest


def test_epoch_covers_every_block_and_keeps_final_partial_update():
    groups = epoch_groups(2903, 1, 4)
    assert len(groups) == 726 and groups[-1] == [2900, 2901, 2902]
    assert [i for group in groups for i in group] == list(range(2903))
    assert epoch_groups(7, 2, 2) == [[0, 1, 2, 3], [4, 5, 6]]
    with pytest.raises(ValueError):
        epoch_groups(0, 1, 4)


def test_epoch_counts_shifted_targets_and_rejects_duplicate_or_missing_blocks():
    ids = np.arange(35).reshape(7, 5)
    labels = ids.copy()
    labels[:, 0] = -100
    labels[2, 2:] = -100
    groups = epoch_groups(7, 1, 4)
    target = token_target(ids, labels, groups)
    assert target["forward_tokens"] == 35 and target["supervised_target_tokens"] == 25
    assert target["updates"] == 2 and target["last_group_blocks"] == 3
    with pytest.raises(ValueError):
        token_target(ids, labels, groups + [[0]])
    with pytest.raises(ValueError):
        token_target(ids, labels, [[0, 1]])


def trajectory():
    return [{"update": i+1, "block_ids": [4*i+j for j in range(4)], "loss": 1/(i+1),
             "gradient_norm_before_clipping": 2., "target_tokens": 100, "forward_tokens": 200,
             "optimizer_step_skipped": False, "scaler_before": 65536., "scaler_after": 65536.,
             "gradient_sha256": str(i), "adapter_sha256": str(i), "memory": {"max": 9}}
            for i in range(200)]


@pytest.mark.parametrize("field,value", [("loss", .123), ("gradient_sha256", "changed"),
                                         ("adapter_sha256", "changed"), ("block_ids", [1, 2]),
                                         ("target_tokens", 90), ("optimizer_step_skipped", True)])
def test_trajectory_gate_detects_numerical_token_and_update_changes(field, value):
    reference = trajectory()
    changed = copy.deepcopy(reference)
    changed[50][field] = value
    result = compare_trajectories(reference, changed)
    assert result["status"] == "failed" and result["first_different_update"] == 51
    assert compare_trajectories(reference, changed[:-1])["checks"]["same_update_count"] is False


def test_trajectory_gate_compares_computation_without_confounding_memory_or_time():
    reference = trajectory()
    changed = copy.deepcopy(reference)
    changed[50]["memory"] = {"max": 2}
    changed[50]["duration"] = 999
    assert compare_trajectories(reference, changed)["status"] == "passed"
    assert compare_trajectories([], [])["status"] == "failed"


def test_gradient_digest_uses_actual_unscaled_gradient_values_and_requires_all_adapters():
    model = torch.nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match="no gradient"):
        gradient_digest(model)
    model(torch.ones(1, 2)).sum().backward()
    first = gradient_digest(model)
    model.weight.grad[0, 0] += 1
    assert gradient_digest(model) != first


def test_resume_state_comparison_rejects_seed_cursor_and_token_mismatches():
    state = {"training_seed": 42, "completed_updates": 200, "next_block": 800,
             "forward_tokens": 409600, "supervised_target_tokens": 250000,
             "skipped_updates": 0, "grouping_sha256": "grouping"}
    assert all(compare_training_states(state, dict(state)).values())
    for key in state:
        changed = dict(state)
        changed[key] = "changed"
        assert not all(compare_training_states(state, changed).values())


def test_resume_then_final_partial_update_matches_continuous_training(tmp_path):
    from lora_budget.config import ROOT, load_config
    from lora_budget.fixtures import tiny_model
    from lora_budget.model import make_optimizer, parameter_digest, seed_everything
    from lora_budget.train import restore_checkpoint, save_checkpoint, update

    seed_everything(42)
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"))
    initial = copy.deepcopy(model.state_dict())
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ids = torch.arange(56).reshape(7, 8).remainder(60).add(1)
    labels = ids.clone()
    labels[:, :3] = -100
    groups = epoch_groups(7, 1, 4)
    def batch(group):
        return [(ids[i:i+1], labels[i:i+1]) for i in group]
    frozen = parameter_digest(model)
    update(model, optimizer, scaler, batch(groups[0]), cfg, device="cpu")
    state = {"training_seed": 42, "completed_updates": 1, "next_block": 4}
    save_checkpoint(tmp_path/"resume.pt", model, optimizer, scaler, cfg, state,
                    {"blocks_sha256": "data"}, frozen)
    expected = update(model, optimizer, scaler, batch(groups[1]), cfg, device="cpu")
    digest = parameter_digest(model, True)
    resumed, _ = tiny_model(cfg)
    resumed.load_state_dict(initial)
    resumed_optimizer = make_optimizer(resumed, cfg)
    resumed_scaler = torch.amp.GradScaler("cuda", enabled=False)
    restored = restore_checkpoint(tmp_path/"resume.pt", resumed, resumed_optimizer, resumed_scaler,
                                  cfg, {"blocks_sha256": "data"}, parameter_digest(resumed))
    actual = update(resumed, resumed_optimizer, resumed_scaler, batch(groups[1]), cfg, device="cpu")
    assert restored == state and actual == expected
    assert actual["forward_tokens"] == 24 and actual["target_tokens"] == 15
    assert parameter_digest(resumed, True) == digest
