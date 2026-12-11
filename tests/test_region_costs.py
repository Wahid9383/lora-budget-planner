import copy
import gc

import pytest
import torch

from lora_budget.config import ROOT, load_config
from lora_budget.fixtures import tiny_model
from lora_budget.io import file_sha256
from lora_budget.model import make_optimizer, seed_everything
from lora_budget.policies import RUNTIME_SOURCES, PolicyRuntime, uniform_plan, validate_capability
from lora_budget.region_costs import RegionTimer
from lora_budget.train import update


@pytest.mark.parametrize("policy", ["keep", "checkpoint", "mixed"])
def test_region_hooks_preserve_gradients_identify_replay_and_release_tensors(policy):
    seed_everything(42)
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"), layers=3, dropout=0.25)
    other = copy.deepcopy(model)
    left, right = make_optimizer(model, cfg), make_optimizer(other, cfg)
    runtime = PolicyRuntime(other, right, uniform_plan(policy, 3, 1), cfg)
    timer = RegionTimer(runtime)
    x = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2]])
    labels = x.clone()
    labels[:, :3] = -100
    gradients = []
    def capture(module):
        gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in module.parameters() if p.requires_grad]))
    seed_everything(77)
    update(model, left, torch.amp.GradScaler("cuda", enabled=False), [(x, labels)], cfg,
           device="cpu", gradient_callback=capture)
    timer.start_update(0, warmup=False)
    seed_everything(77)
    update(other, right, torch.amp.GradScaler("cuda", enabled=False), [(x, labels)], cfg,
           device="cpu", gradient_callback=capture, runtime=runtime)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    summary = timer.summary()
    assert summary["pending_events"] == summary["open_module_scopes"] == 0
    assert any(row["region"].startswith("attention.") for row in timer.samples)
    assert any(row["region"].startswith("mlp.") for row in timer.samples)
    if "CHECKPOINT" in runtime.plan.actions:
        assert any(row["region"].startswith("block.") and row["execution"] == "replay" for row in timer.samples)
        assert any(row["execution"] == "replay" and row["outcome"] != "completed" for row in timer.samples)
    assert runtime.current_execution == "original"
    gc.collect()
    assert runtime.manager.live_handles == 0
    runtime.close()
    assert timer.closed and not timer.hooks


def test_region_exception_removes_hooks_and_restores_execution():
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"), layers=3)
    runtime = PolicyRuntime(model, make_optimizer(model, cfg), uniform_plan("checkpoint", 3), cfg)
    timer = RegionTimer(runtime)
    def failure(module, inputs):
        raise RuntimeError("deliberate forward failure")
    hook = runtime.layers[0].mlp.register_forward_pre_hook(failure)
    with pytest.raises(RuntimeError, match="deliberate"):
        with runtime.capture():
            model(torch.tensor([[1, 2, 3]]))
    hook.remove()
    gc.collect()
    assert timer.summary()["open_module_scopes"] == 0
    assert runtime.current_execution == "original"
    runtime.close()
    assert timer.closed


def test_production_gate_rejects_changed_layout_or_source():
    cfg = load_config(ROOT / "configs/seq512.yaml", resolved=True)
    cap = {"correctness_gate": "passed", "model": cfg["model"], "tested_sequence_lengths": [512],
           "tested_layout": {"microbatch": 1, "accumulation": 4},
           "enabled_actions": ["KEEP", "CHECKPOINT", "OFFLOAD"],
           "runtime_source_sha256": {name: file_sha256(ROOT / "src/lora_budget" / name) for name in RUNTIME_SOURCES}}
    plan = uniform_plan("mixed", 22)
    validate_capability(cfg, plan, cap)
    changed = copy.deepcopy(cfg)
    changed["train"]["microbatch"] = 2
    with pytest.raises(ValueError, match="layout"):
        validate_capability(changed, plan, cap)
    cap["runtime_source_sha256"]["policies.py"] = "outdated"
    with pytest.raises(ValueError, match="sources changed"):
        validate_capability(cfg, plan, cap)
