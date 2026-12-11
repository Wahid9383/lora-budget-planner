import copy
import gc

import pytest
import torch

from lora_budget.config import ROOT, load_config
from lora_budget.fixtures import tiny_model
from lora_budget.inventory import InventoryRecorder, tensor_metadata
from lora_budget.model import make_optimizer, seed_everything
from lora_budget.offload import PinnedPool, SavedTensorManager, eligibility
from lora_budget.policies import Plan, PolicyRuntime, uniform_plan
from lora_budget.train import update


def fixture(dropout=0):
    seed_everything(42)
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"), dropout=dropout, layers=3)
    ids = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2], [1, 6, 8, 10, 12, 14, 16, 2]])
    labels = ids.clone()
    labels[0, :3] = -100
    labels[1, :5] = -100
    return model, cfg, [(ids[:1], labels[:1]), (ids[1:], labels[1:])]


def test_plan_roundtrip_and_disabled_combinations():
    plan = uniform_plan("mixed", 22)
    assert Plan.from_dict(plan.to_dict(), 22) == plan
    assert set(plan.actions) == {"KEEP", "CHECKPOINT", "OFFLOAD"}
    with pytest.raises(ValueError, match="not enabled"):
        Plan(1, "invalid", ("CHECKPOINT_OFFLOAD",)).validate(1)
    with pytest.raises(ValueError, match="exactly one"):
        Plan.from_dict(plan.to_dict(), 3)


@pytest.mark.parametrize("policy", ["checkpoint", "offload", "alternating", "mixed"])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_fp32_policy_loss_gradient_and_updates_match_keep(policy, dropout):
    model, cfg, batches = fixture(dropout)
    other = copy.deepcopy(model)
    a, b = make_optimizer(model, cfg), make_optimizer(other, cfg)
    runtime = PolicyRuntime(other, b, uniform_plan(policy, 3, minimum_bytes=1), cfg)
    for step in range(3):
        gradients = []
        def capture(module):
            gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in module.parameters() if p.requires_grad]))
        seed_everything(77 + step)
        left = update(model, a, torch.amp.GradScaler("cuda", enabled=False), batches, cfg,
                      device="cpu", gradient_callback=capture)
        seed_everything(77 + step)
        right = update(other, b, torch.amp.GradScaler("cuda", enabled=False), batches, cfg,
                       device="cpu", runtime=runtime, gradient_callback=capture)
        assert left["loss"] == pytest.approx(right["loss"], rel=1e-5, abs=1e-7)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-5, atol=1e-7)
        for p, q in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)
        if step == 0:
            assert right["nonzero_lora_A_gradients"] == 0
        else:
            assert right["nonzero_lora_A_gradients"] > 0
    summary = runtime.summary()
    assert summary["saved_tensors"]["live_handles"] == 0
    if "CHECKPOINT" in runtime.plan.actions:
        assert summary["replay_count"] > 0
        assert summary["replay_seconds"] > 0
    assert not summary["framework_gradient_checkpointing"]
    runtime.close()
    assert getattr(other, "_lora_budget_runtime", None) is None


def test_single_hook_manager_coordinates_inventory_and_mixed_policy(tmp_path):
    model, cfg, batches = fixture()
    optimizer = make_optimizer(model, cfg)
    observer = InventoryRecorder(tmp_path, history=False, device="cpu")
    observer.begin_window("mixed_fixture")
    observer.attach(model, optimizer)
    runtime = PolicyRuntime(model, optimizer, uniform_plan("mixed", 3, 1), cfg)
    update(model, optimizer, torch.amp.GradScaler("cuda", enabled=False), batches, cfg,
           device="cpu", observer=observer, runtime=runtime)
    assert observer.live_handles == observer.live_logical_bytes == 0
    assert runtime.manager.live_handles == 0
    assert any(event.get("execution") == "replay" for event in observer.region_events)
    packs = [event for event in observer.tensor_events if event["event"] == "pack"]
    assert packs and all(event["runtime_handle"] is not None for event in packs)
    assert len({event["runtime_handle"] for event in packs}) == len(packs)
    # This mapping joins runtime copy IDs to allocator/inventory handle IDs,
    # including after warmups when their counters no longer coincide.
    mapping = {event["handle"]: event["runtime_handle"] for event in packs}
    assert all(event["handle"] in mapping for event in observer.tensor_events if event["event"] == "unpack")
    runtime.close()
    observer.close()


def test_pool_limit_counts_idle_buffers_and_allows_reuse():
    pool = PinnedPool(64, pin_memory=False)
    token, tensor = pool.acquire((8,), torch.float32)
    assert pool.owned_bytes == pool.active_bytes == 32
    pool.release(token)
    assert pool.owned_bytes == 32 and pool.active_bytes == 0
    reused, same = pool.acquire((2, 4), torch.float32)
    assert reused == token and same.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    assert pool.acquire((16,), torch.float32) is None
    pool.release(reused)
    with pytest.raises(RuntimeError, match="twice"):
        pool.release(reused)
    pool.close()
    assert pool.owned_bytes == 0


def test_filter_protects_storage_and_rejects_unsupported_views():
    source = torch.zeros(16, 16)
    def gpu_metadata(tensor):
        record = tensor_metadata(tensor)
        record["device"] = "cuda:0"  # Pure filter fixture; no GPU copy is claimed.
        record["version"] = 0
        return record
    full = gpu_metadata(source.view(8, 32))
    assert eligibility(full, set(), 1)[0]
    protected = {(full["device"], full["address"])}
    assert eligibility(gpu_metadata(source.t()), protected, 1)[1] == "persistent_storage"
    assert eligibility(gpu_metadata(source[1:]), set(), 1)[1] == "partial_or_overlapping_storage"
    assert eligibility(gpu_metadata(source.t()), set(), 1)[1] == "unsupported_stride"
    assert eligibility(full, set(), 1, marked_mutable=True)[1] == "mutation_sensitive"


def test_cpu_repeated_unpack_mutation_and_nested_hook_capture():
    model, cfg, _ = fixture()
    manager = SavedTensorManager(model, make_optimizer(model, cfg), 1024)
    source = torch.ones(8)
    handle = manager.pack(source)
    assert manager.unpack(handle) is manager.unpack(handle)
    source.add_(1)
    with pytest.raises(RuntimeError, match="mutated"):
        manager.unpack(handle)
    del handle
    gc.collect()
    assert manager.live_handles == 0
    with manager.capture():
        with pytest.raises(RuntimeError, match="Nested"):
            with manager.capture():
                pass
    assert not manager.capturing
    manager.close()


def test_forward_exception_restores_region_stack_and_runtime_wrappers():
    model, cfg, _ = fixture()
    optimizer = make_optimizer(model, cfg)
    before = [layer.forward for layer in model.get_base_model().model.layers]
    runtime = PolicyRuntime(model, optimizer, uniform_plan("alternating", 3, 1), cfg)
    try:
        with runtime.capture():
            model(torch.tensor([[99999]]))
    except (RuntimeError, IndexError):
        pass
    gc.collect()
    assert not runtime.manager.region_stack
    assert not runtime.manager.capturing
    assert runtime.manager.live_handles == 0
    runtime.close()
    assert [layer.forward for layer in model.get_base_model().model.layers] == before
