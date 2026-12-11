import copy
import gc
import weakref

import pytest
import torch

from lora_budget.config import ROOT, load_config
from lora_budget.fixtures import tiny_model
from lora_budget.inventory import InventoryRecorder, storage_inventory
from lora_budget.model import make_optimizer, seed_everything
from lora_budget.trace import AllocationHistory, encode_metadata
from lora_budget.train import update


def annotation(address, **values):
    return {"action": "annotate", "addr": address, "user_metadata": encode_metadata(**values)}


def test_generations_disambiguate_reused_addresses_and_release_is_not_a_free():
    events = [{"action": "segment_alloc", "addr": 1000, "size": 4096},
              {"action": "alloc", "addr": 1000, "size": 400},
              annotation(1000, kind="save", handle=1, logical_bytes=200, storage_bytes=400),
              annotation(1000, kind="release", handle=1),
              annotation(1000, kind="point", point_id=1),
              {"action": "free_requested", "addr": 1000, "size": 400},
              {"action": "free_completed", "addr": 1000, "size": 400},
              {"action": "alloc", "addr": 1000, "size": 100},
              annotation(1000, kind="owner", category="adapters", storage_bytes=100),
              annotation(1000, kind="point", point_id=2)]
    history = AllocationHistory("fixture", [], events)
    assert not history.errors
    assert history.generation_at(1000, 4)["generation"] == 1
    assert history.generation_at(1000, 9)["generation"] == 2
    assert history.points[1]["live_requested_bytes"] == 400
    assert history.points[2]["live_requested_bytes"] == 100
    assert history.handles[1]["allocation_id"] != history.generation_at(1000, 9)["id"]


def test_common_event_reconciles_real_block_size_and_deduplicates_saved_views():
    events = [{"action": "segment_alloc", "addr": 1000, "size": 4096},
              {"action": "alloc", "addr": 1000, "size": 400},
              annotation(1000, kind="save", handle=1, logical_bytes=200, storage_bytes=400),
              annotation(1000, kind="save", handle=2, logical_bytes=200, storage_bytes=400),
              annotation(1000, kind="point", point_id=1)]
    history = AllocationHistory("fixture", [], events)
    segments = [{"total_size": 4096, "blocks": [{"address": 1000, "state": "active_allocated",
                                                  "size": 512, "requested_size": 400}]}]
    classified = history.classify_snapshot({"point_id": 1, "allocated_bytes": 512, "reserved_bytes": 4096}, segments)
    assert all(classified["checks"].values())
    assert classified["logical_saved_tensor_bytes"] == 400
    assert classified["categories"]["retained_activations"] == 400
    assert classified["categories"]["unattributed_allocator_allocations"] == 112
    assert classified["inactive_allocator_reservation_bytes"] == 3584


def test_saved_frozen_weight_view_is_never_credited_as_activation_storage():
    events = [{"action": "segment_alloc", "addr": 1000, "size": 4096},
              {"action": "alloc", "addr": 1000, "size": 400},
              annotation(1000, kind="owner", category="frozen_weights", storage_bytes=400),
              annotation(1000, kind="save", handle=1, logical_bytes=100, storage_bytes=400),
              annotation(1000, kind="point", point_id=1)]
    history = AllocationHistory("fixture", [], events)
    segments = [{"total_size": 4096, "blocks": [{"address": 1000, "state": "active_allocated",
                                                  "size": 512, "requested_size": 400}]}]
    classified = history.classify_snapshot({"point_id": 1, "allocated_bytes": 512, "reserved_bytes": 4096}, segments)
    assert classified["categories"]["frozen_weights"] == 400
    assert classified["categories"]["retained_activations"] == 0


def test_requested_peak_has_one_event_and_keeps_rounding_separate():
    events = [{"action": "segment_alloc", "addr": 1000, "size": 4096},
              {"action": "alloc", "addr": 1000, "size": 400},
              annotation(1000, kind="save", handle=1, logical_bytes=100, storage_bytes=400),
              annotation(1000, kind="point", point_id=1),
              {"action": "alloc", "addr": 1512, "size": 100,
               "user_metadata": encode_metadata(kind="scope", phase="loss", region="loss")},
              annotation(1000, kind="point", point_id=2),
              annotation(1000, kind="release", handle=1),
              {"action": "free_requested", "addr": 1000, "size": 400},
              {"action": "free_completed", "addr": 1000, "size": 400}]
    history = AllocationHistory("fixture", [], events)
    peak = history.requested_peak()
    assert peak["event_index"] == 4
    assert peak["live_requested_bytes"] == 500
    assert peak["categories_requested_bytes"]["retained_activations"] == 400
    assert peak["categories_requested_bytes"]["temporary_and_staging_allocations"] == 100
    assert peak["category_sum_equals_requested_peak"]
    assert peak["preceding_point_id"] == 1 and peak["following_point_id"] == 2


def test_unique_inventory_counts_parameter_alias_views_once():
    model = torch.nn.Module()
    weight = torch.nn.Parameter(torch.zeros(8, 8), requires_grad=False)
    model.register_parameter("weight", weight)
    model.register_parameter("alias", weight)
    model.register_parameter("view", torch.nn.Parameter(weight[:2], requires_grad=False))
    assert sum(row["storage_bytes"] for row in storage_inventory(model)) == weight.untyped_storage().nbytes()


def test_logging_and_repeated_unpack_do_not_keep_payloads_or_graphs(tmp_path):
    recorder = InventoryRecorder(tmp_path, history=False, device="cpu")
    recorder.active = True
    payload = recorder.pack(torch.ones(4, requires_grad=True).sin())
    payload_ref = weakref.ref(payload)
    assert recorder.unpack(payload) is recorder.unpack(payload)
    del payload
    gc.collect()
    assert payload_ref() is None
    assert recorder.live_handles == recorder.live_logical_bytes == 0
    with recorder.observe():
        value = torch.randn(8, requires_grad=True)
        temporary = value.sin()
        reference = weakref.ref(temporary)
        loss = (temporary * temporary).sum()
        loss.backward()
        del temporary, loss, value
    gc.collect()
    assert reference() is None
    assert recorder.live_handles == 0
    def contains_tensor(value):
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, dict):
            return any(contains_tensor(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(contains_tensor(item) for item in value)
        return False
    assert not contains_tensor(recorder.tensor_events)
    assert not contains_tensor(recorder.sites)
    recorder.close()


def test_deferred_and_observed_updates_preserve_audited_numerics(tmp_path):
    seed_everything(42)
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"))
    observed = copy.deepcopy(model)
    left, right = make_optimizer(model, cfg), make_optimizer(observed, cfg)
    a = torch.amp.GradScaler("cuda", enabled=False)
    b = torch.amp.GradScaler("cuda", enabled=False)
    recorder = InventoryRecorder(tmp_path, history=False, device="cpu")
    recorder.begin_window("cpu_fixture")
    recorder.attach(observed, right)
    ids = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2]])
    labels = ids.clone()
    labels[:, :3] = -100
    for _ in range(2):
        expected = update(model, left, a, [(ids, labels)], cfg, device="cpu")
        with recorder.observe():
            actual = update(observed, right, b, [(ids, labels)], cfg, device="cpu",
                            observer=recorder, collect_metrics=False, audit=False)
        assert expected["loss"] == float(actual["nll_sum_device"]) / actual["target_tokens"]
        for p, q in zip(model.parameters(), observed.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert recorder.live_handles == 0
    recorder.close()
    assert not recorder.hooks


def test_exception_unwinds_region_hooks_and_saved_payloads(tmp_path):
    model, cfg = tiny_model(load_config(ROOT / "configs/project.yaml"))
    recorder = InventoryRecorder(tmp_path, history=False, device="cpu")
    recorder.begin_window("exception")
    recorder.attach(model, make_optimizer(model, cfg))
    with pytest.raises((IndexError, RuntimeError)):
        with recorder.observe(), recorder.scope("forward"):
            model(torch.tensor([[99999]]))
    assert not recorder.stack
    recorder.close()
    assert not recorder.hooks
