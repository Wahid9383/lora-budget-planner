import itertools
import json

import pytest
import torch

from lora_budget.inventory import tensor_metadata
from lora_budget.offload import PinnedPool
from lora_budget.pool_model import admit_payloads, extract_pool_template, pool_costs
from lora_budget.profiled_simulator import predict
from test_profiled_simulator import model_fixture


def template():
    return {"blocks": 4, "handles": [{"region": i, "bytes": n, "dtype": "torch.uint8", "unpacks": 1}
                                     for i, n in enumerate((8, 7, 3, 2))]}


@pytest.mark.parametrize("limit", [8, 10, 16, 64])
def test_ordered_admission_matches_real_cached_pool_for_all_four_block_policies(limit):
    graph = template()
    for actions in itertools.product(("KEEP", "CHECKPOINT", "OFFLOAD"), repeat=4):
        predicted = admit_payloads(graph, actions, limit)
        runtime = PinnedPool(limit, pin_memory=False)
        for _ in range(4):
            accepted, tokens = [], []
            for row in graph["handles"]:
                if actions[row["region"]] == "OFFLOAD":
                    got = runtime.acquire((row["bytes"],), torch.uint8)
                    if got is not None:
                        tokens.append(got[0]); accepted.append(row["region"])
            assert accepted == [row["region"] for row in predicted["selected"]]
            assert runtime.owned_bytes == runtime.active_bytes == predicted["owned_bytes"]
            for token in reversed(tokens):
                runtime.release(token)
            assert runtime.active_bytes == 0 and runtime.owned_bytes == predicted["owned_bytes"]
        runtime.close()


def test_later_region_demand_is_not_zero_when_uniform_policy_filled_the_pool():
    graph = template()
    uniform = admit_payloads(graph, ("OFFLOAD",)*4, 10)
    assert [row["region"] for row in uniform["selected"]] == [0, 3]
    mixed = admit_payloads(graph, ("KEEP", "OFFLOAD", "OFFLOAD", "OFFLOAD"), 10)
    assert [row["region"] for row in mixed["selected"]] == [1, 2]
    assert mixed["owned_bytes"] == 10
    late_only = admit_payloads(graph, ("KEEP", "KEEP", "OFFLOAD", "KEEP"), 10)
    assert late_only["owned_bytes"] == 3  # Uniform run had rejected this save.


def write_trace(path, early_release=False):
    def pack(handle, region, protected=False):
        metadata = tensor_metadata(torch.ones(2, 2))
        metadata.update(device="cuda:0", address=handle*1000)
        return {**metadata, "event": "pack", "handle": handle, "region": region,
                "source_category": "frozen_weights" if protected else "activation_or_working_tensor",
                "phase": "forward", "update": 5, "microstep": 1}
    rows = [pack(1, "attention.0"), pack(2, "mlp.1"), pack(3, "mlp.1", True)]
    tail = [{"event": "unpack", "handle": i, "update": 5} for i in (3, 2, 2, 1)]
    tail += [{"event": "release", "handle": i, "update": 5} for i in (3, 2, 1)]
    if early_release:
        rows.insert(1, tail.pop(-1))
    path.write_text("\n".join(json.dumps(x) for x in rows+tail)+"\n")


def test_pool_template_excludes_parameters_and_keeps_repeated_unpack_counts(tmp_path):
    path = tmp_path/"trace.jsonl"
    write_trace(path)
    result = extract_pool_template(path, 2, minimum_bytes=1)
    assert len(result["handles"]) == 2
    assert [row["unpacks"] for row in result["handles"]] == [1, 2]
    write_trace(path, early_release=True)
    with pytest.raises(ValueError, match="forward completion"):
        extract_pool_template(path, 2, minimum_bytes=1)


def test_copy_costs_charge_actual_admitted_payloads_and_every_reload():
    graph = template()
    graph["handles"][1]["unpacks"] = 2
    graph["transfer_seconds_by_bytes"] = {d: {str(x): x*.01 for x in (8, 7, 3, 2)} for d in ("D2H", "H2D")}
    model = {"pool_model": graph, "config": {"train": {"accumulation": 4, "pinned_pool_limit_bytes": 10}}}
    result = pool_costs(model, ("KEEP", "OFFLOAD", "OFFLOAD", "KEEP"))
    assert result["D2H_bytes_per_update"] == 40 and result["H2D_bytes_per_update"] == 68
    assert result["D2H_count_per_update"] == 8 and result["H2D_count_per_update"] == 12
    assert result["copy_seconds"] == pytest.approx(1.08)


def test_unvalidated_saturated_mixture_is_not_declared_feasible_by_search_model():
    model = model_fixture()
    graph = template()
    graph["transfer_seconds_by_bytes"] = {d: {str(x): x*.001 for x in (8, 7, 3, 2)} for d in ("D2H", "H2D")}
    model["pool_model"] = graph
    model["config"]["train"].update(accumulation=4, pinned_pool_limit_bytes=10)
    result = predict(model, ("KEEP", "OFFLOAD", "OFFLOAD", "OFFLOAD"), 4*2**20)
    assert "mixed_pool_saturation_GPU_template_unvalidated" in result["violations"]
    assert not result["feasible"]
    assert predict(model, ("OFFLOAD",)*4, 4*2**20)["predicted_pinned_bytes"] == 10
