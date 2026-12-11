import copy

import torch

from lora_budget.config import ROOT, load_config
from lora_budget.fixtures import run_fixture, tiny_model
from lora_budget.model import parameter_digest, seed_everything, unique_parameter_bytes
from lora_budget.train import token_nll


torch.set_num_threads(2)


def test_tiny_lora_overfits_without_changing_base(tmp_path):
    result = run_fixture(load_config(ROOT / "configs/project.yaml"), tmp_path / "fixture.json")
    assert result["status"] == "passed"


def test_token_weighted_accumulation_matches_unequal_microbatches():
    seed_everything(42)
    model, _ = tiny_model(load_config(ROOT / "configs/project.yaml"))
    # Move away from the zero-B initialization so both factors have useful gradients.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and "lora_B" in name:
                parameter.normal_(std=0.01)
    other = copy.deepcopy(model)
    ids = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2], [1, 6, 8, 10, 12, 14, 16, 2]])
    labels = ids.clone()
    labels[0, :2] = -100
    labels[1, :6] = -100
    denominator = int((labels[:, 1:] != -100).sum())
    token_nll(model(ids, use_cache=False).logits, labels).div(denominator).backward()
    for i in range(2):
        token_nll(other(ids[i:i+1], use_cache=False).logits, labels[i:i+1]).div(denominator).backward()
    for (name, a), (_, b) in zip(model.named_parameters(), other.named_parameters()):
        if a.requires_grad:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7, msg=name)
        else:
            assert a.grad is None and b.grad is None


def test_tied_parameter_and_view_storage_is_counted_once():
    model = torch.nn.Module()
    weight = torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)
    model.register_parameter("weight", weight)
    model.register_parameter("tied", weight)
    model.register_parameter("view", torch.nn.Parameter(weight[:4], requires_grad=False))
    assert unique_parameter_bytes(model, trainable=False) == weight.untyped_storage().nbytes()
