import copy

import pytest
import torch

from lora_budget.extended import ACTIONS, COPYING, ExtendedPlan, ExtendedRuntime

BLOCKS = 4


def fixture_model():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(3)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=BLOCKS,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, attn_implementation="eager"))
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.02)
    return model.train()


def gradients(model, plan=None):
    cfg = {"train": {"pinned_pool_limit_bytes": 2**24}}
    runtime = ExtendedRuntime(model, plan, cfg) if plan else None
    ids = torch.arange(24).reshape(1, 24) % 64
    loss = model(input_ids=ids, use_cache=False).logits.float().square().mean()
    loss.backward()
    result = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    if runtime:
        runtime.close()
    return loss.detach(), result


PLANS = [ExtendedPlan([a] * BLOCKS) for a in ACTIONS if a not in COPYING]
PLANS += [ExtendedPlan(["KEEP"] * BLOCKS, segments=[[0, 2], [2, 2]]), ExtendedPlan(["CORE"] + ["KEEP"] * 3, segments=[[1, 3]]),
          ExtendedPlan(["REPLAY", "CORE", "MLP", "BLOCK"])]


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: "-".join(p.actions) + str(p.segments))
def test_actions_preserve_loss_and_gradients(plan):
    model = fixture_model()
    loss, expected = gradients(model)
    other, actual = gradients(model, plan)
    assert torch.equal(loss, other)
    assert expected.keys() == actual.keys() and all(torch.equal(expected[k], actual[k]) for k in expected)


def test_runtime_restores_the_model():
    model = fixture_model()
    _, expected = gradients(model)
    gradients(model, ExtendedPlan(["CORE", "REPLAY", "ATTN", "BLOCK"]))
    _, again = gradients(model)
    assert all(torch.equal(expected[k], again[k]) for k in expected)


@pytest.mark.parametrize("bad", [
    {"actions": ["PAGE"]}, {"actions": ["KEEP"], "copy_mode": "lazy"}, {"actions": ["KEEP"], "lookahead": 3},
    {"actions": ["OFFLOAD"], "copy_mode": "blocking", "lookahead": 1},
    {"actions": ["KEEP"] * 3, "segments": [[0, 2], [1, 2]]}, {"actions": ["KEEP"] * 2, "segments": [[1, 2]]},
    {"actions": ["BLOCK", "KEEP"], "segments": [[0, 2]]}])
def test_invalid_plans_are_rejected(bad):
    with pytest.raises(ValueError):
        ExtendedPlan(**copy.deepcopy(bad))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="copies need a CUDA device")
@pytest.mark.parametrize("action", COPYING)
@pytest.mark.parametrize("mode,lookahead", [("blocking", 0), ("async", 0), ("async", 1), ("async", 2)])
def test_copying_actions_on_gpu(action, mode, lookahead):
    model = fixture_model().cuda()

    def run(plan=None):
        runtime = ExtendedRuntime(model, plan, {"train": {"pinned_pool_limit_bytes": 2**24}}) if plan else None
        model(input_ids=(torch.arange(24).reshape(1, 24) % 64).cuda(), use_cache=False).logits.float().square().mean().backward()
        result = [p.grad.clone() for p in model.parameters() if p.requires_grad]
        model.zero_grad(set_to_none=True)
        if runtime:
            assert runtime.summary()["copies"]["D2H_count"] > 0
            runtime.close()
        return result
    expected = run()
    actual = run(ExtendedPlan([action] * BLOCKS, copy_mode=mode, lookahead=lookahead, minimum_offload_bytes=1))
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
