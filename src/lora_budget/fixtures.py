"""Small real LoRA models for CPU correctness checks, without model downloads."""

import copy

import torch

from .io import write_json
from .model import inject_adapters, make_optimizer, parameter_digest, seed_everything
from .train import token_nll, update


def tiny_model(cfg, dropout=0.0, layers=2):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = copy.deepcopy(cfg)
    cfg["model"].update(rank=4, alpha=8, precision="fp32", dropout=dropout)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                                       max_position_embeddings=64, attention_dropout=0.0,
                                       use_cache=False, pad_token_id=0))
    base.config._attn_implementation = "eager"
    # A tiny random frozen LM head otherwise bounds the achievable logit margin
    # near zero, making a strong overfit check impossible regardless of adapters.
    # Scale this fixture's fixed head to provide a learnable classification task.
    with torch.no_grad():
        base.lm_head.weight.mul_(10)
    model, _ = inject_adapters(base, cfg)
    return model, cfg


def run_fixture(cfg, output):
    seed_everything(cfg["seed"])
    model, cfg = tiny_model(cfg)
    cfg["train"]["learning_rate"] = 0.01
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ids = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2], [1, 6, 8, 10, 12, 14, 16, 2]])
    labels = ids.clone()
    labels[:, :3] = -100
    before = parameter_digest(model)
    adapter_before = parameter_digest(model, True)
    metrics = [update(model, optimizer, scaler, [(ids, labels)], cfg, device="cpu") for _ in range(40)]
    checks = {"loss_decreased": metrics[-1]["loss"] < 0.6 * metrics[0]["loss"],
              "frozen_unchanged": before == parameter_digest(model),
              "adapters_updated": adapter_before != parameter_digest(model, True),
              "initial_A_zero_expected": metrics[0]["nonzero_lora_A_gradients"] == 0,
              "initial_B_nonzero": metrics[0]["nonzero_lora_B_gradients"] > 0,
              "later_A_nonzero": metrics[1]["nonzero_lora_A_gradients"] > 0,
              "frozen_no_gradients": all(not row["frozen_have_gradients"] for row in metrics)}
    result = {"status": "passed" if all(checks.values()) else "failed", "device": "cpu",
              "checks": checks, "first_loss": metrics[0]["loss"], "final_loss": metrics[-1]["loss"],
              "updates": len(metrics), "frozen_fixture_lm_head_scale": 10,
              "gpu_performance_evidence": False}
    write_json(output, result)
    if result["status"] != "passed":
        raise RuntimeError(f"Tiny overfit fixture failed: {checks}")
    return result
