"""Model loading, LoRA injection, and unique-storage/parameter correctness audits."""

import hashlib
from collections import Counter

import torch


def seed_everything(seed):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def inject_adapters(base, cfg):
    from peft import LoraConfig, get_peft_model

    base.requires_grad_(False)
    targets = cfg["model"]["targets"]
    modules = [name for name, layer in base.named_modules()
               if isinstance(layer, torch.nn.Linear) and name.rsplit(".", 1)[-1] in targets]
    found = {name.rsplit(".", 1)[-1] for name in modules}
    if found != set(targets):
        raise ValueError(f"Adapter module mismatch: missing {set(targets) - found}")
    model = get_peft_model(base, LoraConfig(
        r=cfg["model"]["rank"], lora_alpha=cfg["model"]["alpha"],
        lora_dropout=cfg["model"]["dropout"], target_modules=targets,
        bias="none", task_type="CAUSAL_LM", init_lora_weights=True))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_disable()
    return model, modules


def load_model(cfg, observer=None):
    from transformers import AutoModelForCausalLM
    from .data import local_inputs

    local, _ = local_inputs(cfg)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg["model"]["precision"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is unavailable; use validated FP16 settings")
    base = AutoModelForCausalLM.from_pretrained(local, dtype=dtype, local_files_only=True,
                                               attn_implementation=cfg["model"]["attention_backend"],
                                               low_cpu_mem_usage=True)
    if cfg["data"]["sequence_length"] > base.config.max_position_embeddings:
        raise ValueError("Sequence length exceeds model context limit")
    if observer is not None:
        observer.model = base
        observer.point("after_base_cpu_load")
    model, modules = inject_adapters(base, cfg)
    if observer is not None:
        observer.model = model
        observer.point("after_adapter_cpu_injection")
    return model, modules


def unique_parameter_bytes(model, trainable):
    storages = {}
    for parameter in model.parameters():
        if parameter.requires_grad == trainable:
            storage = parameter.untyped_storage()
            storages[(str(parameter.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def audit_model(model, target_modules):
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Only LoRA adapters should be trainable")
    return {"target_modules": target_modules, "trainable_names": list(trainable),
            "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
            "trainable_unique_storage_bytes": unique_parameter_bytes(model, True),
            "frozen_unique_storage_bytes": unique_parameter_bytes(model, False),
            "trainable_dtypes": dict(Counter(str(p.dtype) for p in trainable.values())),
            "frozen_dtypes": dict(Counter(str(p.dtype) for p in model.parameters() if not p.requires_grad)),
            "training_kv_cache": model.config.use_cache,
            "attention_implementation": model.config._attn_implementation}


def parameter_digest(model, trainable=False):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad == trainable:
            digest.update(name.encode())
            # uint8 view handles BF16 without converting its numerical values.
            digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def make_optimizer(model, cfg):
    train = cfg["train"]
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=train["learning_rate"], betas=tuple(train["betas"]),
                            eps=train["epsilon"], weight_decay=train["weight_decay"],
                            foreach=False, fused=False, capturable=False)
