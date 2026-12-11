"""Strict input validation; nullable templates cannot silently become limits."""

import copy
import os
import re
from pathlib import Path

import yaml

from .io import fingerprint

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "model": {"id", "revision", "precision", "attention_backend", "rank", "alpha", "dropout", "targets"},
    "data": {"id", "revision", "subset", "validation_examples", "sequence_length"},
    "train": {"microbatch", "accumulation", "learning_rate", "betas", "epsilon", "weight_decay",
              "gradient_clip", "budget_total_bytes", "external_allowance_bytes", "host_limit_bytes",
              "pinned_pool_limit_bytes"},
}


def load_config(path, resolved=False):
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or set(cfg) != {"schema_version", "seed", "cache_root", *FIELDS}:
        raise ValueError("Configuration has missing or unknown top-level fields")
    if cfg["schema_version"] != 1:
        raise ValueError("Unsupported schema version")
    if not isinstance(cfg["seed"], int) or not isinstance(cfg["cache_root"], str):
        raise ValueError("seed must be an integer; cache_root must be a path")
    for section, fields in FIELDS.items():
        if not isinstance(cfg[section], dict) or set(cfg[section]) != fields:
            raise ValueError(f"Missing or unknown {section} fields")
    for section, names in (("model", ("rank", "alpha")), ("data", ("validation_examples", "sequence_length")),
                           ("train", ("microbatch", "accumulation", "host_limit_bytes", "pinned_pool_limit_bytes"))):
        for name in names:
            if type(cfg[section][name]) is not int or cfg[section][name] <= 0:
                raise ValueError(f"{section}.{name} must be a positive integer")
    if cfg["model"]["precision"] not in ("fp32", "fp16", "bf16"):
        raise ValueError("Unsupported precision")
    if cfg["model"]["attention_backend"] not in ("eager", "sdpa"):
        raise ValueError("Attention backend must be eager or sdpa")
    if not 0 <= cfg["model"]["dropout"] < 1:
        raise ValueError("Invalid LoRA dropout")
    if not cfg["model"]["targets"] or len(set(cfg["model"]["targets"])) != len(cfg["model"]["targets"]):
        raise ValueError("Adapter targets must be a nonempty unique list")
    for name in ("learning_rate", "epsilon", "gradient_clip"):
        if cfg["train"][name] <= 0:
            raise ValueError(f"train.{name} must be positive")
    if len(cfg["train"]["betas"]) != 2 or any(not 0 <= b < 1 for b in cfg["train"]["betas"]):
        raise ValueError("Invalid AdamW betas")
    for section in ("model", "data"):
        revision = cfg[section]["revision"]
        if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"{section}.revision must be an immutable 40-character commit hash")
        if resolved and revision is None:
            raise ValueError(f"Resolve {section}.revision before execution")
    total, external = (cfg["train"][key] for key in ("budget_total_bytes", "external_allowance_bytes"))
    if total is not None and (type(total) is not int or total <= 0):
        raise ValueError("budget_total_bytes must be a positive integer")
    if external is not None and (type(external) is not int or external <= 0):
        raise ValueError("external_allowance_bytes must be a positive integer")
    if total is not None and external is not None and external >= total:
        raise ValueError("External allowance leaves no allocator capacity")
    if resolved and (total is None or external is None):
        raise ValueError("Resolve the total budget and measured external allowance first")
    return cfg


def write_config(path, cfg):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))


def configure_cache(cfg):
    root = (ROOT / cfg["cache_root"]).resolve()
    for key, child in (("HF_HOME", "huggingface"), ("PIP_CACHE_DIR", "pip"),
                       ("XDG_CACHE_HOME", "xdg"), ("HF_DATASETS_CACHE", "datasets")):
        target = root / child
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return root


def run_description(cfg, command, **extra):
    return {"schema_version": 1, "command": command, "config": copy.deepcopy(cfg),
            "config_fingerprint": fingerprint(cfg), "shape": {
                "sequence_length": cfg["data"]["sequence_length"],
                "microbatch": cfg["train"]["microbatch"], "accumulation": cfg["train"]["accumulation"]},
            "budget_total_bytes": cfg["train"]["budget_total_bytes"],
            "external_allowance_bytes": cfg["train"]["external_allowance_bytes"], **extra}
