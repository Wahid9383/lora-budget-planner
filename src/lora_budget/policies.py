"""Serializable block actions and an explicit eager policy runtime."""

import contextlib
import functools
import inspect
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from .offload import SavedTensorManager

RUNTIME_SOURCES = ("policies.py", "offload.py", "inventory.py", "train.py", "region_costs.py")


@dataclass(frozen=True)
class Plan:
    schema_version: int
    policy_id: str
    actions: tuple
    partition: str = "decoder_blocks"
    copy_mode: str = "blocking"
    minimum_offload_bytes: int = 256 * 1024

    def validate(self, blocks):
        if self.schema_version != 1 or self.partition != "decoder_blocks" or self.copy_mode != "blocking":
            raise ValueError("Unsupported policy schema, partition or copy backend")
        if len(self.actions) != blocks:
            raise ValueError("Policy must assign exactly one action to every decoder block")
        if any(action not in ("KEEP", "CHECKPOINT", "OFFLOAD") for action in self.actions):
            raise ValueError("Unsupported action; CHECKPOINT_OFFLOAD is not enabled")
        if type(self.minimum_offload_bytes) is not int or self.minimum_offload_bytes < 1:
            raise ValueError("Offload threshold must be positive")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, record, blocks):
        if set(record) != {"schema_version", "policy_id", "actions", "partition", "copy_mode", "minimum_offload_bytes"}:
            raise ValueError("Policy has missing or unknown fields")
        return cls(**{**record, "actions": tuple(record["actions"])}).validate(blocks)


def uniform_plan(policy, blocks, minimum_bytes=256 * 1024):
    choices = {"keep": ("KEEP",), "checkpoint": ("CHECKPOINT",), "offload": ("OFFLOAD",),
               "alternating": ("CHECKPOINT", "OFFLOAD"), "mixed": ("KEEP", "CHECKPOINT", "OFFLOAD")}
    if policy not in choices:
        raise ValueError(f"Unknown policy family: {policy}")
    sequence = choices[policy]
    return Plan(1, policy, tuple(sequence[i % len(sequence)] for i in range(blocks)),
                minimum_offload_bytes=minimum_bytes).validate(blocks)


def resolve_plan(cfg, policy="keep", plan_path=None, require_validation=True):
    from .config import ROOT
    from .data import local_inputs
    from .io import read_json

    local, _ = local_inputs(cfg)
    blocks = read_json(local / "config.json")["num_hidden_layers"]
    plan = Plan.from_dict(read_json(plan_path), blocks) if plan_path else uniform_plan(policy, blocks)
    if require_validation and any(action != "KEEP" for action in plan.actions):
        path = capability_path()
        if not path.exists():
            raise ValueError("Run GPU correctness validation before production use of these actions")
        capabilities = read_json(path)
        validate_capability(cfg, plan, capabilities)
    return plan


def capability_path():
    """Allow a serial experiment to use its own correctness record."""
    from .config import ROOT

    return Path(os.environ.get("LORA_BUDGET_CAPABILITIES", ROOT / "artifacts/capabilities.json"))


def validate_capability(cfg, plan, capabilities):
    from .config import ROOT
    from .io import file_sha256

    if capabilities.get("correctness_gate") != "passed" or capabilities["model"] != cfg["model"]:
        raise ValueError("These model/precision settings lack a passed correctness record")
    if cfg["data"]["sequence_length"] not in capabilities["tested_sequence_lengths"]:
        raise ValueError("Validate the new sequence length before using production memory policies")
    if any(cfg["train"][name] != value for name, value in capabilities["tested_layout"].items()):
        raise ValueError("Validate the new microbatch/accumulation layout before using memory policies")
    if not set(plan.actions).issubset(capabilities["enabled_actions"]):
        raise ValueError("The plan requests an action not enabled by the correctness checks")
    hashes = capabilities.get("runtime_source_sha256", {})
    if set(hashes) != set(RUNTIME_SOURCES) or any(file_sha256(ROOT / "src/lora_budget" / name) != hashes[name]
                                               for name in RUNTIME_SOURCES):
        raise ValueError("Policy runtime sources changed; rerun the correctness checks before production use")


class PolicyRuntime:
    def __init__(self, model, optimizer, plan, cfg):
        self.model, self.optimizer, self.plan = model, optimizer, plan
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.layers = base.model.layers
        plan.validate(len(self.layers))
        if getattr(model, "_lora_budget_runtime", None) is not None:
            raise RuntimeError("A policy runtime is already installed")
        model.gradient_checkpointing_disable()
        self.manager = SavedTensorManager(model, optimizer, cfg["train"]["pinned_pool_limit_bytes"],
            plan.minimum_offload_bytes, cfg["train"]["host_limit_bytes"])
        self.originals, self.replay_records = [], deque()
        self.replay_total_count, self.replay_total_seconds = 0, 0.0
        self.replay_examples = []
        self.original_calls = 0
        self.observer = None
        self.timing = None
        self.current_execution = "original"
        self.closed = False
        self.device_type = next(model.parameters()).device.type
        self.compatibility = "respect_saved_tensors_hooks" in inspect.signature(checkpoint).parameters
        for index, layer in enumerate(self.layers):
            original = layer.forward
            self.originals.append(original)
            action, region = plan.actions[index], f"block.{index}"
            layer.forward = self._wrap(original, action, region)
        model._lora_budget_runtime = self

    def _wrap(self, original, action, region):
        @functools.wraps(original)
        def forward(*args, **kwargs):
            self.original_calls += 1
            with self.manager.region(region, action):
                if action != "CHECKPOINT":
                    with self.timing.scope(region, "original") if self.timing else contextlib.nullcontext():
                        return original(*args, **kwargs)
                observer = self.observer
                parameters = {"use_reentrant": False, "preserve_rng_state": True,
                              "context_fn": lambda: (self.execution(region, False, observer),
                                                     self.execution(region, True, observer))}
                if self.compatibility:
                    parameters["respect_saved_tensors_hooks"] = False
                return checkpoint(original, *args, **parameters, **kwargs)
        return forward

    @contextlib.contextmanager
    def execution(self, region, replay, observer):
        prior = getattr(observer, "execution", "original") if observer else None
        prior_execution = self.current_execution
        self.current_execution = "replay" if replay else "original"
        if observer:
            observer.execution = "replay" if replay else "original"
        start = end = None
        if replay and self.device_type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        began = time.perf_counter()
        outcome = "completed"
        with self.timing.scope(region, self.current_execution) if self.timing else contextlib.nullcontext(), self.manager.region(region, "CHECKPOINT"), torch.profiler.record_function(
                "bfap/" + ("replay/" if replay else "checkpoint_forward/") + region):
            try:
                yield
            except BaseException as error:
                outcome = type(error).__name__
                raise
            finally:
                if end:
                    end.record()
                if replay:
                    self.replay_records.append({"region": region, "cpu_seconds": time.perf_counter() - began,
                                                "start": start, "end": end, "outcome": outcome})
                    self._drain_completed()
                    if len(self.replay_records) > 4096:
                        raise RuntimeError("Replay timing queue exceeded its bounded capacity")
                if observer:
                    observer.execution = prior
                self.current_execution = prior_execution

    @contextlib.contextmanager
    def capture(self, observer=None):
        previous = self.observer
        self.observer = observer
        # Plain KEEP and CHECKPOINT need no user saved-tensor hooks without an observer.
        # Mixed/offload modes and diagnostic mode have exactly one coordinated pair.
        hooks = self.manager.capture(observer) if observer is not None or "OFFLOAD" in self.plan.actions else contextlib.nullcontext()
        try:
            with hooks:
                yield
        finally:
            self.observer = previous
            self._drain_completed()

    def _drain_completed(self):
        while self.replay_records:
            row = self.replay_records[0]
            if row["end"] is not None and not row["end"].query():
                break
            row = self.replay_records.popleft()
            seconds = row["start"].elapsed_time(row["end"]) / 1000 if row["start"] else row["cpu_seconds"]
            self.replay_total_count += 1
            self.replay_total_seconds += seconds
            if len(self.replay_examples) < 32:
                self.replay_examples.append({"region": row["region"], "outcome": row["outcome"],
                    "seconds": seconds, "clock": "cuda_event" if row["start"] else "cpu_wall"})

    def summary(self):
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        self._drain_completed()
        return {"plan": self.plan.to_dict(), "original_block_calls": self.original_calls,
                "replay_count": self.replay_total_count, "replay_seconds": self.replay_total_seconds,
                "replay_ranges": self.replay_examples, "replay_examples_bounded_to": 32,
                "pending_replay_events": len(self.replay_records),
                "non_reentrant": True, "preserve_rng_state": True,
                "framework_gradient_checkpointing": self.model.is_gradient_checkpointing,
                "respect_saved_tensors_hooks": False if self.compatibility else "argument_unavailable",
                "combined_action_enabled": False, "saved_tensors": self.manager.summary()}

    def close(self):
        if self.closed:
            return
        if self.timing:
            self.timing.close()
        for layer, original in zip(self.layers, self.originals):
            layer.forward = original
        if getattr(self.model, "_lora_budget_runtime", None) is self:
            del self.model._lora_budget_runtime
        self.manager.close()
        self.closed = True
