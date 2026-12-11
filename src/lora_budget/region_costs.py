"""Bounded scalar-only region timing, separate from allocator diagnostics."""

import contextlib
import time
from collections import defaultdict, deque

import torch

from .io import fingerprint


def shape_signature(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "stride": list(value.stride()),
                "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, (tuple, list)):
        return [shape_signature(item) for item in value]
    if isinstance(value, dict):
        return {str(key): shape_signature(item) for key, item in value.items()}
    return type(value).__name__


class RegionTimer:
    """CUDA events contain elapsed stream ranges, not kernel-only FLOPs or time."""
    def __init__(self, runtime, pending_limit=4096, sample_limit=100000):
        if runtime.timing is not None:
            raise RuntimeError("A region timer is already installed")
        self.runtime, self.device = runtime, runtime.device_type
        self.pending_limit, self.sample_limit = pending_limit, sample_limit
        self.pending, self.samples, self.hooks = deque(), [], []
        self.open_modules = defaultdict(list)
        self.signatures = defaultdict(dict)
        self.update_index, self.warmup = 0, True
        self.closed = False
        base = runtime.model.get_base_model() if hasattr(runtime.model, "get_base_model") else runtime.model
        regions = [("embedding", base.model.embed_tokens), ("final_norm", base.model.norm), ("lm_head", base.lm_head)]
        for index, layer in enumerate(runtime.layers):
            regions.extend([(f"attention.{index}", layer.self_attn), (f"mlp.{index}", layer.mlp)])
        for name, module in regions:
            def before(module, args, name=name):
                self.open_modules[name].append(self._begin(name, self.runtime.current_execution))
            def after(module, args, output, name=name):
                if self.open_modules[name]:
                    row = self.open_modules[name].pop()
                    if output is not None:
                        signature = {"inputs": shape_signature(args), "outputs": shape_signature(output)}
                        self.signatures[name + "/" + row["execution"]][fingerprint(signature)] = signature
                    self._end(row, "completed" if output is not None else "partial_or_exception")
            self.hooks.append(module.register_forward_pre_hook(before))
            self.hooks.append(module.register_forward_hook(after, always_call=True))
        runtime.timing = self

    def start_update(self, index, warmup):
        if any(self.open_modules.values()):
            raise RuntimeError("A module timing scope crossed an optimizer update")
        self.update_index, self.warmup = index, warmup
        self.drain()

    def _begin(self, name, execution):
        row = {"region": name, "execution": execution, "update": self.update_index,
               "warmup": self.warmup, "issue_monotonic_ns": time.monotonic_ns()}
        row["start"] = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
        if row["start"] is not None:
            row["start"].record()
        return row

    def _end(self, row, outcome):
        row["cpu_seconds"] = (time.monotonic_ns() - row["issue_monotonic_ns"]) / 1e9
        row["end"] = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
        if row["end"] is not None:
            row["end"].record()
        row["outcome"] = outcome
        self.pending.append(row)
        self.drain()
        if len(self.pending) > self.pending_limit:
            raise RuntimeError("Region timing exceeded its pending-event bound")

    @contextlib.contextmanager
    def scope(self, name, execution):
        row, outcome = self._begin(name, execution), "completed"
        try:
            yield
        except BaseException as error:
            outcome = type(error).__name__
            raise
        finally:
            self._end(row, outcome)

    def drain(self):
        while self.pending:
            row = self.pending[0]
            if row["end"] is not None and not row["end"].query():
                break
            row = self.pending.popleft()
            start, end = row.pop("start"), row.pop("end")
            row["seconds"] = start.elapsed_time(end) / 1000 if start is not None else row["cpu_seconds"]
            row["clock"] = "cuda_event_stream_range" if start is not None else "cpu_wall"
            if len(self.samples) >= self.sample_limit:
                raise RuntimeError("Region timing exceeded its scalar-sample bound")
            self.samples.append(row)

    def summary(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.drain()
        return {"samples": len(self.samples), "pending_events": len(self.pending),
                "open_module_scopes": sum(map(len, self.open_modules.values())),
                "sample_limit": self.sample_limit, "pending_event_limit": self.pending_limit,
                "shape_signatures": {name: list(values.values()) for name, values in self.signatures.items()},
                "range_contract": "Inclusive stream ranges; nested block/attention/MLP ranges must not be summed together.",
                "replay_contract": "Actual executed replay, including non-reentrant early-stop partial ranges.",
                "saved_tensor_hooks_installed_by_timer": False}

    def close(self):
        if self.closed:
            return
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        if self.runtime.timing is self:
            self.runtime.timing = None
        self.summary()
        self.closed = True
