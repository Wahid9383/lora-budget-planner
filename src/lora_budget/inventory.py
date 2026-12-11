"""One saved-tensor hook manager, bounded metadata logs and allocator snapshots."""

import contextlib
import gzip
import json
import pickle
import sys
import time
import weakref
from collections import Counter
from pathlib import Path

import torch

from .io import write_json
from .memory import allocator_metrics
from .trace import AllocationHistory, encode_metadata


def tensor_metadata(tensor):
    if tensor.layout != torch.strided:
        return {"device": str(tensor.device), "address": None, "storage_bytes": 0,
                "logical_bytes": tensor.numel() * tensor.element_size(), "dtype": str(tensor.dtype),
                "shape": list(tensor.shape), "stride": [], "storage_offset": 0,
                "requires_grad": tensor.requires_grad, "layout": str(tensor.layout),
                "storage_identity_supported": False}
    storage = tensor.untyped_storage()
    return {"device": str(tensor.device), "address": storage.data_ptr(),
            "storage_bytes": storage.nbytes(), "logical_bytes": tensor.numel() * tensor.element_size(),
            "dtype": str(tensor.dtype), "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset(), "requires_grad": tensor.requires_grad,
            "layout": str(tensor.layout)}


def storage_inventory(model, optimizer=None):
    """Enumerate actual persistent/gradient storage once; return only metadata."""
    seen, result = set(), []
    def add(tensor, category, name):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
            return
        metadata = tensor_metadata(tensor)
        key = (metadata["device"], metadata["address"])
        if key not in seen:
            seen.add(key)
            result.append({**metadata, "category": category, "name": name})
    if model is not None:
        for name, parameter in model.named_parameters():
            add(parameter, "adapters" if parameter.requires_grad else "frozen_weights", name)
        for name, buffer in model.named_buffers():
            add(buffer, "frozen_weights", "buffer:" + name)
        for name, parameter in model.named_parameters():
            add(parameter.grad, "adapter_gradients", name + ".grad")
    if optimizer is not None:
        for index, state in enumerate(optimizer.state.values()):
            for name, tensor in state.items():
                add(tensor, "optimizer_state", f"optimizer.{index}.{name}")
    return result


class SavedPayload:
    """Autograd owns the KEEP representation. The log owns no payload or tensor."""
    __slots__ = ("tensor", "handle", "recorder", "__weakref__")

    def __init__(self, tensor, handle, recorder):
        self.tensor = tensor.detach()  # No grad_fn cycle; preserve storage/strides.
        self.handle, self.recorder = handle, weakref.ref(recorder)

    def __del__(self):
        recorder = self.recorder()
        if recorder is not None and not recorder.closed:
            try:
                recorder.release(self.handle, self.tensor)
            except Exception as error:
                recorder.cleanup_errors.append(str(error))


class InventoryRecorder:
    def __init__(self, output, history=True, max_events=500000, device="cuda", retain_traces=True):
        self.output, self.history, self.max_events, self.device = Path(output), history, max_events, device
        self.retain_traces = retain_traces
        self.output.mkdir(parents=True, exist_ok=True)
        self.active, self.recording, self.closed = False, False, False
        self.model = self.optimizer = None
        self.stack, self.module_scopes, self.hooks = [], {}, []
        self.update_index = self.microstep = 0
        self.handle_counter = self.point_counter = 0
        self.tensor_events, self.transfer_events, self.region_events = [], [], []
        self.sites, self.site_ids, self.points = [], {}, []
        self.live_handles, self.live_logical_bytes, self.unpacks = 0, 0, 0
        self.cleanup_errors, self.window_results = [], []
        self.window_name, self.initial_segments, self.snapshots = None, [], []
        self.best_snapshot = None
        self.anchor = None
        self.persistent = {}
        self.owner_annotations = set()
        self.execution = "original"

    @property
    def phase(self):
        return next((name for name in self.stack if name in
                     ("forward", "loss", "backward", "optimizer", "zero_grad", "input_h2d")), "setup")

    def _metadata(self):
        return encode_metadata(kind="scope", region=self.stack[-1] if self.stack else "outside",
                               phase=self.phase, update=self.update_index, microstep=self.microstep)

    @contextlib.contextmanager
    def scope(self, name):
        if not self.active:
            yield
            return
        self.stack.append(name)
        if self.recording:
            torch.cuda.memory._set_memory_metadata(self._metadata())
        started = time.monotonic_ns()
        with torch.profiler.record_function("bfap/" + name):
            try:
                yield
            finally:
                self.region_events.append({"name": name, "phase": self.phase, "update": self.update_index,
                                           "microstep": self.microstep, "start_monotonic_ns": started,
                                           "end_monotonic_ns": time.monotonic_ns(), "execution": self.execution})
                self.stack.pop()
                if self.recording:
                    torch.cuda.memory._set_memory_metadata(self._metadata())

    def attach(self, model, optimizer):
        self.model, self.optimizer = model, optimizer
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        decoder = base.model
        regions = [("embedding", decoder.embed_tokens), ("final_norm", decoder.norm), ("lm_head", base.lm_head)]
        for index, layer in enumerate(decoder.layers):
            regions.extend([(f"block.{index}", layer), (f"attention.{index}", layer.self_attn),
                            (f"mlp.{index}", layer.mlp)])
        for name, module in regions:
            def before(module, args, name=name):
                if self.active:
                    context = self.scope(name)
                    context.__enter__()
                    self.module_scopes.setdefault(id(module), []).append(context)
            def after(module, args, output, name=name):
                if self.active and output is not None:
                    tensors = [output] if isinstance(output, torch.Tensor) else output if isinstance(output, (tuple, list)) else []
                    shapes = [tensor_metadata(t) for t in tensors if isinstance(t, torch.Tensor)]
                    self.region_events.append({"name": name, "event": "output", "update": self.update_index,
                                               "microstep": self.microstep, "tensors": shapes})
                    if name == "lm_head":
                        self.point("after_lm_head")
                contexts = self.module_scopes.get(id(module), [])
                if contexts:
                    contexts.pop().__exit__(None, None, None)
            self.hooks.append(module.register_forward_pre_hook(before))
            self.hooks.append(module.register_forward_hook(after, always_call=True))
        self.annotate_owners()

    def annotate_owners(self):
        if not self.active:
            return
        # Keep no tensors from this enumeration in the recorder.
        def annotate(tensor, category, name):
            if tensor is None or not isinstance(tensor, torch.Tensor):
                return
            metadata = tensor_metadata(tensor)
            key = (metadata["device"], metadata["address"])
            if category in ("frozen_weights", "adapters", "optimizer_state"):
                self.persistent[key] = category
            token = (*key, category)
            if self.recording and tensor.is_cuda and (category == "adapter_gradients" or token not in self.owner_annotations):
                torch.cuda.memory._annotate_tensor(tensor, encode_metadata(kind="owner", category=category,
                    name=name, storage_bytes=metadata["storage_bytes"]))
                self.owner_annotations.add(token)
        if self.model is not None:
            for name, p in self.model.named_parameters():
                annotate(p, "adapters" if p.requires_grad else "frozen_weights", name)
                annotate(p.grad, "adapter_gradients", name + ".grad")
            for name, buffer in self.model.named_buffers():
                annotate(buffer, "frozen_weights", "buffer:" + name)
        if self.optimizer is not None:
            for index, state in enumerate(self.optimizer.state.values()):
                for name, tensor in state.items():
                    annotate(tensor, "optimizer_state", f"optimizer.{index}.{name}")

    def _site(self):
        frames = []
        frame = sys._getframe(2)
        for _ in range(8):
            if frame is None:
                break
            frames.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
            frame = frame.f_back
        del frame
        key = tuple(frames)
        if key not in self.site_ids:
            self.site_ids[key] = len(self.sites)
            self.sites.append(frames)
        return self.site_ids[key]

    def record_pack(self, tensor, offloaded=False, runtime_handle=None):
        self.handle_counter += 1
        handle = self.handle_counter
        metadata = tensor_metadata(tensor)
        category = self.persistent.get((metadata["device"], metadata["address"]), "activation_or_working_tensor")
        event = {"event": "pack", "handle": handle, "runtime_handle": runtime_handle, **metadata, "source_category": category,
                 "region": self.stack[-1] if self.stack else "outside", "phase": self.phase,
                 "update": self.update_index, "microstep": self.microstep, "site_id": self._site(),
                 "saved_representation": "cpu" if offloaded else "device"}
        self.tensor_events.append(event)
        if self.recording and tensor.is_cuda and tensor.layout == torch.strided:
            torch.cuda.memory._annotate_tensor(tensor, encode_metadata(kind="save", handle=handle,
                 logical_bytes=metadata["logical_bytes"], storage_bytes=metadata["storage_bytes"],
                 region=event["region"], source_category=category, offloaded=offloaded,
                 runtime_handle=runtime_handle))
        self.live_handles += 1
        self.live_logical_bytes += metadata["logical_bytes"]
        if self.phase == "loss":
            self.point("loss_saved_tensor", allow_snapshot=True)
        return handle

    def pack(self, tensor):
        return SavedPayload(tensor, self.record_pack(tensor), self)

    def unpack(self, payload):
        self.record_unpack(payload.handle, payload.tensor)
        return payload.tensor

    def record_unpack(self, handle, tensor, reloaded=False):
        self.unpacks += 1
        self.tensor_events.append({"event": "unpack", "handle": handle, "reloaded": reloaded,
            "region": self.stack[-1] if self.stack else "outside", "phase": self.phase,
            "update": self.update_index, "microstep": self.microstep})
        if self.recording and tensor.is_cuda and tensor.layout == torch.strided:
            if reloaded:
                torch.cuda.memory._annotate_tensor(tensor, encode_metadata(kind="owner",
                    category="temporary_and_staging_allocations", name=f"activation_reload.{handle}",
                    storage_bytes=tensor.untyped_storage().nbytes()))
            torch.cuda.memory._annotate_tensor(tensor, encode_metadata(kind="unpack", handle=handle))

    def release(self, handle, tensor):
        self.record_release(handle, tensor.numel() * tensor.element_size(), tensor)

    def record_release(self, handle, logical_bytes, tensor=None):
        self.live_handles -= 1
        self.live_logical_bytes -= logical_bytes
        self.tensor_events.append({"event": "release", "handle": handle, "update": self.update_index,
                                   "meaning": "logical_saved_payload_release_not_allocator_free"})
        if self.recording:
            target = self.anchor if tensor is None else tensor
            if target.is_cuda and target.layout == torch.strided:
                torch.cuda.memory._annotate_tensor(target, encode_metadata(kind="release", handle=handle))

    @contextlib.contextmanager
    def observe(self):
        previous = self.active
        self.active = True
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            try:
                yield
            finally:
                self.active = previous

    def input_transfer(self, tensor, name, device):
        if self.active and tensor.device.type == "cpu" and device == "cuda":
            self.transfer_events.append({"kind": "input_batch", "direction": "H2D", "tensor": name,
                "bytes": tensor.numel() * tensor.element_size(), "update": self.update_index,
                "microstep": self.microstep, "issue_monotonic_ns": time.monotonic_ns()})

    def point(self, name, allow_snapshot=False):
        if not self.active:
            return
        self.annotate_owners() if name in ("after_backward", "after_optimizer", "after_gpu_placement") else None
        self.point_counter += 1
        point = {"point_id": self.point_counter, "name": name, "update": self.update_index,
                 "microstep": self.microstep, "phase": self.phase, "window": self.window_name,
                 "monotonic_ns": time.monotonic_ns(), "live_saved_handles": self.live_handles,
                 "logical_saved_tensor_bytes": self.live_logical_bytes}
        if self.device == "cuda":
            point.update(allocator_metrics())
        point["storage_owners"] = storage_inventory(self.model, self.optimizer) if name in (
            "before_model_load", "after_base_cpu_load", "after_adapter_cpu_injection", "after_gpu_placement",
            "after_optimizer", "after_zero_grad") else []
        self.points.append(point)
        if not self.recording:
            return
        torch.cuda.memory._annotate_tensor(self.anchor, encode_metadata(kind="point", point_id=point["point_id"]))
        keep_phase = name in ("before_model_load", "after_gpu_placement", "after_optimizer", "after_zero_grad")
        new_peak = self.best_snapshot is None or point["allocated_bytes"] > self.best_snapshot["point"]["allocated_bytes"]
        if keep_phase or (new_peak and (allow_snapshot or name in ("after_forward", "after_loss", "after_backward", "after_lm_head"))):
            snapshot = torch.cuda.memory._snapshot()
            capture = {"point": point, "segments": snapshot["segments"]}
            if keep_phase:
                self.snapshots.append(capture)
            if new_peak:
                self.best_snapshot = capture
            del snapshot

    def begin_window(self, name):
        self.window_name, self.active = name, True
        self.owner_annotations.clear()
        self.snapshots, self.best_snapshot = [], None
        if not self.history:
            return
        self.initial_segments = torch.cuda.memory._snapshot()["segments"]
        torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python",
            max_entries=self.max_events, clear_history=True)
        self.recording = True
        if self.anchor is None:
            self.anchor = torch.empty(1, dtype=torch.uint8, device="cuda")
        torch.cuda.memory._annotate_tensor(self.anchor, encode_metadata(kind="owner",
            category="temporary_and_staging_allocations", name="inventory_marker", storage_bytes=1))
        self.annotate_owners()
        torch.cuda.memory._set_memory_metadata(self._metadata())

    def end_window(self):
        if not self.recording:
            self.active = False
            return
        snapshot = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        torch.cuda.memory._set_memory_metadata("")
        self.recording = False
        events = snapshot["device_traces"][0]
        if len(events) >= self.max_events:
            raise RuntimeError("Allocator history reached its cap; reject incomplete lifetime reconstruction")
        captures = list(self.snapshots)
        if self.best_snapshot is not None and not any(c["point"]["point_id"] == self.best_snapshot["point"]["point_id"] for c in captures):
            captures.append(self.best_snapshot)
        history = AllocationHistory(self.window_name, self.initial_segments, events)
        classified = [history.classify_snapshot(c["point"], c["segments"]) for c in captures]
        result = {"name": self.window_name, "event_count": len(events), "max_entries": self.max_events,
                  "history_errors": history.errors, "common_points": classified,
                  "allocation_generations": len(history.allocations), "saved_handles": len(history.handles),
                  "reused_addresses": sum(len(rows) > 1 for rows in history.by_address.values()),
                  "all_common_event_checks_pass": all(all(c["checks"].values()) for c in classified),
                  "requested_peak": history.requested_peak(),
                  "peak_common_point": max(classified, key=lambda c: c["snapshot_allocated_bytes"]) if classified else None}
        if self.retain_traces:
            with gzip.open(self.output / f"{self.window_name}_memory_snapshot.pickle.gz", "wb", compresslevel=1) as stream:
                pickle.dump({**snapshot, "bfap_initial_segments": self.initial_segments,
                             "bfap_common_snapshots": captures}, stream, protocol=pickle.HIGHEST_PROTOCOL)
            for filename, rows in (("allocation_lifetimes", history.allocations), ("requested_timeline", history.timeline)):
                with gzip.open(self.output / f"{self.window_name}_{filename}.jsonl.gz", "wt", compresslevel=1) as stream:
                    for row in rows:
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        write_json(self.output / f"{self.window_name}_attribution.json", result)
        self.window_results.append(result)
        self.initial_segments, self.snapshots, self.best_snapshot = [], [], None
        self.active = False

    def close(self):
        if self.recording:
            self.end_window()
        self.active = False
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        for contexts in self.module_scopes.values():
            while contexts:
                contexts.pop().__exit__(None, None, None)
        self.closed = True
        self.model = self.optimizer = self.anchor = None
        for filename, rows in (("tensor_events.jsonl", self.tensor_events), ("transfer_events.jsonl", self.transfer_events),
                               ("region_events.jsonl", self.region_events)):
            if not self.retain_traces and filename != "transfer_events.jsonl":
                continue
            with (self.output / filename).open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        write_json(self.output / "save_sites.json", self.sites)
        write_json(self.output / "common_time_points.json", self.points)

    def summary(self):
        transfers = Counter()
        offload_transfers = Counter({"D2H_bytes": 0, "H2D_bytes": 0, "D2H_count": 0, "H2D_count": 0})
        for event in self.transfer_events:
            selected = offload_transfers if event["kind"] == "activation_offload" else transfers
            selected[event["direction"] + "_bytes"] += event["bytes"]
            selected[event["direction"] + "_count"] += 1
        return {"windows": self.window_results, "saved_tensor_pack_count": self.handle_counter,
                "full_traces_retained": self.retain_traces,
                "saved_tensor_unpack_count": self.unpacks, "live_saved_handles_at_end": self.live_handles,
                "live_logical_saved_bytes_at_end": self.live_logical_bytes, "cleanup_errors": self.cleanup_errors,
                "input_transfers": dict(transfers), "activation_offload_transfers": dict(offload_transfers),
                "replay_seconds": 0.0, "replay_execution_count": 0,
                "live_storage_authority": "allocator allocations/free_requested/free_completed, not payload release or weak references",
                "trace_size_bytes": sum(p.stat().st_size for p in self.output.iterdir() if p.is_file())}
