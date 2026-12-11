"""Filtered blocking saved-activation copies and an exactly bounded owned pool."""

import contextlib
import time
import weakref
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from .inventory import tensor_metadata


def canonical_stride(shape):
    stride, result = 1, []
    for size in reversed(shape):
        result.append(stride)
        stride *= max(1, size)
    return tuple(reversed(result))


def eligibility(metadata, protected, minimum_bytes, marked_mutable=False):
    """Storage identity wins over requires_grad; only full canonical storage is copied."""
    if metadata["layout"] != "torch.strided":
        return False, "unsupported_layout"
    key = (metadata["device"], metadata["address"])
    if key in protected:
        return False, "persistent_storage"
    if not metadata["device"].startswith("cuda"):
        return False, "non_cuda"
    if marked_mutable or metadata.get("version", 0) != 0:
        return False, "mutation_sensitive"
    if metadata["storage_offset"] != 0 or metadata["storage_bytes"] != metadata["logical_bytes"]:
        return False, "partial_or_overlapping_storage"
    if tuple(metadata["stride"]) != canonical_stride(metadata["shape"]):
        return False, "unsupported_stride"
    if metadata["logical_bytes"] < minimum_bytes:
        return False, "below_threshold"
    return True, "eligible_full_contiguous_storage"


@dataclass
class PoolBuffer:
    tensor: torch.Tensor
    key: tuple
    size_bytes: int
    in_use: bool = True


class PinnedPool:
    """Own all cached buffers explicitly: both idle and active bytes count to the cap."""
    def __init__(self, limit_bytes, pin_memory=True):
        if limit_bytes <= 0:
            raise ValueError("Pinned pool limit must be positive")
        self.limit_bytes, self.pin_memory = limit_bytes, pin_memory
        self.buffers, self.free = {}, defaultdict(list)
        self.next_token = self.owned_bytes = self.active_bytes = 0
        self.peak_owned_bytes = self.peak_active_bytes = self.reuses = self.allocations = 0

    def acquire(self, shape, dtype):
        count = 1
        for size in shape:
            count *= size
        size_bytes = count * torch.empty((), dtype=dtype).element_size()
        key = (dtype, count)
        if self.free[key]:
            token = self.free[key].pop()
            buffer = self.buffers[token]
            buffer.in_use = True
            self.reuses += 1
        else:
            if self.owned_bytes + size_bytes > self.limit_bytes:
                return None
            tensor = torch.empty(count, dtype=dtype, device="cpu", pin_memory=self.pin_memory)
            self.next_token += 1
            token = self.next_token
            buffer = PoolBuffer(tensor, key, size_bytes)
            self.buffers[token] = buffer
            self.owned_bytes += size_bytes
            self.allocations += 1
            self.peak_owned_bytes = max(self.peak_owned_bytes, self.owned_bytes)
        self.active_bytes += buffer.size_bytes
        self.peak_active_bytes = max(self.peak_active_bytes, self.active_bytes)
        return token, buffer.tensor.view(shape)

    def release(self, token):
        buffer = self.buffers[token]
        if not buffer.in_use:
            raise RuntimeError("Pinned buffer released twice")
        buffer.in_use = False
        self.active_bytes -= buffer.size_bytes
        self.free[buffer.key].append(token)

    def summary(self):
        return {"owned_bytes": self.owned_bytes, "active_bytes": self.active_bytes,
                "peak_owned_bytes": self.peak_owned_bytes, "peak_active_bytes": self.peak_active_bytes,
                "limit_bytes": self.limit_bytes, "allocations": self.allocations, "reuses": self.reuses,
                "pinned": self.pin_memory,
                "scope": "Exact runtime-owned buffers, including idle buffers; host allocator caches/RSS are separate."}

    def close(self):
        if self.active_bytes:
            raise RuntimeError("Cannot close a pool with live saved payloads")
        self.buffers.clear()
        self.free.clear()
        self.owned_bytes = 0


class ActivationHandle:
    __slots__ = ("payload", "handle", "device", "shape", "dtype", "stride", "region", "offloaded",
                 "pool_token", "logical_bytes", "storage_address", "guards", "manager", "observer",
                 "observer_handle", "unpack_count", "__weakref__")

    def __init__(self, tensor, payload, manager, handle, region, offloaded, pool_token,
                 observer=None, observer_handle=None):
        self.payload, self.handle = payload, handle
        self.device, self.shape, self.dtype = tensor.device, tuple(tensor.shape), tensor.dtype
        self.stride = tuple(tensor.stride()) if tensor.layout == torch.strided else ()
        self.region, self.offloaded, self.pool_token = region, offloaded, pool_token
        self.logical_bytes = tensor.numel() * tensor.element_size()
        self.storage_address = tensor.untyped_storage().data_ptr() if tensor.layout == torch.strided else None
        sources = [tensor]
        if tensor._base is not None and tensor._base is not tensor:
            sources.append(tensor._base)
        self.guards = [(weakref.ref(source), source._version) for source in sources]
        self.manager = weakref.ref(manager)
        self.observer = weakref.ref(observer) if observer else None
        self.observer_handle, self.unpack_count = observer_handle, 0

    def __del__(self):
        manager = self.manager()
        if manager is not None:
            try:
                manager.release(self)
            except Exception as error:
                manager.cleanup_errors.append(str(error))


class SavedTensorManager:
    def __init__(self, model, optimizer, pool_limit_bytes, minimum_bytes=256 * 1024, host_limit_bytes=None):
        self.model, self.optimizer = model, optimizer
        self.pool = PinnedPool(pool_limit_bytes)
        self.minimum_bytes, self.host_limit_bytes = minimum_bytes, host_limit_bytes
        self.protected, self.marked_mutable = set(), set()
        self.region_stack, self.observer = [], None
        self.next_handle = self.live_handles = self.live_offloaded_handles = 0
        self.copy_counts, self.keep_reasons, self.selected_counts = Counter(), Counter(), Counter()
        self.transfer_events, self.cleanup_errors = [], []
        self.copy_events_dropped = 0
        self.payloads = weakref.WeakValueDictionary()
        self.closed = False
        self.capturing = False
        self.update_index = 0
        self.refresh_protected()

    def refresh_protected(self):
        tensors = list(self.model.parameters()) + list(self.model.buffers())
        tensors += [p.grad for p in self.model.parameters() if p.grad is not None]
        if self.optimizer is not None:
            tensors += [value for state in self.optimizer.state.values() for value in state.values()
                        if isinstance(value, torch.Tensor)]
        self.protected = {(str(t.device), t.untyped_storage().data_ptr()) for t in tensors if t.layout == torch.strided}

    def mark_mutation_sensitive(self, tensor):
        self.marked_mutable.add((str(tensor.device), tensor.untyped_storage().data_ptr()))

    @contextlib.contextmanager
    def region(self, name, action):
        self.region_stack.append((name, action))
        try:
            yield
        finally:
            self.region_stack.pop()

    def _copy_event(self, handle, region, direction, tensor, elapsed, observer, started_ns,
                    original_storage=None, original_device=None):
        size = tensor.numel() * tensor.element_size()
        self.copy_counts[direction + "_bytes"] += size
        self.copy_counts[direction + "_count"] += 1
        event = {"kind": "activation_offload", "handle": handle, "region": region,
                 "direction": direction, "bytes": size, "blocking_seconds": elapsed,
                 "copy_mode": "blocking", "status": "completed", "update": self.update_index,
                 "issue_monotonic_ns": started_ns, "complete_monotonic_ns": time.monotonic_ns(),
                 "interval_scope": "host_runtime_operation_including_H2D_allocation",
                 "dtype": str(tensor.dtype), "shape": list(tensor.shape), "payload_device": str(tensor.device),
                 "payload_storage_address": tensor.untyped_storage().data_ptr(),
                 "original_storage_address": original_storage,
                 "source_was_protected": (original_device, original_storage) in self.protected if direction == "D2H" else None}
        if len(self.transfer_events) < 200000:
            self.transfer_events.append(event)
        else:
            self.copy_events_dropped += 1
        if observer is not None:
            observer.transfer_events.append(event.copy())

    def pack(self, tensor):
        region, action = self.region_stack[-1] if self.region_stack else ("outside_blocks", "KEEP")
        metadata = tensor_metadata(tensor)
        metadata["version"] = tensor._version
        eligible, reason = eligibility(metadata, self.protected, self.minimum_bytes,
                                      (metadata["device"], metadata["address"]) in self.marked_mutable)
        eligible = eligible and action == "OFFLOAD"
        if action != "OFFLOAD":
            reason = "region_action_" + action.lower()
        acquired = None
        if eligible:
            if self.host_limit_bytes is not None:
                import psutil
                if psutil.Process().memory_info().rss + metadata["logical_bytes"] > self.host_limit_bytes:
                    eligible, reason = False, "host_rss_bound"
            if eligible:
                acquired = self.pool.acquire(tuple(tensor.shape), tensor.dtype)
                if acquired is None:
                    eligible, reason = False, "pinned_pool_bound"
        self.next_handle += 1
        handle_id = self.next_handle
        observer = self.observer
        if eligible:
            token, payload = acquired
            try:
                started_ns = time.monotonic_ns()
                started = time.perf_counter()
                with torch.profiler.record_function("bfap/activation_D2H"):
                    payload.copy_(tensor.detach(), non_blocking=False)
                self._copy_event(handle_id, region, "D2H", payload, time.perf_counter() - started, observer, started_ns,
                                 metadata["address"], metadata["device"])
            except Exception:
                self.pool.release(token)
                raise
        else:
            token, payload = None, tensor.detach()
            self.keep_reasons[reason] += 1
        observer_handle = observer.record_pack(tensor, offloaded=eligible, runtime_handle=handle_id) if observer else None
        handle = ActivationHandle(tensor, payload, self, handle_id, region, eligible, token, observer, observer_handle)
        self.live_handles += 1
        self.live_offloaded_handles += int(eligible)
        self.selected_counts["offloaded" if eligible else "kept"] += 1
        self.payloads[handle_id] = handle
        return handle

    def unpack(self, handle):
        for reference, version in handle.guards:
            source = reference()
            if source is not None and source._version != version:
                raise RuntimeError("Saved activation was mutated after packing; this case is unsupported")
        observer = handle.observer() if handle.observer else None
        if handle.offloaded:
            started_ns = time.monotonic_ns()
            started = time.perf_counter()
            restored = torch.empty(handle.shape, dtype=handle.dtype, device=handle.device)
            with torch.profiler.record_function("bfap/activation_H2D"):
                restored.copy_(handle.payload, non_blocking=False)
            self._copy_event(handle.handle, handle.region, "H2D", restored, time.perf_counter() - started, observer, started_ns)
        else:
            restored = handle.payload
        handle.unpack_count += 1
        if observer is not None and not observer.closed:
            observer.record_unpack(handle.observer_handle, restored, reloaded=handle.offloaded)
        return restored

    def release(self, handle):
        if handle.offloaded:
            self.pool.release(handle.pool_token)
            self.live_offloaded_handles -= 1
        self.live_handles -= 1
        observer = handle.observer() if handle.observer else None
        if observer is not None and not observer.closed:
            observer.record_release(handle.observer_handle, handle.logical_bytes,
                                    None if handle.offloaded else handle.payload)

    @contextlib.contextmanager
    def capture(self, observer=None):
        if self.closed:
            raise RuntimeError("Saved-tensor manager is closed")
        if self.capturing:
            raise RuntimeError("Nested user hook-manager capture is unsupported")
        self.capturing = True
        self.update_index += 1
        self.refresh_protected()
        previous = self.observer
        self.observer = observer
        active = observer.active if observer else None
        if observer:
            observer.active = True
            observer.annotate_owners()
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            try:
                yield
            finally:
                self.observer = previous
                self.capturing = False
                if observer:
                    observer.active = active

    def summary(self):
        return {"copy_mode": "blocking", "counts": dict(self.copy_counts),
                "selected": dict(self.selected_counts), "keep_reasons": dict(self.keep_reasons),
                "live_handles": self.live_handles, "live_offloaded_handles": self.live_offloaded_handles,
                "pinned_pool": self.pool.summary(), "cleanup_errors": self.cleanup_errors,
                "copy_events_logged": len(self.transfer_events), "minimum_offload_bytes": self.minimum_bytes,
                "copy_event_log_limit": 200000, "copy_events_dropped": self.copy_events_dropped,
                "gpu_savings_credit": "None inferred from payload bytes; use measured allocator residency.",
                "view_contract": "Canonical contiguous full-storage views with zero offset; partial/noncanonical views stay resident.",
                "mutation_contract": "Fixed functional model regions, explicit mutation exclusions and weak source-version guards; arbitrary mutable graphs unsupported."}

    def close(self):
        if self.live_handles:
            raise RuntimeError(f"Cannot close with {self.live_handles} live saved handles")
        self.pool.close()
        self.closed = True
        self.model = self.optimizer = self.observer = None
