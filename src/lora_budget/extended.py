"""Finer, grouped, combined and asynchronous activation actions.

The primary study uses the decoder-block runtime in ``policies.py``. This module
adds the remaining actions behind the same training step:

KEEP           ordinary autograd retention
BLOCK          checkpoint the whole decoder block with torch.utils.checkpoint
REPLAY         the same decision with a direct replay function (no per-tensor hooks)
ATTN, MLP      checkpoint only that half of the block
CORE           checkpoint only the attention product (scores, softmax, weighting)
OFFLOAD        copy eligible saved activations to pinned host memory
CORE_OFFLOAD   CORE, plus OFFLOAD for what the rest of the block saves
BLOCK_OFFLOAD  REPLAY, with the block input kept in host memory

``segments`` checkpoints runs of consecutive blocks as one unit. Copies are
blocking, or asynchronous on dedicated streams with optional prefetch. Saved
tensor hooks are active only inside blocks that offload.
"""

import contextlib
import weakref
from collections import Counter, deque
from dataclasses import asdict, dataclass

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.checkpoint import checkpoint

from .inventory import tensor_metadata
from .offload import PinnedPool, eligibility

ACTIONS = ("KEEP", "BLOCK", "REPLAY", "ATTN", "MLP", "CORE", "OFFLOAD", "CORE_OFFLOAD", "BLOCK_OFFLOAD")
COPYING = ("OFFLOAD", "CORE_OFFLOAD", "BLOCK_OFFLOAD")
INFLIGHT_LIMIT_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class ExtendedPlan:
    actions: tuple
    segments: tuple = ()
    copy_mode: str = "async"
    lookahead: int = 1
    minimum_offload_bytes: int = 256 * 1024

    def __post_init__(self):
        object.__setattr__(self, "actions", tuple(self.actions))
        object.__setattr__(self, "segments", tuple(tuple(s) for s in self.segments))
        if any(a not in ACTIONS for a in self.actions):
            raise ValueError("Unknown action")
        if self.copy_mode not in ("blocking", "async") or self.lookahead not in (0, 1, 2):
            raise ValueError("Unsupported copy mode or lookahead")
        if self.copy_mode == "blocking" and self.lookahead:
            raise ValueError("Prefetch requires asynchronous copies")
        used = set()
        for start, length in self.segments:
            blocks = set(range(start, start + length))
            if length < 2 or start < 0 or max(blocks) >= len(self.actions) or used & blocks:
                raise ValueError("Segments must be disjoint runs of at least two blocks")
            if any(self.actions[i] != "KEEP" for i in blocks):
                raise ValueError("Blocks inside a segment cannot carry another action")
            used |= blocks

    def to_dict(self):
        return asdict(self)


class Payload:
    """One offloaded storage, possibly shared by several saved references."""
    __slots__ = ("manager", "token", "host", "shape", "dtype", "device", "stored", "restored", "ready",
                 "bytes", "__weakref__")

    def __init__(self, manager, tensor, token, host):
        self.manager, self.token, self.host = manager, token, host
        self.shape, self.dtype, self.device = tuple(tensor.shape), tensor.dtype, tensor.device
        self.bytes = tensor.numel() * tensor.element_size()
        self.stored = self.restored = self.ready = None

    def __del__(self):
        self.manager.release(self)


class CopyManager:
    def __init__(self, model, plan, pool_limit):
        self.plan, self.asynchronous = plan, plan.copy_mode == "async"
        self.pool = PinnedPool(pool_limit)
        tensors = [*model.parameters(), *model.buffers()]
        self.protected = {(str(t.device), t.untyped_storage().data_ptr()) for t in tensors}
        self.main = torch.cuda.current_stream()
        self.out, self.back = (torch.cuda.Stream(), torch.cuda.Stream()) if self.asynchronous else (None, None)
        self.inflight, self.inflight_bytes = deque(), 0
        self.last_read = {}          # pool token -> event of the last H2D read from that buffer
        self.blocks = {}             # block -> weak references to its payloads, in pack order
        self.aliases = {}
        self.counts, self.kept = Counter(), Counter()
        self.block = None
        self.live = 0

    # ---- device to host -------------------------------------------------
    def store(self, tensor):
        acquired = self.pool.acquire(tuple(tensor.shape), tensor.dtype)
        if acquired is None:
            return None
        token, host = acquired
        payload = Payload(self, tensor, token, host)
        self.live += 1
        source = tensor.detach()
        if self.asynchronous:
            self.out.wait_stream(self.main)
            previous = self.last_read.pop(token, None)
            if previous is not None:
                self.out.wait_event(previous)
            with torch.cuda.stream(self.out):
                host.copy_(source, non_blocking=True)
                payload.stored = self.out.record_event()
            # The source stays referenced until the copy has really finished.
            self.inflight.append((payload.stored, source, payload.bytes))
            self.inflight_bytes += payload.bytes
            self.drain(INFLIGHT_LIMIT_BYTES)
        else:
            host.copy_(source, non_blocking=False)
        self.counts["D2H_bytes"] += payload.bytes
        self.counts["D2H_count"] += 1
        self.blocks.setdefault(self.block, []).append(weakref.ref(payload))
        return payload

    def drain(self, limit=None):
        while self.inflight:
            event, _, size = self.inflight[0]
            if not event.query():
                if limit is None or self.inflight_bytes <= limit or len(self.inflight) == 1:
                    return
                event.synchronize()
            self.inflight.popleft()
            self.inflight_bytes -= size

    # ---- host to device -------------------------------------------------
    def _issue(self, payload):
        restored = torch.empty(payload.shape, dtype=payload.dtype, device=payload.device)
        if self.asynchronous:
            # The destination may reuse memory still needed by queued compute work.
            self.back.wait_stream(self.main)
            self.back.wait_event(payload.stored)
            with torch.cuda.stream(self.back):
                restored.copy_(payload.host, non_blocking=True)
                payload.ready = self.back.record_event()
            self.last_read[payload.token] = payload.ready
        else:
            restored.copy_(payload.host, non_blocking=False)
        self.counts["H2D_bytes"] += payload.bytes
        self.counts["H2D_count"] += 1
        return restored

    def load(self, payload):
        self.drain()
        restored = payload.restored
        if isinstance(restored, weakref.ref):
            restored = restored()
        if restored is None:
            restored = self._issue(payload)
            self.counts["demand_loads"] += 1
        if self.asynchronous:
            self.main.wait_event(payload.ready)
        payload.restored = weakref.ref(restored)
        return restored

    def prefetch(self, block):
        """Called when the backward pass reaches the output of ``block``."""
        self.drain()
        for target in range(block - 1, block - 1 - self.plan.lookahead, -1):
            for reference in reversed(self.blocks.get(target, ())):
                payload = reference()
                if payload is not None and payload.restored is None:
                    payload.restored = self._issue(payload)
                    self.counts["prefetched_loads"] += 1

    def release(self, payload):
        if isinstance(payload.restored, torch.Tensor) and payload.ready is not None:
            payload.ready.synchronize()      # prefetched but never consumed
        self.pool.release(payload.token)
        self.live -= 1

    # ---- saved-tensor hooks ---------------------------------------------
    def pack(self, tensor):
        metadata = tensor_metadata(tensor)
        metadata["version"] = tensor._version
        eligible, reason = eligibility(metadata, self.protected, self.plan.minimum_offload_bytes)
        if eligible:
            key = metadata["address"]
            known = self.aliases.get(key)
            if known is not None and not known[0].expired():
                payload = known[1]()
                if payload is not None and payload.shape == tuple(tensor.shape) and payload.dtype == tensor.dtype:
                    self.counts["shared_references"] += 1
                    return payload
            payload = self.store(tensor)
            if payload is not None:
                self.aliases[key] = (StorageWeakRef(tensor.untyped_storage()), weakref.ref(payload))
                return payload
            reason = "pinned_pool_bound"
        self.kept[reason] += 1
        return tensor.detach()

    def unpack(self, saved):
        return self.load(saved) if isinstance(saved, Payload) else saved

    @contextlib.contextmanager
    def region(self, block):
        self.begin(block)
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            yield
        self.aliases.clear()

    def begin(self, block):
        self.block = block
        self.blocks[block] = []

    def close(self):
        while self.inflight:
            self.inflight.popleft()[0].synchronize()
        self.inflight_bytes = 0
        torch.cuda.synchronize()
        if self.live:
            raise RuntimeError("Offloaded payloads are still alive")


class BlockReplay(torch.autograd.Function):
    """Replay a block in backward; a copy manager may hold its input in host memory."""
    @staticmethod
    def forward(ctx, anchor, hidden, run, manager, block):
        ctx.payload = None
        if manager is not None:
            manager.begin(block)
            ctx.payload = manager.store(hidden)
        ctx.hidden = hidden.detach() if ctx.payload is None else None
        ctx.run, ctx.manager, ctx.needs_input = run, manager, hidden.requires_grad
        ctx.autocast = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
        return run(hidden)

    @staticmethod
    def backward(ctx, gradient):
        source = ctx.hidden if ctx.payload is None else ctx.manager.load(ctx.payload)
        hidden = source.detach().requires_grad_(ctx.needs_input)
        enabled, dtype = ctx.autocast
        with torch.enable_grad(), torch.autocast("cuda", enabled=enabled, dtype=dtype):
            output = ctx.run(hidden)
        torch.autograd.backward(output, gradient)
        ctx.payload = ctx.hidden = None
        return None, hidden.grad, None, None, None


def _checkpoint(function, *args, **kwargs):
    return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)


class ExtendedRuntime:
    def __init__(self, model, plan, cfg):
        import transformers.models.llama.modeling_llama as llama

        self.model, self.plan, self.llama = model, plan, llama
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.layers = base.model.layers
        if len(plan.actions) != len(self.layers):
            raise ValueError("One action per decoder block is required")
        if model.config._attn_implementation != "eager":
            raise ValueError("The attention-core action is defined for eager attention")
        model.gradient_checkpointing_disable()
        self.manager = (CopyManager(model, plan, cfg["train"]["pinned_pool_limit_bytes"])
                        if set(plan.actions) & set(COPYING) else None)
        self.anchor = torch.ones(1, device=next(model.parameters()).device, requires_grad=True)
        self.restore = []
        core = {i for i, a in enumerate(plan.actions) if a in ("CORE", "CORE_OFFLOAD")}
        if core:
            attention = llama.eager_attention_forward

            def routed(module, *args, **kwargs):
                if module.layer_idx in core and torch.is_grad_enabled():
                    return _checkpoint(attention, module, *args, **kwargs)
                return attention(module, *args, **kwargs)
            llama.eager_attention_forward = routed
            self.restore.append(lambda: setattr(llama, "eager_attention_forward", attention))
        for index, action in enumerate(plan.actions):
            layer = self.layers[index]
            if action in ("ATTN", "MLP"):
                target = layer.self_attn if action == "ATTN" else layer.mlp
                self._replace(target, self._checkpointed(target.forward))
            elif action == "BLOCK":
                self._replace(layer, self._checkpointed(layer.forward))
            elif action in ("OFFLOAD", "CORE_OFFLOAD"):
                self._replace(layer, self._offloaded(layer.forward, index))
            elif action in ("REPLAY", "BLOCK_OFFLOAD"):
                manager = self.manager if action == "BLOCK_OFFLOAD" else None
                self._replace(layer, self._replayed(layer.forward, index, manager))
        for start, length in plan.segments:
            members = [self.layers[i].forward for i in range(start, start + length)]
            self._replace(self.layers[start], self._segment(members))
            for i in range(start + 1, start + length):
                self._replace(self.layers[i], lambda hidden, *args, **kwargs: hidden)
        if self.manager and plan.lookahead:
            for index, layer in enumerate(self.layers):
                self._replace(layer, self._announced(layer.forward, index))

    def _replace(self, module, forward):
        previous = module.forward
        self.restore.append(lambda: setattr(module, "forward", previous))
        module.forward = forward

    def _checkpointed(self, original):
        return lambda *args, **kwargs: _checkpoint(original, *args, **kwargs)

    def _segment(self, members):
        def run(hidden, *args, **kwargs):
            for member in members:
                hidden = member(hidden, *args, **kwargs)
            return hidden
        return lambda hidden, *args, **kwargs: _checkpoint(run, hidden, *args, **kwargs)

    def _offloaded(self, original, index):
        def forward(*args, **kwargs):
            with self.manager.region(index):
                return original(*args, **kwargs)
        return forward

    def _replayed(self, original, index, manager):
        def forward(hidden, *args, **kwargs):
            return BlockReplay.apply(self.anchor, hidden, lambda h: original(h, *args, **kwargs), manager, index)
        return forward

    def _announced(self, original, index):
        def forward(*args, **kwargs):
            output = original(*args, **kwargs)
            output.register_hook(lambda gradient: self.manager.prefetch(index))
            return output
        return forward

    @contextlib.contextmanager
    def capture(self, observer=None):
        if observer is not None:
            raise ValueError("Diagnostic observers are not supported by the extended runtime")
        yield

    def summary(self):
        if self.manager is None:
            return {"plan": self.plan.to_dict(), "copies": {}, "live_payloads": 0}
        return {"plan": self.plan.to_dict(), "copies": dict(self.manager.counts),
                "kept_on_device": dict(self.manager.kept), "live_payloads": self.manager.live,
                "pinned_pool": self.manager.pool.summary()}

    def close(self):
        while self.restore:
            self.restore.pop()()
        if self.manager:
            self.manager.close()
            self.manager.pool.close()
