"""Allocation generations and common-event attribution; no tensor references."""

import bisect
import json
from collections import Counter, defaultdict


CATEGORIES = ("frozen_weights", "adapters", "optimizer_state", "adapter_gradients",
              "retained_activations", "temporary_and_staging_allocations",
              "unattributed_allocator_allocations")


def encode_metadata(**values):
    return "bfap:" + json.dumps(values, separators=(",", ":"), sort_keys=True)


def decode_metadata(value):
    if isinstance(value, str) and value.startswith("bfap:"):
        return json.loads(value[5:])
    return {}


class AllocationHistory:
    """Trace sizes are requested bytes, NOT rounded allocator block sizes.

    Snapshot blocks supply real charged sizes at common events. Address reuse is
    disambiguated by allocation generation. Saved lifetimes never imply frees.
    """
    def __init__(self, window, initial_segments, events):
        self.window, self.events = window, events
        self.allocations, self.by_address = [], defaultdict(list)
        self.handles, self.points = {}, {}
        self.timeline, self.errors = [], []
        current, counters = {}, Counter()
        requested = 0
        reserved = sum(s["total_size"] for s in initial_segments)

        def add(address, size, start, event, live=True):
            counters[address] += 1
            row = {"id": f"{window}:{address:x}:{counters[address]}", "address": address,
                   "generation": counters[address], "start_event": start, "requested_bytes": size,
                   "free_requested_event": None, "free_completed_event": None,
                   "owner": None, "saved_handles": [], "scope": decode_metadata(event.get("user_metadata")),
                   "frames": event.get("frames", []), "initial_live": live}
            self.allocations.append(row)
            self.by_address[address].append(row)
            current[address] = row
            return row

        for segment in initial_segments:
            for block in segment["blocks"]:
                if block["state"].startswith("active"):
                    live = block["state"] == "active_allocated"
                    add(block["address"], block.get("requested_size", block["size"]), -1, block, live)
                    if live:
                        requested += block.get("requested_size", block["size"])
        for index, event in enumerate(events):
            action, address = event["action"], event.get("addr")
            metadata = decode_metadata(event.get("user_metadata"))
            if action == "alloc":
                if address in current:
                    self.errors.append(f"Allocation reused before completed free: {address}")
                add(address, event["size"], index, event)
                requested += event["size"]
            elif action == "free_requested":
                row = current.get(address)
                if row is None:
                    self.errors.append(f"Unknown free request: {address}")
                elif row["free_requested_event"] is None:
                    row["free_requested_event"] = index
                    requested -= row["requested_bytes"]
            elif action == "free_completed":
                row = current.pop(address, None)
                if row is None:
                    self.errors.append(f"Unknown completed free: {address}")
                else:
                    row["free_completed_event"] = index
            elif action == "segment_alloc":
                reserved += event["size"]
            elif action == "segment_free":
                reserved -= event["size"]
            elif action == "annotate":
                row = current.get(address)
                kind = metadata.get("kind")
                if kind == "point":
                    self.points[metadata["point_id"]] = {"event_index": index,
                         "live_requested_bytes": requested, "reserved_bytes": reserved,
                         "time_us": event.get("time_us")}
                elif row is None:
                    self.errors.append(f"Annotation has no live generation: {address}")
                elif kind == "owner":
                    row["owner"] = metadata
                elif kind == "save":
                    handle = metadata["handle"]
                    self.handles[handle] = {**metadata, "pack_event": index,
                        "release_event": None, "unpack_events": [], "allocation_id": row["id"]}
                    row["saved_handles"].append(handle)
                elif kind == "unpack" and metadata["handle"] in self.handles:
                    self.handles[metadata["handle"]]["unpack_events"].append(index)
                elif kind == "release" and metadata["handle"] in self.handles:
                    self.handles[metadata["handle"]]["release_event"] = index
            if requested < 0 or reserved < 0:
                self.errors.append(f"Negative accounting at {index}")
            if action in ("alloc", "free_requested", "segment_alloc", "segment_free"):
                self.timeline.append({"event_index": index, "time_us": event.get("time_us"),
                                      "live_requested_bytes": requested, "reserved_bytes": reserved})

    def generation_at(self, address, event):
        rows = self.by_address.get(address, [])
        index = bisect.bisect_right([row["start_event"] for row in rows], event) - 1
        if index < 0:
            return None
        row = rows[index]
        if row["free_completed_event"] is not None and row["free_completed_event"] < event:
            return None
        return row

    def classify_snapshot(self, point, segments):
        marker = self.points[point["point_id"]]
        index = marker["event_index"]
        categories = dict.fromkeys(CATEGORIES, 0)
        allocated = requested = rounding = covered_blocks = awaiting_free = 0
        owners = Counter()
        activation_regions = Counter()
        for segment in segments:
            for block in segment["blocks"]:
                if block["state"] == "active_awaiting_free":
                    awaiting_free += block["size"]
                if block["state"] != "active_allocated":
                    continue
                charged = block["size"]
                allocated += charged
                requested += block.get("requested_size", charged)
                row = self.generation_at(block["address"], index)
                category, storage = "unattributed_allocator_allocations", charged
                if row is not None:
                    if row["owner"]:
                        category = row["owner"]["category"]
                        storage = min(charged, row["owner"]["storage_bytes"])
                    else:
                        live = [self.handles[h] for h in row["saved_handles"]
                                if not self.handles[h].get("offloaded", False)
                                and self.handles[h]["pack_event"] <= index and
                                (self.handles[h]["release_event"] is None or self.handles[h]["release_event"] >= index)]
                        if live:
                            category = "retained_activations"
                            storage = min(charged, max(h["storage_bytes"] for h in live))
                            activation_regions[live[0].get("region", "unknown")] += storage
                        elif row["scope"].get("kind") == "scope":
                            category = "temporary_and_staging_allocations"
                            storage = min(charged, row["requested_bytes"])
                categories[category] += storage
                if category != "unattributed_allocator_allocations":
                    covered_blocks += charged
                    categories["unattributed_allocator_allocations"] += charged - storage
                    rounding += charged - storage
                if row:
                    owner = row["owner"] or row["scope"]
                    owners[owner.get("region", owner.get("name", "unknown"))] += charged
        reserved = sum(s["total_size"] for s in segments)
        checks = {"category_sum_equals_allocated": sum(categories.values()) == allocated,
                  "snapshot_equals_counter_allocated": allocated == point["allocated_bytes"],
                  "snapshot_equals_counter_reserved": reserved == point["reserved_bytes"],
                  "history_equals_snapshot_requested": marker["live_requested_bytes"] == requested,
                  "history_equals_snapshot_reserved": marker["reserved_bytes"] == reserved}
        logical = sum(h["logical_bytes"] for h in self.handles.values()
                      if h["pack_event"] <= index and (h["release_event"] is None or h["release_event"] >= index))
        storage_counts = Counter()
        for owner in point.get("storage_owners", []):
            storage_counts[owner["device"] + ":" + owner["category"]] += owner["storage_bytes"]
        compact_point = {key: value for key, value in point.items() if key != "storage_owners"}
        return {**compact_point, "event_index": index, "categories": categories,
                "snapshot_allocated_bytes": allocated, "snapshot_requested_bytes": requested,
                "snapshot_reserved_bytes": reserved,
                "reservation_not_live_allocated_bytes": reserved - allocated,
                "active_awaiting_free_bytes": awaiting_free,
                "inactive_allocator_reservation_bytes": reserved - allocated - awaiting_free,
                "logical_saved_tensor_bytes": logical, "covered_charged_allocation_bytes": covered_blocks,
                "known_owner_allocator_slack_bytes_in_residual": rounding,
                "storage_owner_bytes_by_device_and_category": dict(storage_counts),
                "retained_activation_bytes_by_region": dict(activation_regions),
                "attribution_fraction": 1 - categories["unattributed_allocator_allocations"] / max(1, allocated),
                "largest_region_owners": owners.most_common(8), "checks": checks}

    def requested_peak(self):
        """Exact requested-byte peak composition, independent of block rounding."""
        if not self.timeline:
            return None
        peak = max(self.timeline, key=lambda row: row["live_requested_bytes"])
        index = peak["event_index"]
        categories = dict.fromkeys(CATEGORIES, 0)
        live_count = 0
        for row in self.allocations:
            if row["start_event"] > index or not row["initial_live"]:
                continue
            if row["free_requested_event"] is not None and row["free_requested_event"] <= index:
                continue
            live_count += 1
            requested = row["requested_bytes"]
            category, storage = "unattributed_allocator_allocations", requested
            if row["owner"]:
                category = row["owner"]["category"]
                storage = min(requested, row["owner"]["storage_bytes"])
            else:
                handles = [self.handles[h] for h in row["saved_handles"]
                    if not self.handles[h].get("offloaded", False) and self.handles[h]["pack_event"] <= index and
                    (self.handles[h]["release_event"] is None or self.handles[h]["release_event"] >= index)]
                if handles:
                    category = "retained_activations"
                    storage = min(requested, max(h["storage_bytes"] for h in handles))
                elif row["scope"].get("kind") == "scope":
                    category = "temporary_and_staging_allocations"
            categories[category] += storage
            if category != "unattributed_allocator_allocations":
                categories["unattributed_allocator_allocations"] += requested - storage
        preceding = max((point for point in self.points.values() if point["event_index"] <= index),
                        key=lambda point: point["event_index"], default=None)
        following = min((point for point in self.points.values() if point["event_index"] > index),
                        key=lambda point: point["event_index"], default=None)
        return {**peak, "metric": "allocator_requested_bytes_not_rounded_block_charge",
                "categories_requested_bytes": categories, "live_allocation_generations": live_count,
                "category_sum_equals_requested_peak": sum(categories.values()) == peak["live_requested_bytes"],
                "preceding_point_id": next((key for key, value in self.points.items() if value is preceding), None),
                "following_point_id": next((key for key, value in self.points.items() if value is following), None),
                "allocation_scope": decode_metadata(self.events[index].get("user_metadata"))}
