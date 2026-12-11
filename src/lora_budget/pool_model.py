"""Model eligible saved-payload demand before the bounded pool admits copies.

The supported fixed-shape trace keeps every saved payload until backward. All
selected payloads are therefore simultaneously live at forward completion.
The first pass determines the cached inventory for subsequent identical passes.
This is deliberately not a general arbitrary-autograd cache simulator.
"""

import json
import re
from collections import Counter
from pathlib import Path

from .io import file_sha256


def extract_pool_template(path, blocks, update=5, microstep=1, minimum_bytes=256*1024):
    from .offload import eligibility

    records = []
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("update") == update:
                records.append(row)
    packs = {row["handle"]: row for row in records
             if row["event"] == "pack" and row["microstep"] == microstep}
    events = [row for row in records if row.get("handle") in packs]
    if not packs:
        raise ValueError("No selected KEEP saved-handle template")
    last_pack = max(i for i, row in enumerate(events) if row["event"] == "pack")
    release_positions = [i for i, row in enumerate(events) if row["event"] == "release"]
    if len(release_positions) != len(packs) or min(release_positions) <= last_pack:
        raise ValueError("Pool model requires all saved payloads live at forward completion and drained afterwards")
    unpacks = Counter(row["handle"] for row in events if row["event"] == "unpack")
    protected = {(row["device"], row["address"]) for row in packs.values()
                 if row["source_category"] != "activation_or_working_tensor"}
    handles = []
    for row in packs.values():
        match = re.fullmatch(r"(?:block|attention|mlp)\.(\d+)", row["region"])
        if match is None or row["phase"] != "forward" or not eligibility(row, protected, minimum_bytes)[0]:
            continue
        depth = int(match.group(1))
        if not 0 <= depth < blocks or unpacks[row["handle"]] < 1:
            raise ValueError("Invalid saved-handle region or missing unpack")
        handles.append({"region": depth, "bytes": row["logical_bytes"], "dtype": row["dtype"],
                        "unpacks": unpacks[row["handle"]]})
    if not handles:
        raise ValueError("No eligible payloads in the fixed-shape template")
    return {"kind": "forward_live_ordered_admission_v1", "handles": handles,
            "blocks": blocks, "minimum_bytes": minimum_bytes,
            "proof": {"all_payloads_live_at_forward_completion": True, "all_payloads_released": True,
                      "source": str(path), "source_sha256": file_sha256(path), "update": update, "microstep": microstep},
            "scope": "Fixed eligible pack order, all releases after forward, identical microstep shapes; no async"}


def admit_payloads(template, actions, limit):
    if len(actions) != template["blocks"] or limit <= 0:
        raise ValueError("Pool prediction requires a matching action vector and positive bound")
    owned, selected, rejected, demand = 0, [], [], 0
    for row in template["handles"]:
        if actions[row["region"]] != "OFFLOAD":
            continue
        demand += row["bytes"]
        if owned+row["bytes"] <= limit:
            owned += row["bytes"]
            selected.append(row)
        else:
            rejected.append(row)
    return {"owned_bytes": owned, "eligible_demand_bytes": demand, "selected": selected,
            "rejected": rejected, "pool_bound_activated": bool(rejected)}


def pool_costs(model, actions):
    pool = admit_payloads(model["pool_model"], actions, model["config"]["train"]["pinned_pool_limit_bytes"])
    accumulation = model["config"]["train"]["accumulation"]
    d2h, h2d = [0.]*len(actions), [0.]*len(actions)
    lookup = model["pool_model"]["transfer_seconds_by_bytes"]
    for row in pool["selected"]:
        key, i = str(row["bytes"]), row["region"]
        if key not in lookup["D2H"] or key not in lookup["H2D"]:
            raise ValueError("Eligible payload size lacks measured transfer costs")
        d2h[i] += accumulation*lookup["D2H"][key]
        h2d[i] += accumulation*row["unpacks"]*lookup["H2D"][key]
    return {**pool, "D2H_bytes_per_update": accumulation*sum(row["bytes"] for row in pool["selected"]),
            "H2D_bytes_per_update": accumulation*sum(row["bytes"]*row["unpacks"] for row in pool["selected"]),
            "D2H_count_per_update": accumulation*len(pool["selected"]),
            "H2D_count_per_update": accumulation*sum(row["unpacks"] for row in pool["selected"]),
            "D2H_seconds_by_region": d2h, "H2D_seconds_by_region": h2d,
            "copy_seconds": sum(d2h)+sum(h2d)}
