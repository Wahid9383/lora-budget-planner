"""Shape-specific data, correctness evidence and pre-benchmark pilot budgets."""

import copy
import math

from .config import ROOT


def shape_id(cfg):
    return f"seq{cfg['data']['sequence_length']}_mb{cfg['train']['microbatch']}_acc{cfg['train']['accumulation']}"


def packed_data_path(cfg):
    # Packing is independent of the microbatch/accumulation grouping.
    return ROOT / "artifacts/data" / f"seq{cfg['data']['sequence_length']}"


def pilot_budgets(runs, uncertainty_bytes=256*2**20):
    """Plan 11.2, from correct measured seeds, before any final tuning/repetitions."""
    keep = runs.get("keep", {})
    if keep.get("status") != "passed":
        return {"status": "no_complete_KEEP_reference", "budgets": {},
                "reason": "M0 is not measured; no KEEP peak or runtime is inferred"}
    valid = [row for row in runs.values() if row.get("status") == "passed"]
    m0 = keep["process_envelope_bytes"]
    minimum = min(row["process_envelope_bytes"] for row in valid)
    record = {"M0_bytes": m0, "Mmin_observed_seed_bytes": minimum, "minimum_is_not_proven": True,
              "memory_margin_bytes": uncertainty_bytes,
              "rule": "execution_plan_11.2_Mmin_plus_q_range_rounded_up_16MiB"}
    if m0-minimum <= 2*uncertainty_bytes:
        return {**record, "status": "insufficient_measured_headroom", "budgets": {}}
    quantum = 16*2**20
    budgets = {name: {"budget_total_bytes": math.ceil((minimum+q*(m0-minimum))/quantum)*quantum, "q": q}
               for name, q in (("tight", .2), ("middle", .5), ("loose", .8))}
    amounts = [row["budget_total_bytes"] for row in budgets.values()]
    if len(set(amounts)) != 3 or not all(minimum < value < m0 for value in amounts):
        return {**record, "status": "rounding_exhausts_interior_interval", "budgets": {}}
    return {**record, "status": "frozen_for_future_matched_benchmark", "budgets": budgets,
            "final_timings_observed": False, "pilot_is_not_final_performance_evidence": True}
