"""Bounded heuristic search using the profile-fitted blocking lifetime model."""

import time
from collections import defaultdict

from .profiled_simulator import predict
from .simulator import ACTIONS


def rank(result, model, budget):
    violation = max(0, result["predicted_process_peak_bytes"]+model["memory_margin_bytes"]-budget)/budget
    violation += max(0, result["predicted_host_bytes"]-model["config"]["train"]["host_limit_bytes"])/model["config"]["train"]["host_limit_bytes"]
    violation += max(0, result["predicted_pinned_bytes"]-model["config"]["train"]["pinned_pool_limit_bytes"])/model["config"]["train"]["pinned_pool_limit_bytes"]
    return not result["feasible"], violation, result["predicted_update_seconds"], result["predicted_process_peak_bytes"]


def search(model, budget, width=32, shortlist=12):
    if type(width) is not int or not 1 <= width <= 128 or not 1 <= shortlist <= 12:
        raise ValueError("Beam width must be 1..128 and shortlist at most twelve")
    began, n = time.perf_counter(), len(model["regions"])
    scores, results, families = {}, {}, {}
    def assess(actions, family=None):
        actions = tuple(actions)
        if family:
            families[family] = actions
        if actions not in scores:
            result = predict(model, actions, budget)
            scores[actions] = rank(result, model, budget)
            results[actions] = {key: value for key, value in result.items() if key not in ("memory_points", "schedule")}
        return results[actions]
    for action in ACTIONS:
        assess((action,)*n, action.lower())
    for name, pattern in (("alternating", ("CHECKPOINT", "OFFLOAD")), ("mixed", ACTIONS)):
        assess(tuple(pattern[i % len(pattern)] for i in range(n)), name)
    for action in ("CHECKPOINT", "OFFLOAD"):
        actions = ("KEEP",)*n
        current = assess(actions)
        while not current["feasible"]:
            affected = set(current["bottleneck"]["saved_regions"])
            if current["bottleneck"]["region"] >= 0:
                affected.add(current["bottleneck"]["region"])
            candidates = []
            for i in sorted(affected):
                if actions[i] != "KEEP":
                    continue
                changed = actions[:i]+(action,)+actions[i+1:]
                result = assess(changed)
                # Re-evaluate the actual full timeline after each change. Peak
                # migration is part of this ranking, not additive saved bytes.
                reduction = current["predicted_process_peak_bytes"]-result["predicted_process_peak_bytes"]
                if reduction > 0 or result["feasible"]:
                    candidates.append(changed)
            if not candidates:
                break
            actions = min(candidates, key=lambda candidate: scores[candidate])
            current = results[actions]
        assess(actions, f"greedy_{action.lower()}")
    prefixes = [()]
    for depth in range(n):
        groups = defaultdict(list)
        for prefix in prefixes:
            for action in ACTIONS:
                child = prefix+(action,)
                completion = child+("KEEP",)*(n-len(child))
                assess(completion)
                group = (child[-1], child.count("CHECKPOINT"), child.count("OFFLOAD"))
                groups[group].append((scores[completion], child))
        queues = sorted((sorted(rows) for rows in groups.values()), key=lambda rows: rows[0][0])
        prefixes = []
        while queues and len(prefixes) < width:
            remaining = []
            for queue in queues:
                if len(prefixes) >= width:
                    break
                prefixes.append(queue.pop(0)[1])
                if queue:
                    remaining.append(queue)
            queues = remaining
    feasible = sorted((actions for actions, result in results.items() if result["feasible"]), key=lambda actions: scores[actions])
    selected = []
    # Preserve feasible baseline-family candidates alongside the joint search.
    for actions in families.values():
        if results[actions]["feasible"] and actions not in selected:
            selected.append(actions)
    for actions in feasible:
        if len(selected) >= shortlist:
            break
        if actions not in selected:
            selected.append(actions)
    selected.sort(key=lambda actions: scores[actions])
    minimum = min(row["predicted_process_peak_bytes"] for row in results.values())
    return {"method": f"joint_beam_width_{width}_with_restricted_greedy", "budget_total_bytes": budget,
        "status": "predicted_feasible" if selected else "no_feasible_candidate_found",
        "search_seconds": time.perf_counter()-began, "evaluated_candidates": len(results),
        "globally_optimal": False, "GPU_validation_required": True,
        "family_results": {name: results[actions] for name, actions in families.items()},
        "shortlist": [results[actions] for actions in selected],
        "best_predicted_actions": feasible[0] if feasible else None,
        "infeasibility": None if selected else {"budget_total_bytes": budget,
            "persistent_and_gradient_baseline_bytes": model["baseline_requested_bytes"],
            "minimum_process_peak_seen_bytes": minimum, "memory_margin_bytes": model["memory_margin_bytes"],
            "unsupported_actions": ["CHECKPOINT_OFFLOAD", "async", "prefetch"],
            "scope": "heuristic_search_exhaustion_is_not_a_proof_over_all_policies"}}
