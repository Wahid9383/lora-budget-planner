"""Restricted beam baselines using the same fitted costs and width as joint search."""

import time
from collections import defaultdict

from .profiled_planner import rank
from .profiled_simulator import predict


def restricted_candidates(model, budget, action, width=32, count=12):
    if action not in ("CHECKPOINT", "OFFLOAD") or not 1 <= width <= 128 or not 1 <= count <= 12:
        raise ValueError("Invalid restricted search bounds")
    began, n = time.perf_counter(), len(model["regions"])
    scores = {}
    def assess(actions):
        if actions not in scores:
            scores[actions] = rank(predict(model, actions, budget), model, budget)
        return scores[actions]
    for seed in (("KEEP",)*n, (action,)*n):
        assess(seed)
    prefixes = [()]
    for depth in range(n):
        groups = defaultdict(list)
        for prefix in prefixes:
            for choice in ("KEEP", action):
                child = prefix+(choice,)
                score = assess(child+("KEEP",)*(n-len(child)))
                groups[(choice, child.count(action))].append((score, child))
        queues = sorted((sorted(group) for group in groups.values()), key=lambda group: group[0][0])
        prefixes = []
        while queues and len(prefixes) < width:
            remaining = []
            for queue in queues:
                if len(prefixes) == width:
                    break
                prefixes.append(queue.pop(0)[1])
                if queue:
                    remaining.append(queue)
            queues = remaining
    ordered = sorted(scores, key=lambda actions: scores[actions])
    feasible = [actions for actions in ordered if not scores[actions][0]]
    # Retain the uniform seed as a fallback, with the rest ranked by the actual
    # full lifetime model. All candidates still need measured capped execution.
    selected = feasible[:count]
    uniform = (action,)*n
    if uniform not in selected:
        selected = selected[:count-1]+[uniform]
    return {"actions": selected, "search_seconds": time.perf_counter()-began,
            "evaluated_candidates": len(scores), "beam_width": width,
            "allowed_actions": ["KEEP", action], "globally_optimal": False}
