#!/usr/bin/env python3
"""Matched-budget study of the finer, grouped, combined and asynchronous actions.

``actions``: sweep every candidate once without a tight cap, tune each family
under the three primary budgets, freeze the winners, then time them in five
fresh processes. ``copies``: separate hook, copy and overlap costs of offload.
Needs one visible GPU.
"""

import argparse
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lora_budget.benchmark_protocol import evenly_spaced_actions, paired_ratio  # noqa: E402
from lora_budget.io import file_sha256, fingerprint, read_json, utc_now, write_json  # noqa: E402
from lora_budget.pipeline import set_runtime_environment  # noqa: E402

BLOCKS, ROOMY, SEED, REPETITIONS, CAPPED_PASSES = 22, 28 * 2**30, 20261208, 5, 4
AMOUNTS = [1 + (i * (BLOCKS - 1)) // 11 for i in range(12)]      # the B3 grid
CONFIGS = {512: "configs/seq512.yaml", 1024: "configs/seq1024.yaml", 2048: "configs/seq2048.yaml"}


def case(actions, runtime="extended", **options):
    return {"runtime": runtime, "plan": {"actions": list(actions), **options}}


def spaced(action, amount, rest="KEEP"):
    return [action if a == "CHECKPOINT" else rest for a in evenly_spaced_actions(BLOCKS, amount)]


def segments(length, amount):
    starts = list(range(0, BLOCKS - length + 1, length))
    return [[starts[(i * len(starts)) // amount], length] for i in range(amount)]


def families():
    """At most twelve candidates per family, the allowance used in the primary study."""
    fine = (4, 8, 12, 16, 20, 22)
    coarse = (2, 6, 10, 14, 18, 20)
    return {
        "BLOCK": [case(spaced("BLOCK", n)) for n in AMOUNTS],
        "REPLAY": [case(spaced("REPLAY", n)) for n in (4, 8, 12, 16, 20, 22)]
                  + [case(spaced("REPLAY", n, "CORE")) for n in (2, 6, 10, 14, 18, 20)],
        "SEGMENT": [case(["KEEP"] * BLOCKS, segments=segments(2, n)) for n in (1, 2, 3, 5, 7, 9, 11)]
                   + [case(["KEEP"] * BLOCKS, segments=segments(4, n)) for n in (1, 2, 3, 4, 5)],
        "ATTN": [case(spaced("ATTN", n)) for n in fine] + [case(spaced("BLOCK", n, "ATTN")) for n in coarse],
        "CORE": [case(spaced("CORE", n)) for n in fine] + [case(spaced("BLOCK", n, "CORE")) for n in coarse],
        "ASYNC": [case(spaced("OFFLOAD", n), copy_mode="async", lookahead=k) for n in (4, 8, 15, 22) for k in (0, 1, 2)],
        "JOINT": [case(spaced("OFFLOAD", n, rest)) for rest in ("BLOCK", "CORE") for n in (2, 4, 6, 8)]
                 + [case(spaced("CORE_OFFLOAD", n, "CORE")) for n in (4, 8, 12, 22)],
        "BOUNDARY": [case(spaced("BLOCK_OFFLOAD", n)) for n in (4, 8, 12, 16, 20, 22)]
                    + [case(spaced("BLOCK_OFFLOAD", n, "CORE")) for n in (2, 6, 10, 14, 18, 20)],
    }


def copy_cases():
    one = ["OFFLOAD" if i == 11 else "KEEP" for i in range(BLOCKS)]
    everything = ["OFFLOAD"] * BLOCKS
    size = 256 * 1024
    result = {"keep": case(["KEEP"] * BLOCKS, "original", minimum_offload_bytes=size),
              "one_checkpoint": case(["BLOCK" if i == 11 else "KEEP" for i in range(BLOCKS)]),
              "one_hooks_only": case(one, "original", minimum_offload_bytes=2**40)}
    for name, actions in (("one", one), ("all", everything)):
        result[name + "_original"] = case(actions, "original", minimum_offload_bytes=size)
        result[name + "_blocking"] = case(actions, copy_mode="blocking", lookahead=0)
        for k in (0, 1, 2):
            result[f"{name}_async{k}"] = case(actions, copy_mode="async", lookahead=k)
    result["one_replay"] = case(["REPLAY" if i == 11 else "KEEP" for i in range(BLOCKS)])
    for name, action in (("checkpoint", "BLOCK"), ("replay", "REPLAY"), ("boundary", "BLOCK_OFFLOAD"), ("core", "CORE"),
                         ("attention", "ATTN"), ("mlp", "MLP")):
        result["all_" + name] = case([action] * BLOCKS)
    return result


class Runner:
    def __init__(self, length, root):
        self.length, self.root = length, root
        self.references = {}

    def run(self, item, budget, name, warmup, measured, reference=True):
        directory = self.root / name
        directory.parent.mkdir(parents=True, exist_ok=True)
        definition = directory.parent / (directory.name + ".case.json")
        write_json(definition, item)
        log = subprocess.run([sys.executable, "-m", "lora_budget.extended_run", "--config", CONFIGS[self.length],
            "--case", str(definition), "--data", f"artifacts/data/seq{self.length}", "--output", str(directory),
            "--budget", str(budget), "--warmup", str(warmup), "--measured", str(measured)],
            cwd=ROOT, capture_output=True, text=True)
        row = {"directory": str(directory.relative_to(self.root)), "budget_total_bytes": budget, "key": fingerprint(item)}
        if (directory / "result.json").exists():
            result = read_json(directory / "result.json")
            expected = self.references.get(warmup + measured)
            exact = expected is None or (result["adapters_sha256"], result["input_sequence_sha256"]) == expected
            status = result["status"] if log.returncode == 0 else "failed"
            if not result["envelope"]["passed"]:
                status = "over_budget"
            if not exact:
                status = "incorrect"
            row.update(status=status, seconds_per_update=result["seconds_per_update"], exact_match_with_keep=exact,
                       process_envelope_bytes=result["process_envelope_bytes"],
                       allocated_envelope_bytes=result["memory"]["max_allocated_bytes"]
                           + result["process_envelope_bytes"] - result["memory"]["max_reserved_bytes"],
                       copies_per_update=result["copies_per_update"])
        else:
            failure = directory / "failure.json"
            row.update(read_json(failure) if failure.exists() else {"status": "failed", "message": log.stderr[-1500:]})
        print(name, row["status"], row.get("seconds_per_update"), flush=True)
        return row

    def keep(self, warmup, measured):
        row = self.run(case(["KEEP"] * BLOCKS, "original", minimum_offload_bytes=262144), ROOMY,
                       f"reference/keep_{warmup + measured}", warmup, measured)
        if row["status"] != "passed":
            raise RuntimeError("The KEEP reference failed")
        result = read_json(self.root / row["directory"] / "result.json")
        self.references[warmup + measured] = (result["adapters_sha256"], result["input_sequence_sha256"])
        return row


def freeze(root, length, mode, body):
    sources = [ROOT / "scripts/run_extended.py", *sorted((ROOT / "src/lora_budget").glob("*.py"))]
    write_json(root / "protocol.json", {"created_at": utc_now(), "mode": mode, "sequence_length": length, "seed": SEED,
        "status": "follow-up designed after the primary results were known", **body,
        "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in sources}})


def actions_study(length, root, budgets):
    runner, groups = Runner(length, root), families()
    freeze(root, length, "actions", {"families": groups, "budgets": budgets, "roomy_budget_bytes": ROOMY,
        "tuning": "one 5+10 update sweep per candidate without a tight cap; then, per family and cap, candidates in "
                  f"order of sweep time until {CAPPED_PASSES} capped runs pass; the fastest capped run is frozen",
        "final": "five fresh processes, 10 warmup and 50 timed updates, randomized within repetition"})
    references = [runner.keep(5, 10), runner.keep(10, 50)]
    write_json(root / "references.json", references)
    sweep = {}
    for family, items in groups.items():
        for i, item in enumerate(items):
            sweep.setdefault(family, []).append(runner.run(item, ROOMY, f"sweep/{family}_{i:02d}", 5, 10))
            write_json(root / "sweep.json", sweep)
    tuning, selection = {}, {}
    for cap, budget in budgets.items():
        for family, items in groups.items():
            order = sorted((r["seconds_per_update"], i) for i, r in enumerate(sweep[family])
                           if r["status"] == "passed" and r["allocated_envelope_bytes"] <= budget)
            rows = []
            for _, i in order:
                rows.append({"candidate": i, **runner.run(items[i], budget, f"tuning/{cap}/{family}_{i:02d}", 5, 10)})
                if sum(r["status"] == "passed" for r in rows) == CAPPED_PASSES:
                    break
            tuning.setdefault(cap, {})[family] = rows
            passed = [r for r in rows if r["status"] == "passed"]
            best = min(passed, key=lambda r: r["seconds_per_update"]) if passed else None
            selection.setdefault(cap, {})[family] = best and best["candidate"]
            write_json(root / "tuning.json", tuning)
    write_json(root / "selection.json", {"created_at": utc_now(), "selection": selection})
    units = [(c, f) for c, row in selection.items() for f, i in row.items() if i is not None]
    rng, finals = random.Random(SEED), []
    for repetition in range(REPETITIONS):
        block = units.copy()
        rng.shuffle(block)
        for cap, family in block:
            row = runner.run(groups[family][selection[cap][family]], budgets[cap],
                             f"final/{repetition}/{cap}_{family}", 10, 50)
            finals.append({"repetition": repetition, "budget": cap, "family": family, **row})
            write_json(root / "final.json", finals)
    summary = {}
    for cap, family in units:
        rows = [r for r in finals if (r["budget"], r["family"]) == (cap, family)]
        if len(rows) != REPETITIONS or any(r["status"] != "passed" for r in rows):
            summary.setdefault(cap, {})[family] = {"status": "incomplete"}
            continue
        times = [r["seconds_per_update"] for r in rows]
        summary.setdefault(cap, {})[family] = {"status": "passed", "seconds_per_update": times,
            "median_seconds_per_update": statistics.median(times), "candidate": selection[cap][family],
            "worst_process_envelope_bytes": max(r["process_envelope_bytes"] for r in rows)}
    for row in summary.values():
        base = row.get("BLOCK", {})
        for family, cell in row.items():
            if family != "BLOCK" and cell["status"] == base.get("status") == "passed":
                cell["block_over_family"] = paired_ratio(base["seconds_per_update"], cell["seconds_per_update"])
    write_json(root / "summary.json", {"sequence_length": length, "cells": summary,
        "all_final_runs_passed": all(r["status"] == "passed" for r in finals)})


def copies_study(length, root):
    runner, cases = Runner(length, root), copy_cases()
    freeze(root, length, "copies", {"cases": cases, "budget_bytes": ROOMY})
    runner.keep(10, 50)
    rng, finals = random.Random(SEED), []
    for repetition in range(REPETITIONS):
        block = sorted(cases)
        rng.shuffle(block)
        for name in block:
            finals.append({"repetition": repetition, "case": name,
                           **runner.run(cases[name], ROOMY, f"final/{repetition}/{name}", 10, 50)})
            write_json(root / "final.json", finals)
    summary = {}
    for name in cases:
        rows = [r for r in finals if r["case"] == name]
        if all(r["status"] == "passed" for r in rows):
            times = [r["seconds_per_update"] for r in rows]
            summary[name] = {"seconds_per_update": times, "median_seconds_per_update": statistics.median(times),
                "worst_process_envelope_bytes": max(r["process_envelope_bytes"] for r in rows),
                "copies_per_update": rows[0]["copies_per_update"]}
        else:
            summary[name] = {"statuses": [r["status"] for r in rows]}
    write_json(root / "summary.json", {"sequence_length": length, "cases": summary,
        "all_final_runs_passed": all(r["status"] == "passed" for r in finals)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("actions", "copies"))
    parser.add_argument("--length", type=int, choices=sorted(CONFIGS), required=True)
    parser.add_argument("--budgets", type=Path, default=ROOT / "configs/primary_budgets.json")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    output.mkdir(parents=True)
    set_runtime_environment()
    if arguments.mode == "actions":
        actions_study(arguments.length, output, read_json(arguments.budgets)[str(arguments.length)])
    else:
        copies_study(arguments.length, output)
