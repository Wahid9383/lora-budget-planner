#!/usr/bin/env python3
"""Train one epoch per policy and seed, check equality with KEEP, then evaluate.

Uses the policies selected at the middle 512-token budget by run_primary.py.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
from lora_budget.config import configure_cache, load_config, write_config  # noqa: E402
from lora_budget.io import read_json, write_json  # noqa: E402
from lora_budget.pipeline import set_runtime_environment  # noqa: E402
from lora_budget.quality_protocol import compare_trajectories  # noqa: E402


def policies(primary):
    grid = read_json(primary / "benchmark/frozen_protocol.json")["candidate_grids"]["middle"]["unique_policies"]
    selected = read_json(primary / "benchmark/selection.json")["selection"]["middle"]
    chosen = {family: grid[selected[family]["policy_key"]] for family in ("J", "B4", "B5", "B6")
              if selected[family]["policy_key"]}
    keep = {**next(iter(chosen.values())), "policy_id": "keep"}
    keep["actions"] = ["KEEP"] * len(keep["actions"])
    return {"KEEP": keep, **chosen}


def metrics(directory):
    return [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Finished run_primary.py --length 512 output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--updates", type=int, default=726, help="726 updates are one epoch")
    parser.add_argument("--smoke", action="store_true", help="Evaluate only a few examples")
    args = parser.parse_args()
    root, primary = args.output.resolve(), args.primary.resolve()
    root.mkdir(parents=True)
    cfg = load_config("configs/seq512.yaml", resolved=True)
    configure_cache(cfg)
    set_runtime_environment()
    os.environ["LORA_BUDGET_CAPABILITIES"] = str(primary / "capabilities.json")
    middle = read_json("configs/primary_budgets.json")["512"]["middle"]
    roles = policies(primary)
    for name, policy in roles.items():
        role = load_config("configs/seq512.yaml", resolved=True)
        if name != "KEEP":                      # KEEP does not fit and is only the numerical reference
            role["train"]["budget_total_bytes"] = middle
        write_config(root / f"roles/{name}.yaml", role)
        write_json(root / f"roles/{name}.json", policy)
    for seed in args.seeds:
        for name in roles:
            target = root / f"training/{seed}/{name}"
            print(f"training seed {seed} {name}", flush=True)
            subprocess.run([sys.executable, "-m", "lora_budget.quality_train", "--config", root / f"roles/{name}.yaml",
                "--plan", root / f"roles/{name}.json", "--training-seed", str(seed), "--stop-updates", str(args.updates),
                "--output", target], check=True)
            if name != "KEEP":
                reference = root / f"training/{seed}/KEEP"
                same = compare_trajectories(metrics(reference), metrics(target))
                digests = {read_json(d / "summary.json")["adapters_after_sha256"] for d in (reference, target)}
                if same["status"] != "passed" or len(digests) != 1:
                    raise RuntimeError(f"{name} departs from KEEP for seed {seed}: {same}")
    # Every policy ended with the same adapter, so one evaluation per seed is enough.
    adapters = {"initial": root / f"training/{args.seeds[0]}/KEEP/initial.pt",
                **{f"seed{seed}": root / f"training/{seed}/KEEP/final.pt" for seed in args.seeds}}
    results = {}
    for split in ("validation", "test"):
        for name, checkpoint in adapters.items():
            target = root / f"evaluation/{split}/{name}"
            subprocess.run([sys.executable, "-m", "lora_budget.evaluate", "--checkpoint", checkpoint, "--split", split,
                            "--output", target, *(["--smoke"] if args.smoke else [])], check=True)
            row = read_json(target / "summary.json")
            results[f"{split}/{name}"] = {"accuracy": row["GSM8K"]["accuracy"], "perplexity": row["WikiText_2"]["perplexity"]}
    write_json(root / "quality.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
