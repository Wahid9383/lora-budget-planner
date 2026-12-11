#!/usr/bin/env python3
"""Check a plan's exact GPU/CPU/runtime key in an isolated CUDA process."""

import argparse
from lora_budget.planning import preflight_plan

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(preflight_plan(args.plan, args.output), flush=True)
