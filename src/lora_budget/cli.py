"""Validated interfaces for training, profiling and planning."""

import argparse
import json
import os

from .config import configure_cache, load_config, run_description


def parser():
    root = argparse.ArgumentParser(description="Single-GPU LoRA training with explicit memory budgets")
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in (("probe", "Probe CUDA behavior and calibrate the external allocation allowance"),
                              ("prepare-data", "Prepare deterministic GSM8K assistant-only packed blocks"),
                              ("train", "Run the shared training loop (KEEP baseline)"),
                              ("inventory", "Measure memory attribution or low-overhead update timing"),
                              ("profile", "Collect transfer curves or the calibration/holdout policy matrix"),
                              ("validate-policy", "Run one candidate policy's GPU correctness case"),
                              ("fixture", "Run a tiny CPU LoRA overfit correctness fixture")):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("--config", default="configs/project.yaml")
        sub.add_argument("--output", required=True)
        sub.add_argument("--dry-run", action="store_true")
        if name == "probe":
            sub.add_argument("--budget-gib", type=float, default=12.0)
            sub.add_argument("--resolved-config", default="configs/seq512.yaml")
        elif name == "validate-policy":
            sub.add_argument("--policy", choices=["keep", "checkpoint", "offload", "alternating", "mixed"], required=True)
            sub.add_argument("--updates", type=int, default=3)
            sub.add_argument("--plan", help="Optional serialized decoder-block plan")
            sub.add_argument("--data", help="Packed blocks; defaults to the configured sequence length")
        elif name == "profile":
            sub.add_argument("--stage", choices=["transfers", "matrix"], default="transfers")
            sub.add_argument("--shape", help="Must match seqN_mbM in the resolved configuration")
            sub.add_argument("--warmup-copies", type=int, default=5)
            sub.add_argument("--measured-copies", type=int, default=30)
        elif name in ("train", "inventory"):
            sub.add_argument("--policy", choices=["keep", "checkpoint", "offload", "alternating", "mixed"], default="keep")
            sub.add_argument("--plan", help="Replay a serialized, validated decoder-block plan")
            sub.add_argument("--data", help="Packed blocks; defaults to the configured sequence length")
            if name == "inventory":
                sub.add_argument("--mode", choices=["diagnostic", "benchmark", "trace", "regions"], default="diagnostic")
                sub.add_argument("--warmup-updates", type=int, default=5)
                sub.add_argument("--measured-updates", type=int, default=5)
                sub.add_argument("--max-history", type=int, default=500000)
                sub.add_argument("--save-state", action="store_true")
                sub.add_argument("--summary-only", action="store_true", help="Keep raw metrics and attribution; omit large traces")
                continue
            sub.add_argument("--max-updates", type=int, default=20,
                             help="Total successful optimizer updates, including updates before resume")
            sub.add_argument("--resume")
            sub.add_argument("--checkpoint-every", type=int, default=10)
    compare = commands.add_parser("compare-checkpoints", help="Check bitwise restart equivalence")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument("--output", required=True)
    plan = commands.add_parser("plan", help="Search the validated profile-fitted model under a frozen byte budget")
    plan.add_argument("--config", default="configs/seq512.yaml")
    plan.add_argument("--profile", required=True, help="Fitted fit/model.json, tied to the cost table")
    plan.add_argument("--prediction-validation", required=True)
    plan.add_argument("--budget-file", required=True)
    plan.add_argument("--budget-id", required=True)
    plan.add_argument("--beam-width", type=int, default=32)
    plan.add_argument("--output", required=True)
    plan.add_argument("--dry-run", action="store_true")
    validate = commands.add_parser("validate-plan", help="Validate up to twelve frozen candidates in fresh capped GPU processes")
    validate.add_argument("--config", default="configs/seq512.yaml")
    validate.add_argument("--plan", required=True)
    validate.add_argument("--output", required=True)
    validate.add_argument("--dry-run", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "compare-checkpoints":
        from .train import compare_checkpoints
        result = compare_checkpoints(args.left, args.right, args.output)
    elif args.command in ("plan", "validate-plan"):
        from .io import read_json
        from .planning import create_plan, load_validated_model, validate_plan, validate_profile_config
        cfg = load_config(args.config, resolved=True)
        configure_cache(cfg)
        if args.command == "plan":
            model = load_validated_model(args.profile, args.prediction_validation)
            budget = read_json(args.budget_file)["budgets"][args.budget_id]["budget_total_bytes"]
            validate_profile_config(model, cfg, budget)
            if args.dry_run:
                cfg["train"]["budget_total_bytes"] = budget
                result = run_description(cfg, "plan", dry_run=True, profile_fingerprint=model["profile_fingerprint"],
                    beam_width=args.beam_width, maximum_validation_candidates=12, output=args.output)
            else:
                result = create_plan(cfg, args.profile, args.prediction_validation, args.budget_file,
                                     args.budget_id, args.output, args.beam_width)
        else:
            plan = read_json(args.plan)
            model = load_validated_model(plan["model_path"], plan["prediction_validation_path"])
            validate_profile_config(model, cfg, plan["budget_total_bytes"])
            if args.dry_run:
                result = run_description(plan["config"], "validate-plan", dry_run=True, output=args.output,
                    candidates=len(plan["candidates"]), fresh_processes=True, warmup_updates=5, measured_updates=10,
                    requires_matching_GPU_CPU_runtime=True, profile_fingerprint=model["profile_fingerprint"])
            else:
                result = validate_plan(args.plan, args.output)
    else:
        cfg = load_config(args.config, resolved=args.command in ("train", "inventory", "validate-policy", "profile") and not args.dry_run)
        configure_cache(cfg)
        if args.command in ("train", "inventory", "validate-policy"):
            from .shape_protocol import packed_data_path
            args.data = args.data or str(packed_data_path(cfg))
        if args.command == "profile" and args.shape is not None:
            expected = f"seq{cfg['data']['sequence_length']}_mb{cfg['train']['microbatch']}"
            if args.shape != expected:
                raise ValueError(f"Shape label must match the configuration: {expected}")
        if args.dry_run:
            result = run_description(cfg, args.command, dry_run=True, output=args.output)
            if args.command == "inventory":
                result.update(mode=args.mode, warmup_updates=args.warmup_updates,
                              measured_updates=args.measured_updates, max_history=args.max_history,
                              full_traces_retained=not args.summary_only, policy=args.policy, plan=args.plan, data=args.data)
            elif args.command == "train":
                result.update(policy=args.policy, plan=args.plan, max_updates=args.max_updates, data=args.data)
            elif args.command == "validate-policy":
                result.update(policy=args.policy, updates=args.updates, plan=args.plan,
                              data=args.data, validation_only=True, combined_action_enabled=False)
            elif args.command == "profile":
                result.update(stage="transfer_pilot" if args.stage == "transfers" else "profile_matrix", shape_label=args.shape,
                              warmup_copies=args.warmup_copies, measured_copies=args.measured_copies,
                              training_warmup_updates=5, training_measured_updates=10,
                              requires_passed_correctness_gate=True, async_enabled=False, full_profile_gate=False)
                if args.stage == "matrix":
                    from .profile_matrix import describe_matrix
                    result.update(**describe_matrix(cfg), full_profile_gate=True)
            if args.command == "probe":
                if args.budget_gib <= 0:
                    raise ValueError("Probe budget must be positive")
                result["budget_total_bytes"] = int(args.budget_gib * 1024**3)
                result["external_allowance_method"] = "To be measured during the allocated probe"
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if args.command == "prepare-data":
            from .data import prepare_data
            result = prepare_data(cfg, args.output)
            result = {key: result[key] for key in ("num_blocks", "supervised_target_tokens", "forward_tokens")}
        elif args.command == "probe":
            from .probe import probe
            result = probe(cfg, args.output, args.budget_gib, args.resolved_config)
        elif args.command == "train":
            from .train import train
            result = train(cfg, args.data, args.output, args.max_updates, args.resume, args.checkpoint_every,
                           args.policy, args.plan)
        elif args.command == "inventory":
            from .measurement import inventory_run
            result = inventory_run(cfg, args.output, args.data, args.mode, args.warmup_updates,
                                   args.measured_updates, args.max_history, args.save_state, not args.summary_only,
                                   args.policy, args.plan)
        elif args.command == "validate-policy":
            from .policy_validation import real_policy_case
            result = real_policy_case(cfg, args.output, args.policy, args.updates, args.plan, args.data)
        elif args.command == "profile":
            if args.stage == "transfers":
                from .costs import transfer_profile
                result = transfer_profile(cfg, args.output, args.shape, args.warmup_copies, args.measured_copies)
            else:
                from .profile_matrix import run_matrix
                result = run_matrix(cfg, args.config, args.output)
        else:
            import torch
            torch.set_num_threads(min(2, len(os.sched_getaffinity(0))))
            from .fixtures import run_fixture
            result = run_fixture(cfg, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
