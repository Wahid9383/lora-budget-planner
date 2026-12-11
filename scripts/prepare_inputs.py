#!/usr/bin/env python3
"""Download the pinned model and datasets, then build the training and evaluation inputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lora_budget.config import configure_cache, load_config  # noqa: E402
from lora_budget.io import file_sha256, read_json  # noqa: E402


def download(cfg, settings):
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(cfg["model"]["id"], revision=cfg["model"]["revision"], token=False,
                      allow_patterns=["*.json", "*.model", "*.safetensors", "README.md"])
    files = {}
    for name, record in settings["datasets"].items():
        files[name] = {}
        for item in record["files"]:
            path = hf_hub_download(name, item["name"], repo_type="dataset", revision=record["revision"], token=False)
            if file_sha256(path) != item["lfs_sha256"]:
                raise RuntimeError(f"Checksum mismatch: {item['name']}")
            files[name][item["name"]] = path
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    args = parser.parse_args()
    settings = read_json(ROOT / "configs/evaluation.json")
    cfg = load_config(ROOT / "configs/seq512.yaml", resolved=True)
    configure_cache(cfg)
    files = download(cfg, settings)
    from lora_budget.data import prepare_data
    from lora_budget.evaluate import prepare_inputs

    for length in args.lengths:
        target = ROOT / f"artifacts/data/seq{length}"
        if not (target / "manifest.json").exists():
            prepare_data(load_config(ROOT / f"configs/seq{length}.yaml", resolved=True), target)
    target = ROOT / "artifacts/data/evaluation"
    if not target.exists():
        prepare_inputs(cfg, settings, files, target)


if __name__ == "__main__":
    main()
