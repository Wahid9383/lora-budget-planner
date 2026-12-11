#!/usr/bin/env python3
"""Rebuild the locked environment (requires network and Conda)."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


def run(argv, env):
    subprocess.run([str(arg) for arg in argv], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conda", default="conda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "environment.lock.json").read_text())
    runtime, venv, cache = root / ".python-runtime", root / ".venv", root / "cache"
    env = os.environ.copy()
    env["CONDA_PKGS_DIRS"] = str(cache / "conda")
    env["PIP_CACHE_DIR"] = str(cache / "pip")
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    with tempfile.TemporaryDirectory(prefix="lora-budget-") as temporary:
        explicit = Path(temporary) / "runtime.txt"
        explicit.write_text("@EXPLICIT\n" + "\n".join(lock["runtime"]["explicit_urls"]) + "\n")
        if not (runtime / "bin/python").exists():
            run([args.conda, "create", "--yes", "--prefix", runtime, "--file", explicit], env)
        version = subprocess.check_output([str(runtime / "bin/python"), "-c", "import platform; print(platform.python_version())"], text=True).strip()
        if version != lock["python"]:
            raise RuntimeError(f"Runtime version mismatch: {version}")
        if not (venv / "bin/python").exists():
            run([runtime / "bin/python", "-m", "venv", venv], env)
        actual_base = subprocess.check_output([str(venv / "bin/python"), "-c", "import sys; print(sys.base_prefix)"], text=True).strip()
        if Path(actual_base).resolve() != runtime.resolve():
            raise RuntimeError("Existing virtual environment uses a different Python runtime")
        requirements = Path(temporary) / "requirements.txt"
        requirements.write_text("\n".join(lock["pip"]["requirements"]) + "\n")
        run([venv / "bin/python", "-m", "pip", "install", "-r", requirements,
             "--index-url", lock["pip"]["index_url"], "--extra-index-url", lock["pip"]["extra_index_url"]], env)
        run([venv / "bin/python", "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", root], env)
        run([venv / "bin/python", "-m", "pip", "check"], env)


if __name__ == "__main__":
    main()
