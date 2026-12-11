"""Small artifact helpers; JSON logs never retain tensor objects."""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(args, timeout=20):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return {"argv": args, "returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"argv": args, "error": str(error)}


def git_identity(root):
    root = Path(root)
    files = {}
    for directory in ("src", "configs", "scripts", "jobs", "tests"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = file_sha256(path)
    for name in ("pyproject.toml", "environment.lock.json"):
        if (root / name).is_file():
            files[name] = file_sha256(root / name)
    return {"head": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
            "status": command(["git", "-C", str(root), "status", "--porcelain"]),
            "source_files_sha256": files, "source_tree_sha256": fingerprint(files)}
