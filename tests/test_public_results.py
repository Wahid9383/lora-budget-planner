"""Public-result integrity must reject corrupted evidence and false replicates."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("public_results", Path(__file__).resolve().parents[1] / "scripts/reproduce_paper_results.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def test_corrupted_evidence_is_rejected(tmp_path):
    payload = tmp_path / "raw.csv"
    payload.write_bytes(b"timing\n1.25\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"raw.csv": {"sha256": hashlib.sha256(payload.read_bytes()).hexdigest()}}}))
    release.verify_bundle(tmp_path)
    payload.write_bytes(b"timing\n0.25\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        release.verify_bundle(tmp_path)


def test_aliases_share_measurements_and_not_extra_replicates():
    processes = {str(i): {"study": "s", "budget": "tight", "repetition": str(i), "seconds_per_update": str(1+i/10)} for i in range(5)}
    cell = {"study": "s", "budget": "tight", "status": "passed", "record_ids": "4;3;2;1;0"}
    values = release.cell_measurements(cell, processes)
    assert len(values) == 5
    assert release.paired_ratio(values, values) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="Five distinct"):
        release.cell_measurements({**cell, "record_ids": "0;0;1;2;3"}, processes)


def test_separate_budgets_cannot_be_pooled():
    processes = {str(i): {"study": "s", "budget": "loose" if i == 4 else "tight", "repetition": str(i)} for i in range(5)}
    cell = {"study": "s", "budget": "tight", "status": "passed", "record_ids": "0;1;2;3;4"}
    with pytest.raises(ValueError, match="boundary"):
        release.cell_measurements(cell, processes)


def test_infeasible_cells_have_no_invented_measurements():
    cell = {"status": "no_measured_feasible_tuning_candidate", "record_ids": ""}
    assert release.cell_measurements(cell, {}) == []
    with pytest.raises(ValueError, match="infeasible"):
        release.cell_measurements({**cell, "record_ids": "made-up-run"}, {})
