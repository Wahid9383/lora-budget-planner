import pytest

from lora_budget.costs import WorkloadKey, fit_transfer, predict_transfer, residuals


def test_analysis_changes_do_not_invalidate_measured_runtime(tmp_path):
    import lora_budget.costs as costs
    for name in costs.MEASUREMENT_SOURCES:
        (tmp_path / name).write_text("measured runtime")
    before = costs.measurement_source_hashes(tmp_path)
    (tmp_path / "planner.py").write_text("new search code")
    (tmp_path / "profile_report.py").write_text("new report code")
    assert costs.measurement_source_hashes(tmp_path) == before
    (tmp_path / "train.py").write_text("changed training graph")
    assert costs.measurement_source_hashes(tmp_path) != before


def test_directional_copy_fit_recovers_latency_and_bandwidth_on_unseen_sizes():
    latency, bandwidth = 19e-6, 11.5e9
    rows = [{"bytes": size, "blocking_seconds": latency + size / bandwidth}
            for size in (65536, 262144, 1048576, 4194304, 16777216, 67108864)]
    fitted = fit_transfer(rows)
    assert fitted["latency_seconds"] == pytest.approx(latency)
    assert fitted["effective_bytes_per_second"] == pytest.approx(bandwidth)
    holdout = [{"bytes": 5767168, "blocking_seconds": latency + 5767168 / bandwidth}]
    assert residuals(fitted, holdout)["maximum_absolute_relative_error"] < 1e-10


def test_nonnegative_copy_model_handles_a_negative_unconstrained_intercept():
    rows = [{"bytes": size, "blocking_seconds": seconds}
            for size, seconds in ((1048576, 0.001), (2097152, 0.003), (4194304, 0.007))]
    fitted = fit_transfer(rows)
    assert fitted["latency_seconds"] == 0
    assert predict_transfer(fitted, 65536) > 0
    with pytest.raises(ValueError):
        fit_transfer([rows[0], rows[0]])


def test_copy_holdout_does_not_change_fitted_coefficients():
    calibration = [{"bytes": 1024, "blocking_seconds": 1e-5},
                   {"bytes": 2048, "blocking_seconds": 2e-5}]
    fitted = fit_transfer(calibration)
    original = dict(fitted)
    error = residuals(fitted, [{"bytes": 2048, "blocking_seconds": 4e-5}])
    assert error["median_absolute_relative_error"] == pytest.approx(0.5)
    assert fitted == original


def test_workload_key_invalidates_changes_to_placement_and_shape():
    key = WorkloadKey({"uuid": "GPU-a"}, {"cpu_affinity": [0, 1]}, {"torch": "pinned"},
                      {"revision": "immutable"}, {"sequence_length": 512}, {"copy_mode": "blocking"})
    assert WorkloadKey(**key.to_dict()).digest == key.digest
    changed = {**key.to_dict(), "training": {"sequence_length": 1024}}
    assert WorkloadKey(**changed).digest != key.digest
    changed = {**key.to_dict(), "placement": {"cpu_affinity": [2, 3]}}
    assert WorkloadKey(**changed).digest != key.digest
