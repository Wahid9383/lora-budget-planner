import math

import pytest

from lora_budget.quality_metrics import (accuracy_summary, extract_answer, flexible_last_number,
    nll_summary, normalize_number, score_answer, wilson_interval, window_plan)


@pytest.mark.parametrize("text,answer", [("reason 7\n#### 1,234.00", "1234"),
    ("#### -0.00", "0"), ("#### +.50!", "0.5"), ("#### 0.125", "0.125"),
    ("#### 1\ncorrection\n#### -2.", "-2"), ("2 + 3 = 5", None),
    ("#### $3", None), ("#### 12,34", None), ("#### 3 apples", None),
    ("#### 4\n#### unknown", None), ("#### __import__('os').system('echo x')", None)])
def test_primary_answer_rule_is_safe_strict_and_uses_last_marker(text, answer):
    assert extract_answer(text) == answer


def test_numeric_normalization_does_not_evaluate_expressions():
    for value in ("1/2", "1+2", "NaN", "Infinity", "1e3", "1,2", "1_000"):
        assert normalize_number(value) is None
    assert normalize_number("-1,234.500") == "-1234.5"
    assert normalize_number("123456789012345678901234567890.000") == "123456789012345678901234567890"
    assert flexible_last_number("unmarked final answer 123") == "123"


def test_truncated_or_context_limited_outputs_cannot_be_scored_correct():
    assert score_answer("#### 3", "reference\n#### 3.00")["correct"]
    assert not score_answer("#### 3", "#### 3", truncated=True)["correct"]
    assert not score_answer("#### 3", "#### 3", context_limit=True)["correct"]
    assert not score_answer("unmarked 3", "#### 3")["correct"]
    assert score_answer("unmarked 3", "#### 3")["flexible_correct"]


def test_accuracy_keeps_malformed_truncated_and_context_limited_in_denominator():
    rows = [{"row_id": i, "correct": i == 0, "extracted": "1" if i < 2 else None,
             "truncated": i == 1, "context_limit": i == 2, "flexible_correct": i < 2} for i in range(3)]
    result = accuracy_summary(rows)
    assert result["accuracy"] == 1/3 and result["examples"] == 3
    assert result["malformed"] == result["truncated"] == result["context_limit"] == 1
    assert result["flexible_last_number_accuracy_secondary"] == 2/3
    with pytest.raises(ValueError):
        accuracy_summary(rows+[rows[0]])


def test_wilson_interval_handles_zero_and_all_correct_without_false_certainty():
    a, b = wilson_interval(0, 100), wilson_interval(100, 100)
    assert a[0] == 0 and 0 < a[1] < .1
    assert .9 < b[0] < 1 and b[1] == 1
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


@pytest.mark.parametrize("length,context,stride", [(2, 8, 4), (7, 8, 4), (8, 8, 4),
    (9, 8, 4), (30, 8, 4), (2049, 2048, 512), (230003, 2048, 512)])
def test_sliding_windows_score_each_shifted_target_exactly_once(length, context, stride):
    spans = list(window_plan(length, context, stride))
    assert [i for _, end, start in spans for i in range(start, end)] == list(range(1, length))
    assert all(end-begin <= context and start > begin for begin, end, start in spans)
    windows = [{"begin": begin, "end": end, "score_begin": start,
                "scored_tokens": end-start, "nll_sum": 2.*(end-start)} for begin, end, start in spans]
    result = nll_summary(windows, length)
    assert result["scored_tokens"] == length-1 and result["mean_nll"] == 2
    assert result["perplexity"] == math.exp(2)


def test_perplexity_aggregates_nll_and_tokens_and_refuses_gaps_or_overlap():
    rows = [{"end": 6, "score_begin": 1, "scored_tokens": 5, "nll_sum": 5.},
            {"end": 8, "score_begin": 6, "scored_tokens": 2, "nll_sum": 6.}]
    assert nll_summary(rows, 8)["perplexity"] == pytest.approx(math.exp(11/7))
    assert nll_summary(rows, 8)["perplexity"] != pytest.approx((math.exp(1)+math.exp(3))/2)
    with pytest.raises(ValueError):
        nll_summary([{**rows[0], "score_begin": 2}, rows[1]], 8)
    with pytest.raises(ValueError):
        nll_summary(rows[:-1], 8)
