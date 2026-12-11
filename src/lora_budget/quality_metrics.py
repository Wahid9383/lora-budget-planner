"""Frozen numeric scoring, uncertainty and exact sliding-window coverage."""

import math
import re
from decimal import Decimal, InvalidOperation

NUMBER = r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
MARKER_LINE = re.compile(r"^[ \t]*####[^\n]*$", re.MULTILINE)
FINAL_NUMBER = re.compile(r"[ \t]*####[ \t]*(" + NUMBER + r")[ \t]*[.!]?[ \t]*")


def normalize_number(text):
    if not re.fullmatch(NUMBER, text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
        if not value.is_finite():
            return None
        canonical = format(value, "f")
        if "." in canonical:
            canonical = canonical.rstrip("0").rstrip(".")
        return "0" if value == 0 else canonical
    except InvalidOperation:
        return None


def extract_answer(text):
    """Use the last marker line; an invalid later marker cannot be skipped."""
    lines = MARKER_LINE.findall(text)
    match = FINAL_NUMBER.fullmatch(lines[-1]) if lines else None
    return normalize_number(match.group(1)) if match else None


def flexible_last_number(text):
    values = re.findall(NUMBER, text)
    return normalize_number(values[-1]) if values else None


def score_answer(text, reference, truncated=False, context_limit=False):
    expected = extract_answer(reference)
    if expected is None:
        raise ValueError("Reference has no valid final numeric marker")
    primary, flexible = extract_answer(text), flexible_last_number(text)
    valid = not truncated and not context_limit
    return {"reference_normalized": expected, "extracted": primary, "flexible_extracted": flexible,
            "truncated": truncated, "context_limit": context_limit,
            "correct": valid and primary == expected, "flexible_correct": valid and flexible == expected}


def wilson_interval(correct, count):
    if count <= 0 or not 0 <= correct <= count:
        raise ValueError("A nonempty valid binomial count is required")
    z = 1.959963984540054
    p = correct/count
    denominator = 1+z*z/count
    center = (p+z*z/(2*count))/denominator
    radius = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/denominator
    return [0. if correct == 0 else max(0., center-radius),
            1. if correct == count else min(1., center+radius)]


def accuracy_summary(rows):
    if not rows or len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Accuracy needs nonempty, unique example rows")
    correct = sum(bool(row["correct"]) for row in rows)
    return {"examples": len(rows), "correct": correct, "accuracy": correct/len(rows),
            "wilson_95_percent_interval": wilson_interval(correct, len(rows)),
            "malformed": sum(row["extracted"] is None for row in rows),
            "truncated": sum(bool(row["truncated"]) for row in rows),
            "context_limit": sum(bool(row.get("context_limit")) for row in rows),
            "flexible_last_number_accuracy_secondary": sum(bool(row["flexible_correct"]) for row in rows)/len(rows),
            "denominator": "all input examples; malformed/context-limit/truncated outputs remain included"}


def window_plan(token_count, context, stride):
    """(begin, end, first scored global token), covering tokens 1..N-1 once."""
    if token_count < 2 or not 0 < stride < context:
        raise ValueError("Need at least two tokens and 0 < stride < context")
    previous = 1
    for begin in range(0, token_count, stride):
        end = min(begin+context, token_count)
        score_begin = max(previous, begin+1)
        if end > score_begin:
            yield begin, end, score_begin
            previous = end
        if end == token_count:
            break


def nll_summary(windows, token_count):
    if not windows:
        raise ValueError("No scored windows")
    cursor, count, nll = 1, 0, 0.
    for row in windows:
        if row["score_begin"] != cursor or row["scored_tokens"] != row["end"]-row["score_begin"]:
            raise ValueError("NLL windows overlap, leave a gap, or miscount shifted targets")
        cursor = row["end"]
        count += row["scored_tokens"]
        nll += row["nll_sum"]
    if cursor != token_count or count != token_count-1 or not math.isfinite(nll):
        raise ValueError("NLL coverage is incomplete or nonfinite")
    mean = nll/count
    return {"nll_sum": nll, "scored_tokens": count, "mean_nll": mean,
            "perplexity": math.exp(mean), "coverage": "every corpus token following the prepended BOS scored exactly once"}
