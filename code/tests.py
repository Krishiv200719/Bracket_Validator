"""
Tests for both validators.

  1. 25 hand-checkable cases (listed below): verdict, error kind, first-failure position.
  2. Invalid (non-str) inputs must raise TypeError.
  3. Exhaustive check: every string over "()[]{}" up to length 8 (2,015,539 strings)
     is checked by both validators and by an independent reference
     (a recursive-descent grammar checker). All three must agree.
  4. Random differential test: 20,000 random strings (length 0-40, alphabet
     includes non-bracket characters).

Writes:
  results/test_results.csv   - one row per hand-checkable case
  results/test_summary.txt   - pass/fail counts for every stage

Run:  python code/tests.py
"""

from __future__ import annotations

import csv
import itertools
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from validators import BRACKETS, MATCH, replacement_validate, stack_validate

# --------------------------------------------------------------------------- #
# Hand-checkable test cases
# Each case: (id, category, input, expected_balanced, expected_error, expected_position)
# expected_error / expected_position describe the STACK validator's first-failure
# report (0-based index). Replacement is checked on the verdict only, because it
# cannot locate errors.
# --------------------------------------------------------------------------- #
CASES = [
    # id   category            input                     bal    error               pos
    ("T01", "boundary",        "",                       True,  "OK",               None),
    ("T02", "bracket-free",    "a + b * c",              True,  "OK",               None),
    ("T03", "simple",          "()",                     True,  "OK",               None),
    ("T04", "multi-type",      "()[]{}",                 True,  "OK",               None),
    ("T05", "nested",          "{[()]}",                 True,  "OK",               None),
    ("T06", "nested",          "((((()))))",             True,  "OK",               None),
    ("T07", "realistic",       "if (a[i] > f(x)) { y = {k: [1, 2]}; }",
                                                          True,  "OK",               None),
    ("T08", "mismatched",      "([)]",                   False, "MISMATCH",         2),
    ("T09", "mismatched",      "(]",                     False, "MISMATCH",         1),
    ("T10", "mismatched",      "{[(])}",                 False, "MISMATCH",         3),
    ("T11", "early-closing",   ")(",                     False, "UNEXPECTED_CLOSE", 0),
    ("T12", "early-closing",   "())(()",                 False, "UNEXPECTED_CLOSE", 2),
    ("T13", "early-closing",   "a)",                     False, "UNEXPECTED_CLOSE", 1),
    ("T14", "leftover-open",   "(()",                    False, "UNCLOSED_OPEN",    0),
    ("T15", "leftover-open",   "{[",                     False, "UNCLOSED_OPEN",    0),
    ("T16", "leftover-open",   "()(",                    False, "UNCLOSED_OPEN",    2),
    ("T17", "boundary",        "(",                      False, "UNCLOSED_OPEN",    0),
    ("T18", "boundary",        "]",                      False, "UNEXPECTED_CLOSE", 0),
    ("T19", "ignored-chars",   "<a>(b)",                 True,  "OK",               None),
    ("T20", "ignored-chars",   "print(\"(\")",           False, "UNCLOSED_OPEN",    5),
    ("T21", "unicode",         "α(β[γ]{δ})ω",            True,  "OK",               None),
    ("T22", "trap: counts ok", "[(])",                   False, "MISMATCH",         2),
    ("T23", "trap: counts ok", "}{",                     False, "UNEXPECTED_CLOSE", 0),
    ("T24", "long nested",     "(" * 5000 + ")" * 5000,  True,  "OK",               None),
    ("T25", "long, late error","(" * 5000 + ")" * 4999 + "]",
                                                          False, "MISMATCH",         9999),
]

# Inputs that are not strings: both validators must raise TypeError.
INVALID_INPUTS = [None, 123, ["(", ")"], b"()"]

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def reference_balanced(s: str) -> bool:
    """Independent oracle: recursive descent on the grammar
         S -> empty | ( S ) S | [ S ] S | { S } S
    Uses neither a stack data structure nor string replacement."""
    t = [c for c in s if c in BRACKETS]
    n = len(t)

    def parse(i: int) -> int:            # returns index after a maximal S, or -1
        while i < n and t[i] in "([{":
            j = parse(i + 1)
            if j == -1 or j >= n or MATCH.get(t[j]) != t[i]:
                return -1
            i = j + 1
        return i

    sys.setrecursionlimit(max(10_000, n + 100))
    return parse(0) == n


def show(s: str, limit: int = 40) -> str:
    return s if len(s) <= limit else f"{s[:12]}... ({len(s)} chars)"


def main() -> int:
    log: list[str] = []
    failures = 0

    # 1. hand-checkable cases ------------------------------------------------
    rows = []
    for cid, cat, s, exp_bal, exp_err, exp_pos in CASES:
        st = stack_validate(s)
        rp = replacement_validate(s)
        ok = (st.balanced == exp_bal and st.error == exp_err
              and st.position == exp_pos and rp.balanced == exp_bal)
        failures += not ok
        rows.append({
            "id": cid, "category": cat, "input": show(s),
            "expected": "balanced" if exp_bal else "unbalanced",
            "expected_error": exp_err,
            "expected_position": "" if exp_pos is None else exp_pos,
            "stack_verdict": "balanced" if st.balanced else "unbalanced",
            "stack_error": st.error,
            "stack_position": "" if st.position is None else st.position,
            "stack_message": st.message,
            "replace_verdict": "balanced" if rp.balanced else "unbalanced",
            "replace_passes": rp.passes,
            "replace_residue": show(rp.residue, 20),
            "result": "PASS" if ok else "FAIL",
        })
    with open(RESULTS / "test_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    passed = sum(r["result"] == "PASS" for r in rows)
    log.append(f"[1] Hand-checkable cases:  {passed}/{len(rows)} passed")
    for r in rows:
        if r["result"] == "FAIL":
            log.append(f"    FAIL {r['id']}: {r}")

    # 2. invalid input types ---------------------------------------------------
    ok_types = 0
    for bad in INVALID_INPUTS:
        raised = 0
        for fn in (stack_validate, replacement_validate):
            try:
                fn(bad)
            except TypeError:
                raised += 1
        ok_types += raised == 2
    failures += len(INVALID_INPUTS) - ok_types
    log.append(f"[2] Non-str inputs raise TypeError: {ok_types}/{len(INVALID_INPUTS)}")

    # 3. exhaustive agreement ---------------------------------------------------
    total = disagree = n_bal = 0
    for length in range(0, 9):
        for tup in itertools.product("()[]{}", repeat=length):
            s = "".join(tup)
            ref = reference_balanced(s)
            a = stack_validate(s).balanced
            b = replacement_validate(s).balanced
            total += 1
            n_bal += ref
            if not (a == b == ref):
                disagree += 1
                if disagree <= 5:
                    log.append(f"    DISAGREE {s!r}: stack={a} replace={b} ref={ref}")
    failures += disagree
    log.append(f"[3] Exhaustive (all strings over ()[]{{}} of length 0-8): "
               f"{total:,} strings, {n_bal:,} balanced, {disagree} disagreements")

    # 4. random differential ----------------------------------------------------
    rng = random.Random(2025)
    alphabet = "()[]{}()[]{}ab <>\"'"
    rand_total, rand_dis = 20_000, 0
    for _ in range(rand_total):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        ref = reference_balanced(s)
        if not (stack_validate(s).balanced == replacement_validate(s).balanced == ref):
            rand_dis += 1
    failures += rand_dis
    log.append(f"[4] Random differential (seed 2025): {rand_total:,} strings, "
               f"{rand_dis} disagreements")

    log.append("")
    log.append("ALL CHECKS PASSED" if failures == 0 else f"{failures} FAILURES")
    text = "\n".join(log)
    (RESULTS / "test_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
