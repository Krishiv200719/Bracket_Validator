"""
Balanced Bracket Validator - Case Study No. 10 (DSA II, Sprint II)

Two approaches to deciding whether the brackets (), [] and {} in a string
are properly nested and matched:

  1. stack_validate        - single left-to-right scan with a stack.
                             O(n) time, O(n) auxiliary space (O(d) where d = max depth).
  2. replacement_validate  - repeatedly delete adjacent "()", "[]", "{}" pairs
                             until nothing changes. O(n^2) worst-case time.

Assumptions (see the design document, section 2):
  * Only the six characters ( ) [ ] { } are brackets. Every other character
    (letters, digits, spaces, quotes, angle brackets, Unicode) is ignored.
  * Brackets inside string literals or comments are NOT treated specially:
    the validator works on raw text, not on tokens of a particular language.
  * The empty string, and any string with no brackets, is balanced.
  * Input must be a str. Anything else raises TypeError (it is never guessed at).
  * Positions are 0-based character indices into the ORIGINAL string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

OPENERS = "([{"
CLOSERS = ")]}"
MATCH = {")": "(", "]": "[", "}": "{"}
BRACKETS = frozenset(OPENERS + CLOSERS)

# Error kinds reported by the stack validator.
OK = "OK"
UNEXPECTED_CLOSE = "UNEXPECTED_CLOSE"   # closer with an empty stack, e.g. ")("
MISMATCH = "MISMATCH"                   # closer of the wrong type, e.g. "([)]"
UNCLOSED_OPEN = "UNCLOSED_OPEN"         # leftover opener at end of input, e.g. "(()"


@dataclass
class StackResult:
    balanced: bool
    error: str = OK
    position: Optional[int] = None      # 0-based index of the first failure
    message: str = "balanced"
    unclosed: list[int] = field(default_factory=list)  # all leftover opener positions
    max_depth: int = 0
    steps: int = 0                      # characters examined (work counter)


@dataclass
class ReplacementResult:
    balanced: bool
    passes: int = 0                     # outer-loop iterations
    residue: str = ""                   # what was left when no pair could be removed
    steps: int = 0                      # characters scanned by str.replace (work counter)


def _check_type(s: object) -> None:
    if not isinstance(s, str):
        raise TypeError(f"expected str, got {type(s).__name__}")


# --------------------------------------------------------------------------- #
# Approach 1: stack-based parser
# --------------------------------------------------------------------------- #
def stack_validate(s: str) -> StackResult:
    """Scan once; push openers, pop on each closer and require a type match.

    Stops at the first error (early exit), so invalid input is often
    rejected well before the end of the string.
    """
    _check_type(s)
    stack: list[tuple[str, int]] = []    # (bracket, index) pairs
    max_depth = 0
    steps = 0

    for i, ch in enumerate(s):
        steps += 1
        if ch in OPENERS:
            stack.append((ch, i))
            if len(stack) > max_depth:
                max_depth = len(stack)
        elif ch in CLOSERS:
            if not stack:
                return StackResult(False, UNEXPECTED_CLOSE, i,
                                   f"unexpected '{ch}' at index {i}: nothing is open",
                                   max_depth=max_depth, steps=steps)
            top, top_i = stack.pop()
            if top != MATCH[ch]:
                return StackResult(False, MISMATCH, i,
                                   f"'{ch}' at index {i} does not match "
                                   f"'{top}' opened at index {top_i}",
                                   max_depth=max_depth, steps=steps)
        # any other character is ignored

    if stack:
        unclosed = [idx for _, idx in stack]
        first_ch, first_i = stack[0]
        return StackResult(False, UNCLOSED_OPEN, first_i,
                           f"'{first_ch}' opened at index {first_i} is never closed "
                           f"({len(stack)} unclosed in total)",
                           unclosed=unclosed, max_depth=max_depth, steps=steps)

    return StackResult(True, max_depth=max_depth, steps=steps)


# --------------------------------------------------------------------------- #
# Approach 2: repeated string replacement
# --------------------------------------------------------------------------- #
def replacement_validate(s: str) -> ReplacementResult:
    """Strip non-brackets, then delete adjacent matching pairs until stable.

    A string is balanced exactly when this process reaches the empty string.
    Each pass costs O(len) and removes at least one pair, so the worst case
    (deep nesting such as "((((...))))") needs n/2 passes: O(n^2) total.
    It cannot exit early and cannot report WHERE the error is.
    """
    _check_type(s)
    t = "".join(ch for ch in s if ch in BRACKETS)
    steps = len(s)                       # the filtering scan
    passes = 0
    while True:
        passes += 1
        steps += 3 * len(t)              # three replace() scans per pass (upper bound)
        new = t.replace("()", "").replace("[]", "").replace("{}", "")
        if new == t:
            break
        t = new
    return ReplacementResult(t == "", passes, t, steps)


# --------------------------------------------------------------------------- #
# Plain boolean wrappers (used for timing so result objects don't skew numbers)
# --------------------------------------------------------------------------- #
def is_balanced_stack(s: str) -> bool:
    stack = []
    push, pop = stack.append, stack.pop
    for ch in s:
        if ch in OPENERS:
            push(ch)
        elif ch in CLOSERS:
            if not stack or pop() != MATCH[ch]:
                return False
    return not stack


def is_balanced_replace(s: str) -> bool:
    t = "".join(ch for ch in s if ch in BRACKETS)
    while True:
        new = t.replace("()", "").replace("[]", "").replace("{}", "")
        if new == t:
            return t == ""
        t = new


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:] or ["{[()()]}", "([)]", "(()", ")(", "no brackets"]:
        r = stack_validate(arg)
        q = replacement_validate(arg)
        print(f"{arg!r:20} stack={r.balanced!s:5} ({r.message}) | "
              f"replace={q.balanced!s:5} passes={q.passes} residue={q.residue!r}")
