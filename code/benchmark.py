"""
Benchmark: stack parser vs repeated string replacement.

Five input families, chosen to separate the two algorithms' behaviour:

  deep_nested    "(((...)))"                worst case for replacement: n/2 passes
  flat           "()()()...()"              best case for replacement: 2 passes
  random_mixed   random balanced, 3 types    nesting depth grows ~ sqrt(n)
  code_like      realistic source text       ~70% non-bracket chars, depth <= 6
  early_error    ")" + deep_nested           stack exits at index 0; replacement can't

For each family and size n we record:
  * median wall-clock time of the boolean validators (timeit, best-effort stable)
  * peak extra memory (tracemalloc)
  * machine-independent work counters (characters examined / scanned)
  * replacement passes, stack max depth

It also draws the two explanatory diagrams (stack trace, replacement trace).

Writes results/benchmark_results.csv and every graph in results/graphs/.
Run:  python code/benchmark.py
"""

from __future__ import annotations

import csv
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from validators import (CLOSERS, MATCH, OPENERS, is_balanced_replace,
                        is_balanced_stack, replacement_validate, stack_validate)

RESULTS = ROOT / "results"
FIG = RESULTS / "graphs"
FIG.mkdir(parents=True, exist_ok=True)

SIZES = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000]
SEED = 2025


# ---------------------------------------------------------------- inputs ----
def deep_nested(n: int) -> str:
    k = n // 2
    return "(" * k + ")" * k


def flat(n: int) -> str:
    return "()" * (n // 2)


def random_mixed(n: int, rng: random.Random) -> str:
    """Uniform-ish random balanced string: at each step open or close at random."""
    out, stack, pairs_left = [], [], n // 2
    while pairs_left or stack:
        if pairs_left and (not stack or rng.random() < 0.5):
            b = rng.choice("([{")
            out.append(b)
            stack.append(b)
            pairs_left -= 1
        else:
            out.append({"(": ")", "[": "]", "{": "}"}[stack.pop()])
    return "".join(out)


def code_like(n: int, rng: random.Random) -> str:
    """Balanced text that looks like source code: identifiers, operators and
    shallow nesting (depth <= 6), roughly 30% brackets."""
    words = ["x", "foo", "a", "i", "+", "*", "=", ",", " ", " ", "1", "obj.k", ";"]
    out, stack = [], []
    while sum(map(len, out)) < n:
        r = rng.random()
        if r < 0.15 and len(stack) < 6:
            b = rng.choice("([{")
            out.append(b)
            stack.append(b)
        elif r < 0.30 and stack:
            out.append({"(": ")", "[": "]", "{": "}"}[stack.pop()])
        else:
            out.append(rng.choice(words))
    out.extend({"(": ")", "[": "]", "{": "}"}[b] for b in reversed(stack))
    return "".join(out)


def early_error(n: int) -> str:
    return ")" + deep_nested(n - 1)


FAMILIES = {
    "deep_nested": lambda n, rng: deep_nested(n),
    "flat": lambda n, rng: flat(n),
    "random_mixed": random_mixed,
    "code_like": code_like,
    "early_error": lambda n, rng: early_error(n),
}


# ------------------------------------------------------------- measuring ----
def time_it(fn, s: str, budget: float = 0.6, max_reps: int = 25) -> float:
    """Median of repeated runs; fewer reps for slow cases. Returns milliseconds."""
    samples = []
    start = time.perf_counter()
    while len(samples) < max_reps and (len(samples) < 3 or time.perf_counter() - start < budget):
        t0 = time.perf_counter()
        fn(s)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples) * 1000


def peak_mem(fn, s: str) -> int:
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    fn(s)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak - base


def main() -> None:
    rng = random.Random(SEED)
    rows = []
    for fam, gen in FAMILIES.items():
        for n in SIZES:
            s = gen(n, rng)
            st, rp = stack_validate(s), replacement_validate(s)
            assert is_balanced_stack(s) == is_balanced_replace(s) == st.balanced == rp.balanced
            row = {
                "family": fam, "n": len(s), "balanced": st.balanced,
                "stack_ms": round(time_it(is_balanced_stack, s), 6),
                "replace_ms": round(time_it(is_balanced_replace, s), 6),
                "stack_peak_bytes": peak_mem(is_balanced_stack, s),
                "replace_peak_bytes": peak_mem(is_balanced_replace, s),
                "stack_steps": st.steps, "replace_steps": rp.steps,
                "replace_passes": rp.passes, "stack_max_depth": st.max_depth,
            }
            row["speedup"] = round(row["replace_ms"] / row["stack_ms"], 2)
            rows.append(row)
            print(f"{fam:13} n={len(s):6}  stack={row['stack_ms']:9.3f} ms  "
                  f"replace={row['replace_ms']:10.3f} ms  passes={rp.passes:6}  "
                  f"x{row['speedup']}")

    with open(RESULTS / "benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print_slopes(rows)
    make_figures(rows)
    draw_diagrams()


def print_slopes(rows: list[dict]) -> None:
    """Least-squares slope of log(time) vs log(n): ~1 means linear, ~2 quadratic.
    Fitted on all sizes and on the large sizes only (n >= 8,000), where fixed
    per-call overheads matter less and the asymptotic trend shows through."""
    import math

    def slope(d: list[dict], key: str) -> float:
        xs = [math.log(r["n"]) for r in d]
        ys = [math.log(max(r[key], 1e-9)) for r in d]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

    lines = ["Fitted growth exponent k in time ~ n^k (log-log least squares)",
             "all = all sizes; large = n >= 8,000 only", "",
             f"{'family':14}{'stack(all)':>11}{'stack(large)':>13}{'repl(all)':>11}{'repl(large)':>13}"]
    for fam in FAMILIES:
        d_all = [r for r in rows if r["family"] == fam]
        d_big = [r for r in d_all if r["n"] >= 7_999]
        lines.append(f"{fam:14}{slope(d_all, 'stack_ms'):11.2f}{slope(d_big, 'stack_ms'):13.2f}"
                     f"{slope(d_all, 'replace_ms'):11.2f}{slope(d_big, 'replace_ms'):13.2f}")
    print("\n".join(lines))


# --------------------------------------------------------------- figures ----
def make_figures(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    STACK_C, REPL_C = "#1f6feb", "#d1495b"
    fams = list(FAMILIES)
    by = {f: [r for r in rows if r["family"] == f] for f in fams}

    # Fig 1: runtime vs n, deep_nested (worst case) - log-log
    fig, ax = plt.subplots(figsize=(6.4, 4))
    d = by["deep_nested"]
    ns = [r["n"] for r in d]
    ax.loglog(ns, [r["stack_ms"] for r in d], "o-", color=STACK_C, label="Stack parser")
    ax.loglog(ns, [r["replace_ms"] for r in d], "s-", color=REPL_C, label="Repeated replacement")
    # reference slopes anchored at the largest point (where asymptotics dominate)
    s1, r1 = d[-1]["stack_ms"], d[-1]["replace_ms"]
    ax.loglog(ns, [s1 * n / ns[-1] for n in ns], ":", color=STACK_C, alpha=.6, label="reference slope 1  (O(n))")
    ax.loglog(ns, [r1 * (n / ns[-1]) ** 2 for n in ns], ":", color=REPL_C, alpha=.6, label="reference slope 2  (O(n²))")
    ax.set_xlabel("input length n (characters)")
    ax.set_ylabel("median time (ms, log scale)")
    ax.set_title("Worst case: deeply nested input '((( … )))'")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "runtime_worst_case.png")
    plt.close(fig)

    # Fig 2: runtime at the largest n across all families (grouped bars, log y)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    nmax = max(SIZES)
    xs = range(len(fams))
    st = [next(r for r in by[f] if abs(r["n"] - nmax) < 50)["stack_ms"] for f in fams]
    rp = [next(r for r in by[f] if abs(r["n"] - nmax) < 50)["replace_ms"] for f in fams]
    w = 0.38
    ax.bar([x - w / 2 for x in xs], st, w, color=STACK_C, label="Stack parser")
    ax.bar([x + w / 2 for x in xs], rp, w, color=REPL_C, label="Repeated replacement")
    ax.set_yscale("log")
    ax.set_xticks(list(xs), [f.replace("_", "\n") for f in fams])
    ax.set_ylabel("median time (ms, log scale)")
    ax.set_title(f"Runtime by input family at n ≈ {nmax:,}")
    for x, a, b in zip(xs, st, rp):
        ax.text(x + w / 2, b * 1.15, f"×{b / a:,.0f}" if b / a >= 10 else f"×{b / a:.2f}",
                ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "runtime_by_family.png")
    plt.close(fig)

    # Fig 3: machine-independent work (characters scanned) vs n, all families
    fig, ax = plt.subplots(figsize=(6.4, 4))
    styles = {"deep_nested": "o", "flat": "^", "random_mixed": "D", "code_like": "v", "early_error": "x"}
    for f in fams:
        ax.loglog([r["n"] for r in by[f]], [r["replace_steps"] for r in by[f]],
                  marker=styles[f], color=REPL_C, alpha=.85, lw=1, ms=4, label=f"replace · {f}")
    for f in ["deep_nested", "early_error"]:
        ax.loglog([r["n"] for r in by[f]], [max(r["stack_steps"], 1) for r in by[f]],
                  marker=styles[f], color=STACK_C, lw=1, ms=4, label=f"stack · {f}")
    ax.set_xlabel("input length n")
    ax.set_ylabel("characters examined (log scale)")
    ax.set_title("Work done: characters examined / scanned")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "work_done.png")
    plt.close(fig)

    # Fig 4: peak auxiliary memory, deep_nested and code_like
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for f, ls in [("deep_nested", "-"), ("code_like", "--")]:
        ax.loglog([r["n"] for r in by[f]], [max(r["stack_peak_bytes"], 1) / 1024 for r in by[f]],
                  "o" + ls, color=STACK_C, label=f"Stack · {f}")
        ax.loglog([r["n"] for r in by[f]], [max(r["replace_peak_bytes"], 1) / 1024 for r in by[f]],
                  "s" + ls, color=REPL_C, label=f"Replacement · {f}")
    ax.set_xlabel("input length n")
    ax.set_ylabel("peak extra memory (KiB, log scale)")
    ax.set_title("Auxiliary memory (tracemalloc peak)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "memory.png")
    plt.close(fig)

    # Fig 5: replacement passes vs n (explains the quadratic behaviour)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for f in fams:
        ax.loglog([r["n"] for r in by[f]], [r["replace_passes"] for r in by[f]],
                  marker=styles[f], lw=1, label=f)
    ax.set_xlabel("input length n")
    ax.set_ylabel("passes of the replace loop (log scale)")
    ax.set_title("Why replacement is quadratic: passes grow with nesting depth")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "replacement_passes.png")
    plt.close(fig)
    print(f"figures written to {FIG}")


# ------------------------------------------------------------ diagrams ----
# Explanatory diagrams (not measurements): stack contents per character, and
# the string after each replacement pass.
STACK_C, OK_C, BAD_C = "#1f6feb", "#2da44e", "#cf222e"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def trace(s: str):
    """Yield (char, stack_after, status) per character, stopping at the first error."""
    stack = []
    for i, ch in enumerate(s):
        if ch in OPENERS:
            stack.append(ch)
            yield ch, list(stack), "push"
        elif ch in CLOSERS:
            if not stack:
                yield ch, list(stack), "error"
                return
            top = stack.pop()
            if top != MATCH[ch]:
                stack.append(top)
                yield ch, list(stack), "error"
                return
            yield ch, list(stack), "pop"
    yield "end", list(stack), "ok" if not stack else "error"


def draw_trace(ax, s: str, title: str) -> None:
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch
    steps = list(trace(s))
    cell = 0.62
    for x, (ch, st, status) in enumerate(steps):
        colour = {"push": STACK_C, "pop": "#6e7781", "ok": OK_C, "error": BAD_C}[status]
        ax.text(x, -0.9, ch if ch != "end" else "END", ha="center", va="center",
                fontsize=12, family="monospace", fontweight="bold", color=colour)
        ax.text(x, -1.5, status, ha="center", va="center", fontsize=7.5, color=colour)
        for level, b in enumerate(st):
            ax.add_patch(FancyBboxPatch((x - cell / 2, level * 0.75), cell, 0.62,
                                        boxstyle="round,pad=0.02", fc="#ddf4ff", ec=STACK_C, lw=1))
            ax.text(x, level * 0.75 + 0.31, b, ha="center", va="center",
                    fontsize=11, family="monospace")
        if status == "error":
            ax.add_patch(plt.Rectangle((x - 0.45, -1.85), 0.9, max(len(st), 1) * 0.75 + 2.1,
                                       fill=False, ec=BAD_C, lw=1.6, ls="--"))
    ax.set_xlim(-0.7, 7 - 0.3)          # same scale in every panel
    ax.set_ylim(-2.0, 3.3)
    ax.axhline(-0.1, color="#8c959f", lw=0.8)
    ax.set_title(title, fontsize=10, loc="left")
    ax.axis("off")


def draw_diagrams() -> None:
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6))
    draw_trace(axes[0], "{[()]}", "Valid  \"{[()]}\" - stack empty at END → balanced")
    draw_trace(axes[1], "([)]", "Mismatch  \"([)]\" - ')' meets '[' on top → fail at index 2")
    draw_trace(axes[2], "(()", "Leftover opening  \"(()\" - '(' from index 0 left on stack → fail")
    fig.suptitle("Stack parser: stack contents after each character (bottom → top)",
                 fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(FIG / "stack_trace.png", dpi=150)
    plt.close(fig)

    # Replacement trace
    examples = ["((({})))", "([{}])", "{[()]}", "([)]"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.axis("off")
    y = 0
    for s in examples:
        t, passes = s, [s]
        while True:
            new = t.replace("()", "").replace("[]", "").replace("{}", "")
            if new == t:
                break
            t = new
            passes.append(t if t else "∅ (empty)")
        verdict = "balanced" if t == "" else f"stuck at '{t}' → unbalanced"
        ax.text(0, y, f"{s:10}", family="monospace", fontsize=11, fontweight="bold", va="center")
        ax.text(0.2, y, "  →  ".join(passes[1:]) if len(passes) > 1 else "(no pair removable)",
                family="monospace", fontsize=10, va="center")
        ax.text(0.98, y, f"{len(passes)} pass{'es' if len(passes) > 1 else ''} · {verdict}", ha="right", va="center",
                fontsize=8.5, color=OK_C if t == "" else BAD_C)
        y -= 1
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_title("Repeated replacement: string after each pass (the final pass only confirms no change)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "replacement_trace.png", dpi=150)
    plt.close(fig)
    print("diagrams written to", FIG)


if __name__ == "__main__":
    main()
