"""
Streamlit front end for the Balanced Bracket Validator case study.

Run from the project folder:
    streamlit run code/app.py
"""

from __future__ import annotations

import html
import random
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from validators import (CLOSERS, MATCH, OPENERS, is_balanced_replace,  # noqa: E402
                        is_balanced_stack, replacement_validate, stack_validate)

st.set_page_config(page_title="Balanced Bracket Validator", page_icon="🧮", layout="wide")

EXAMPLES = {
    "Nested – valid": "{[()()]}",
    "Real code – valid": "if (a[i] > f(x)) { y = {k: [1, 2]}; }",
    "Mismatched types": "([)]",
    "Early closing": "())(()",
    "Leftover opening": "(()(",
    "No brackets": "a + b * c",
    "Wrong order  }{": "}{",
    "Bracket inside a string": 'print("(")',
    "Empty string": "",
}

ERROR_LABEL = {
    "OK": "Balanced",
    "UNEXPECTED_CLOSE": "Unexpected closing bracket",
    "MISMATCH": "Mismatched bracket type",
    "UNCLOSED_OPEN": "Opening bracket never closed",
}


# --------------------------------------------------------------- helpers ----
def highlighted(s: str, bad: int | None, unclosed: list[int], limit: int = 3000) -> str:
    """Input string as HTML with brackets coloured and the failure marked."""
    out = []
    for i, ch in enumerate(s[:limit]):
        c = html.escape(ch) if ch != " " else "&nbsp;"
        if i == bad:
            out.append(f'<span style="background:#cf222e;color:#fff;border-radius:3px;'
                       f'padding:0 2px;font-weight:700">{c}</span>')
        elif i in unclosed:
            out.append(f'<span style="background:#ffd8a8;border-radius:3px;padding:0 2px">{c}</span>')
        elif ch in OPENERS or ch in CLOSERS:
            out.append(f'<span style="color:#1f6feb;font-weight:700">{c}</span>')
        else:
            out.append(f'<span style="color:#6e7781">{c}</span>')
    more = f'<span style="color:#6e7781"> … (+{len(s) - limit:,} chars)</span>' if len(s) > limit else ""
    return ('<div style="font-family:ui-monospace,Menlo,Consolas,monospace;font-size:1.15rem;'
            'line-height:2;word-break:break-all;padding:10px 14px;border:1px solid #d0d7de;'
            'border-radius:8px">' + ("".join(out) or "<i style='color:#6e7781'>(empty)</i>")
            + more + "</div>")


def stack_trace(s: str, limit: int = 300) -> pd.DataFrame:
    rows, stack = [], []
    for i, ch in enumerate(s):
        if ch in OPENERS:
            stack.append(ch)
            action = f"push {ch}"
        elif ch in CLOSERS:
            if not stack:
                rows.append((i, ch, "❌ nothing to close", "".join(stack) or "∅"))
                break
            top = stack.pop()
            if top != MATCH[ch]:
                stack.append(top)
                rows.append((i, ch, f"❌ {ch} cannot close {top}", "".join(stack)))
                break
            action = f"pop {top} ✓"
        else:
            continue                                     # ignored characters are not shown
        rows.append((i, ch, action, "".join(stack) or "∅"))
        if len(rows) >= limit:
            break
    else:
        rows.append(("end", "", "✅ stack empty" if not stack else f"❌ {len(stack)} left open",
                     "".join(stack) or "∅"))
    rows = [(str(i), c, a, st_) for i, c, a, st_ in rows]   # "end" row makes index text
    return pd.DataFrame(rows, columns=["index", "char", "action", "stack (bottom → top)"])


def replacement_steps(s: str, limit: int = 40) -> list[str]:
    t = "".join(ch for ch in s if ch in OPENERS + CLOSERS)
    steps = [t]
    while len(steps) <= limit:
        new = t.replace("()", "").replace("[]", "").replace("{}", "")
        if new == t:
            break
        t = new
        steps.append(t)
    return steps


def time_ms(fn, s: str, reps: int = 5) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(s)
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def make_input(family: str, n: int, rng: random.Random) -> str:
    k = n // 2
    if family == "Deeply nested  ((( … )))":
        return "(" * k + ")" * k
    if family == "Flat  ()()()…":
        return "()" * k
    if family == "Error at start  ) + (((…)))":
        return ")" + "(" * k + ")" * k
    # random balanced, all three types
    out, stack, left = [], [], k
    while left or stack:
        if left and (not stack or rng.random() < 0.5):
            b = rng.choice("([{")
            out.append(b)
            stack.append(b)
            left -= 1
        else:
            out.append({"(": ")", "[": "]", "{": "}"}[stack.pop()])
    return "".join(out)


# ------------------------------------------------------------------- UI -----
st.title("🧮 Balanced Bracket Validator")

tab_try, tab_viz, tab_tests, tab_bench, tab_how = st.tabs(
    ["🔍 Try it", "🎬 Visualizer", "✅ Test suite", "📈 Benchmark", "📘 How it works"])

# ---- Visualizer -------------------------------------------------------------
with tab_viz:
    import visualizer as V                                # code/visualizer.py

    st.write("Watch each algorithm work through an input **one step at a time**. The highlighted "
             "line of pseudocode is the one running now. Use **Play** or the **◀ ▶** buttons "
             "(or the arrow keys).")
    c1, c2 = st.columns([1, 2])
    pick = c1.selectbox("Example", list(EXAMPLES) + ["Deep nesting  ((((()))))"], index=0, key="viz_ex")
    default = "((((()))))" if pick.startswith("Deep") else EXAMPLES[pick]
    viz_s = c2.text_input("Input to visualize", value=default, key=f"viz_in_{pick}",
                          max_chars=V.MAX_LEN, help=f"Up to {V.MAX_LEN} characters so the animation stays readable.")
    mode = st.radio("Algorithm", ["Stack parser", "Repeated replacement", "Compare both side by side"],
                    horizontal=True, key="viz_mode")
    dark = (getattr(st.context.theme, "type", None) or "dark") != "light"

    if mode == "Stack parser":
        V.render("stack", viz_s, dark)
    elif mode == "Repeated replacement":
        V.render("replace", viz_s, dark)
    else:
        a, b = st.columns(2)
        with a:
            st.markdown("**Stack parser**")
            V.render("stack", viz_s, dark, narrow=True)
        with b:
            st.markdown("**Repeated replacement**")
            V.render("replace", viz_s, dark, narrow=True)
        n1, n2 = len(V.build_stack_steps(viz_s)), len(V.build_replace_steps(viz_s))
        st.caption(f"Steps needed: stack **{n1}** vs replacement **{n2}**. Try *Deep nesting* to see the "
                   "replacement method re-scanning the whole string on every pass, and *Mismatched types* "
                   "to see the stack stop early at the exact error position.")

# ---- Try it -----------------------------------------------------------------
with tab_try:
    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES["Nested – valid"]

    st.write("**Pick an example** or type your own expression below.")
    cols = st.columns(5)
    for i, (name, value) in enumerate(EXAMPLES.items()):
        if cols[i % 5].button(name, width="stretch", key=f"ex{i}"):
            st.session_state.text = value

    s = st.text_area("Expression", key="text", height=90,
                     help="Only ( ) [ ] { } count as brackets; everything else is ignored.")

    sr = stack_validate(s)
    rr = replacement_validate(s)

    st.markdown(highlighted(s, sr.position if not sr.balanced else None, sr.unclosed),
                unsafe_allow_html=True)
    st.caption("🔵 bracket · 🟥 first failure · 🟧 opened but never closed")

    left, right = st.columns(2)
    with left:
        st.subheader("Stack parser")
        if sr.balanced:
            st.success("✅ Balanced")
        else:
            st.error(f"❌ {ERROR_LABEL[sr.error]} at index **{sr.position}**")
            st.write(sr.message)
        a, b = st.columns(2)
        a.metric("Characters examined", f"{sr.steps:,}", help="Stops early at the first error")
        b.metric("Max nesting depth", sr.max_depth)
    with right:
        st.subheader("Repeated replacement")
        if rr.balanced:
            st.success("✅ Balanced")
        else:
            st.error("❌ Unbalanced (cannot say where)")
            st.write(f"Got stuck on: `{rr.residue[:80]}{'…' if len(rr.residue) > 80 else ''}`")
        a, b = st.columns(2)
        a.metric("Characters scanned", f"{rr.steps:,}", help="Filter + 3 replace() scans per pass")
        b.metric("Passes", rr.passes)

    if sr.balanced != rr.balanced:                       # should never happen
        st.warning("The two methods disagree – this would be a bug.")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Stack, step by step** (ignored characters hidden)")
        st.dataframe(stack_trace(s), hide_index=True, width="stretch", height=320)
    with c2:
        st.markdown("**Replacement, pass by pass**")
        steps = replacement_steps(s)
        lines = [f"start : {steps[0] or '∅'}"] + [
            f"pass {i:<2}: {t or '∅ (empty → balanced)'}" for i, t in enumerate(steps[1:], 1)]
        if len(steps) > 1 and steps[-1]:
            lines.append("no pair left to remove → unbalanced")
        elif len(steps) == 1 and steps[0]:
            lines.append("no adjacent pair to remove → unbalanced")
        st.code("\n".join(lines)[:4000], language=None)

# ---- Test suite ----------------------------------------------------------------
with tab_tests:
    import tests as T                                     # code/tests.py

    st.write("The 25 hand-checkable cases from the report. Expected answers were worked out by "
             "hand; the table shows what each method actually returned.")
    rows = []
    for cid, cat, s_, exp_bal, exp_err, exp_pos in T.CASES:
        r1, r2 = stack_validate(s_), replacement_validate(s_)
        ok = (r1.balanced == exp_bal and r1.error == exp_err and r1.position == exp_pos
              and r2.balanced == exp_bal)
        shown = s_ if len(s_) <= 40 else f"{s_[:12]}… ({len(s_):,} chars)"
        rows.append({"ID": cid, "Category": cat, "Input": shown,
                     "Expected": "balanced" if exp_bal else f"{exp_err} @ {exp_pos}",
                     "Stack": "balanced" if r1.balanced else f"{r1.error} @ {r1.position}",
                     "Replacement": "balanced" if r2.balanced else "unbalanced",
                     "Result": "✅ PASS" if ok else "❌ FAIL"})
    df = pd.DataFrame(rows)
    passed = (df["Result"] == "✅ PASS").sum()
    st.metric("Hand-checked cases passed", f"{passed} / {len(df)}")
    st.dataframe(df, hide_index=True, width="stretch", height=420)

    st.divider()
    st.markdown("**Heavier checks** – compare both methods against an independent grammar-based checker.")
    c1, c2 = st.columns(2)
    if c1.button("Run exhaustive check (all 2,015,539 strings up to length 8, ~5 s)"):
        import itertools
        with st.spinner("Checking every string…"):
            total = bad = bal = 0
            for L in range(9):
                for tup in itertools.product("()[]{}", repeat=L):
                    x = "".join(tup)
                    ref = T.reference_balanced(x)
                    total += 1
                    bal += ref
                    bad += not (is_balanced_stack(x) == is_balanced_replace(x) == ref)
        (c1.success if bad == 0 else c1.error)(
            f"{total:,} strings checked · {bal:,} balanced · **{bad} disagreements**")
    if c2.button("Run 20,000 random strings"):
        rng = random.Random(2025)
        alphabet = "()[]{}()[]{}ab <>\"'"
        bad = 0
        for _ in range(20_000):
            x = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
            bad += not (is_balanced_stack(x) == is_balanced_replace(x) == T.reference_balanced(x))
        (c2.success if bad == 0 else c2.error)(f"20,000 random strings · **{bad} disagreements**")

# ---- Benchmark ----------------------------------------------------------------
with tab_bench:
    st.markdown("#### Run it live")
    c1, c2 = st.columns([2, 1])
    family = c1.selectbox("Input type", ["Deeply nested  ((( … )))", "Flat  ()()()…",
                                         "Random balanced (3 types)", "Error at start  ) + (((…)))"])
    max_n = c2.select_slider("Largest size n", [2_000, 4_000, 8_000, 16_000, 32_000], value=16_000)
    if st.button("▶ Run benchmark", type="primary"):
        rng = random.Random(2025)
        sizes, n = [], 1_000
        while n <= max_n:
            sizes.append(n)
            n *= 2
        data, bar = [], st.progress(0.0)
        for i, n in enumerate(sizes):
            x = make_input(family, n, rng)
            data.append({"n": n, "Stack parser": time_ms(is_balanced_stack, x),
                         "Repeated replacement": time_ms(is_balanced_replace, x, reps=3)})
            bar.progress((i + 1) / len(sizes))
        bar.empty()
        res = pd.DataFrame(data)
        long = res.melt("n", var_name="Method", value_name="ms")
        long["ms"] = long["ms"].clip(lower=1e-4)
        chart = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("n:Q", scale=alt.Scale(type="log", nice=False), title="input length n (log)"),
            y=alt.Y("ms:Q", scale=alt.Scale(type="log"), title="time in ms (log)"),
            color=alt.Color("Method:N", scale=alt.Scale(range=["#d1495b", "#1f6feb"])),
            tooltip=["Method", "n", alt.Tooltip("ms", format=".4f")])
        st.altair_chart(chart, width="stretch")
        res["Replacement ÷ stack"] = (res["Repeated replacement"] / res["Stack parser"]).round(1)
        st.dataframe(res.style.format({"Stack parser": "{:.4f} ms", "Repeated replacement": "{:.3f} ms",
                                       "Replacement ÷ stack": "×{:,.1f}"}),
                     hide_index=True, width="stretch")
        st.caption("On a log–log chart, a slope of 1 means O(n) and a slope of 2 means O(n²). "
                   "Try 'Deeply nested' to see replacement curve upwards, and 'Flat' to see them tie.")

    st.divider()
    st.markdown("#### Full results from the report (n up to 64,000)")
    csv = ROOT / "results" / "benchmark_results.csv"
    if csv.exists():
        full = pd.read_csv(csv)
        biggest = full[full["n"] >= full["n"].max() - 50][
            ["family", "stack_ms", "replace_ms", "speedup", "replace_passes"]]
        st.dataframe(biggest.rename(columns={
            "family": "Input family", "stack_ms": "Stack (ms)", "replace_ms": "Replacement (ms)",
            "speedup": "Replacement ÷ stack", "replace_passes": "Passes"}),
            hide_index=True, width="stretch")
        g = ROOT / "results" / "graphs"
        a, b = st.columns(2)
        a.image(str(g / "runtime_worst_case.png"), width="stretch")
        b.image(str(g / "runtime_by_family.png"), width="stretch")
    else:
        st.info("Run `python code/benchmark.py` to generate the full results.")

# ---- How it works ---------------------------------------------------------------
with tab_how:
    a, b = st.columns(2)
    with a:
        st.markdown("""
#### Stack parser
1. Read the string left to right.
2. Opening bracket → **push** it.
3. Closing bracket → the stack must not be empty, and the **top must match**. Pop it.
4. At the end the stack must be **empty**.

Stops at the first error and knows exactly where it is.
""")
        st.code("for ch in s:\n    if ch in '([{': stack.append(ch)\n    elif ch in ')]}':\n"
                "        if not stack or stack.pop() != MATCH[ch]:\n            return False\n"
                "return not stack", language="python")
    with b:
        st.markdown("""
#### Repeated replacement
1. Keep only the bracket characters.
2. Delete every `()`, `[]`, `{}`.
3. Repeat until nothing changes.
4. Balanced **only if nothing is left**.

Short to write, but deep nesting needs one pass per level.
""")
        st.code("while True:\n    new = t.replace('()','').replace('[]','').replace('{}','')\n"
                "    if new == t: break\n    t = new\nreturn t == ''", language="python")

    st.markdown("#### Comparison")
    st.table(pd.DataFrame({
        "": ["Worst-case time", "Best-case time", "Extra memory", "Stops early on error",
             "Says where the error is"],
        "Stack parser": ["O(n)", "O(1)", "O(depth)", "Yes", "Yes"],
        "Repeated replacement": ["O(n²)", "O(n)", "O(n)", "No", "No"],
    }).set_index(""))
    g = ROOT / "results" / "graphs"
    if (g / "stack_trace.png").exists():
        a, b = st.columns(2)
        a.image(str(g / "stack_trace.png"), width="stretch")
        b.image(str(g / "replacement_trace.png"), width="stretch")
    st.success("**Recommendation:** use the stack parser. It is always linear, fails fast, and "
               "reports the exact error position.")
