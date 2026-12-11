"""
Step-by-step algorithm visualizer for the Streamlit app.

build_stack_steps(s) / build_replace_steps(s) turn an input into a list of
"frames". Each frame says which pseudocode line is running, what every
character looks like, what the stack (or the pass history) holds, and a
plain-English explanation. render() plays the frames in an HTML/JS player
with Play / Pause / Step controls.
"""

from __future__ import annotations

import json

import streamlit.components.v1 as components

from validators import CLOSERS, MATCH, OPENERS

BRACKETS = OPENERS + CLOSERS
CLOSE_OF = {v: k for k, v in MATCH.items()}   # '(' -> ')'
MAX_LEN = 60          # keep the animation readable

STACK_CODE = [
    "for i, ch in enumerate(s):",
    "    if ch in '([{':",
    "        stack.push(ch)",
    "    elif ch in ')]}':",
    "        if stack is empty: return ERROR",
    "        top = stack.pop()",
    "        if top != MATCH[ch]: return ERROR",
    "    # any other character: skip",
    "return BALANCED if stack is empty else ERROR",
]

REPLACE_CODE = [
    "t = only the bracket characters of s",
    "repeat:",
    "    new = t.replace('()', '')",
    "    new = new.replace('[]', '')",
    "    new = new.replace('{}', '')",
    "    if new == t: break      # nothing removed",
    "    t = new",
    "return BALANCED if t == '' else UNBALANCED",
]


# ------------------------------------------------------------ stack frames ---
def build_stack_steps(s: str) -> list[dict]:
    state = ["todo"] * len(s)           # todo|ignored|open|matched|current|error|unclosed
    stack: list[tuple[str, int]] = []
    frames: list[dict] = []
    work = 0

    def snap(line, ptr, msg, status="run", cur=None, popped=None):
        cells = []
        for i, ch in enumerate(s):
            st = state[i]
            if i == cur and st not in ("error",):
                st = "current" if st == "todo" else st
            cells.append({"c": ch, "s": st})
        frames.append({"line": line, "ptr": ptr, "cells": cells, "msg": msg, "status": status,
                       "side": {"kind": "stack", "items": [[c, i] for c, i in stack], "popped": popped},
                       "work": f"characters examined: {work}"})

    snap(-1, -1, "Start with an <b>empty stack</b>. We will read the string one character at a time, left to right.")
    for i, ch in enumerate(s):
        work += 1
        if ch in OPENERS:
            snap(1, i, f"Read <code>s[{i}] = '{ch}'</code>. It is an <b>opening</b> bracket.", cur=i)
            stack.append((ch, i))
            state[i] = "open"
            snap(2, i, f"<b>Push</b> <code>'{ch}'</code> onto the stack. It waits there until its partner arrives. "
                       f"Stack depth is now {len(stack)}.")
        elif ch in CLOSERS:
            snap(3, i, f"Read <code>s[{i}] = '{ch}'</code>. It is a <b>closing</b> bracket, so it must close "
                       f"the <b>most recent</b> unclosed opener, which is the top of the stack.", cur=i)
            if not stack:
                state[i] = "error"
                snap(4, i, f"The stack is <b>empty</b>: nothing is open, so <code>'{ch}'</code> has nothing to close. "
                           f"<b>Unbalanced: unexpected closing bracket at index {i}.</b> We stop immediately and "
                           f"skip the remaining {len(s) - i - 1} character(s).", "err")
                return frames
            top, ti = stack.pop()
            snap(5, i, f"<b>Pop</b> the top of the stack: <code>'{top}'</code> (opened at index {ti}). "
                       f"Now compare it with <code>'{ch}'</code>.", cur=i, popped=[top, ti, ch])
            if top != MATCH[ch]:
                state[i] = "error"
                state[ti] = "error"
                snap(6, i, f"<code>'{top}'</code> cannot be closed by <code>'{ch}'</code>; it needs "
                           f"<code>'{CLOSE_OF[top]}'</code>. "
                           f"<b>Unbalanced: mismatched type at index {i}.</b> We stop immediately.", "err",
                     popped=[top, ti, ch, "bad"])
                return frames
            state[i] = state[ti] = "matched"
            snap(6, i, f"<code>'{top}'</code> and <code>'{ch}'</code> are the same type, so they <b>match</b> ✓ "
                       f"(indices {ti} and {i}).", "good", popped=[top, ti, ch, "ok"])
        else:
            state[i] = "ignored"
            snap(7, i, f"Read <code>s[{i}] = '{ch}'</code>. It is not a bracket, so we <b>skip</b> it.", cur=i)
    if stack:
        for _, ti in stack:
            state[ti] = "unclosed"
        snap(8, -1, f"End of string, but the stack still holds <b>{len(stack)}</b> opener(s) that were never closed. "
                    f"<b>Unbalanced:</b> the first one was opened at index {stack[0][1]}.", "err")
    else:
        snap(8, -1, "End of string and the stack is <b>empty</b>: every opener found its partner in the right "
                    f"order. <b>Balanced ✓</b> (one pass, {work} characters examined).", "ok")
    return frames


# ------------------------------------------------------ replacement frames ---
def _pair_positions(t: str, pair: str) -> list[int]:
    """Indices removed by t.replace(pair, ''), i.e. non-overlapping, left to right."""
    out, i = [], 0
    while True:
        j = t.find(pair, i)
        if j < 0:
            return out
        out += [j, j + 1]
        i = j + 2


def build_replace_steps(s: str) -> list[dict]:
    frames: list[dict] = []
    history: list[str] = []
    work = 0

    def cells_of(t, marks=(), status="todo"):
        return [{"c": ch, "s": "remove" if k in marks else status} for k, ch in enumerate(t)]

    def snap(line, t, msg, status="run", marks=(), cell_status="todo"):
        frames.append({"line": line, "ptr": -1, "cells": cells_of(t, marks, cell_status), "msg": msg,
                       "status": status, "side": {"kind": "history", "items": list(history)},
                       "work": f"characters scanned: {work:,}"})

    raw = [{"c": ch, "s": "todo" if ch in BRACKETS else "ignored"} for ch in s]
    frames.append({"line": -1, "ptr": -1, "cells": raw, "msg": "The original input. Grey characters are not "
                   "brackets.", "status": "run", "side": {"kind": "history", "items": []},
                   "work": "characters scanned: 0"})
    t = "".join(ch for ch in s if ch in BRACKETS)
    work += len(s)
    history.append(t or "∅")
    snap(0, t, f"First <b>throw away every non-bracket character</b>. That leaves <code>{t or '∅ (empty)'}</code> "
               f"({len(t)} characters).")
    p = 0
    while True:
        p += 1
        snap(1, t, f"<b>Pass {p}</b> starts. We will delete every adjacent matching pair in the string.")
        new = t
        for line, pair in ((2, "()"), (3, "[]"), (4, "{}")):
            marks = _pair_positions(new, pair)
            work += len(new)
            if marks:
                snap(line, new, f"Scan for <code>{pair}</code>: found <b>{len(marks) // 2}</b> adjacent pair(s) "
                                f"(red). Delete them.", marks=marks)
                new = new.replace(pair, "")
                snap(line, new, f"After deleting <code>{pair}</code>: <code>{new or '∅ (empty)'}</code>")
            else:
                snap(line, new, f"Scan for <code>{pair}</code>: none are next to each other, so nothing changes.")
        if new == t:
            snap(5, t, f"Pass {p} removed <b>nothing</b>, so the string cannot shrink any further. Stop.",
                 status="run")
            break
        removed = len(t) - len(new)
        t = new
        history.append(t or "∅")
        snap(6, t, f"Pass {p} removed {removed} characters. Keep the shorter string and <b>go round again</b>. "
                   f"Notice that we re-scan the <b>whole</b> remaining string every pass.")
        if p >= 40:
            snap(6, t, "(Animation stopped after 40 passes. A deeper input just keeps going the same way.)", "err")
            return frames
    if t == "":
        snap(7, t, f"The string became <b>empty</b>: every bracket was removed as part of a matching pair. "
                   f"<b>Balanced ✓</b>, after {p} passes and {work:,} characters scanned.", "ok")
    else:
        snap(7, t, f"Stuck with <code>{t}</code>, which has no adjacent matching pair. <b>Unbalanced.</b> "
                   f"Replacement cannot tell you <i>where</i> the error is, only that one exists.",
             "err", cell_status="leftover")
    return frames


# ------------------------------------------------------------------ player ---
TEMPLATE = r"""
<!doctype html><html><head><meta charset="utf-8"><style>
:root{--bg:#ffffff;--panel:#f6f8fa;--bd:#d0d7de;--fg:#1f2328;--mut:#656d76;--hl:#fff3b0;--hlbd:#e3b341;
 --blue:#1f6feb;--blueb:#ddf4ff;--green:#1a7f37;--greenb:#dafbe1;--red:#cf222e;--redb:#ffebe9;--orb:#ffe2b5;--codebg:#f6f8fa}
.dark{--bg:#0e1117;--panel:#161b22;--bd:#30363d;--fg:#e6edf3;--mut:#8b949e;--hl:#3d3418;--hlbd:#bb8009;
 --blue:#58a6ff;--blueb:#0c2d6b;--green:#3fb950;--greenb:#12331d;--red:#f85149;--redb:#4a1416;--orb:#5a3a0a;--codebg:#161b22}
*{box-sizing:border-box}
body{margin:0;font-family:"Source Sans Pro",-apple-system,Segoe UI,sans-serif;background:transparent;color:var(--fg)}
.wrap{border:1px solid var(--bd);border-radius:12px;padding:14px;background:var(--bg)}
.ctrl{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
button{background:var(--panel);color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:6px 12px;
 font-size:14px;cursor:pointer}
button:hover{border-color:var(--blue)} button.play{background:var(--blue);color:#fff;border-color:var(--blue);min-width:86px}
.count{margin-left:auto;color:var(--mut);font-size:13px;font-variant-numeric:tabular-nums}
input[type=range]{accent-color:var(--blue)}
.speed{display:flex;align-items:center;gap:6px;color:var(--mut);font-size:13px}
.bar{height:4px;background:var(--panel);border-radius:2px;margin-bottom:14px;overflow:hidden}
.bar>div{height:100%;background:var(--blue);transition:width .15s}
.strip{display:flex;flex-wrap:wrap;gap:3px;min-height:62px;padding:16px 4px 2px;position:relative}
.cell{width:28px;text-align:center;position:relative}
.ch{height:32px;line-height:30px;border:1.5px solid var(--bd);border-radius:6px;font-family:ui-monospace,Menlo,Consolas,monospace;
 font-size:17px;font-weight:700;transition:all .2s;background:var(--bg)}
.ix{font-size:10px;color:var(--mut);margin-top:2px;font-family:ui-monospace,Menlo,monospace}
.s-ignored .ch{color:var(--mut);opacity:.45;font-weight:400;border-style:dashed}
.s-open .ch{background:var(--blueb);border-color:var(--blue);color:var(--blue)}
.s-matched .ch{background:var(--greenb);border-color:var(--green);color:var(--green)}
.s-current .ch{background:var(--hl);border-color:var(--hlbd);transform:translateY(-3px)}
.s-error .ch{background:var(--red);border-color:var(--red);color:#fff}
.s-unclosed .ch{background:var(--orb);border-color:#d4a72c}
.s-remove .ch{background:var(--redb);border-color:var(--red);color:var(--red);text-decoration:line-through}
.s-leftover .ch{background:var(--redb);border-color:var(--red);color:var(--red)}
.ptr{position:absolute;top:-17px;left:50%;transform:translateX(-50%);color:var(--hlbd);font-size:13px}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:12px;margin-top:10px}
@media (max-width:640px){.grid{grid-template-columns:1fr}}
.code{background:var(--codebg);border:1px solid var(--bd);border-radius:10px;padding:8px 0;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px}
.ln{padding:3px 12px;white-space:pre;border-left:3px solid transparent;color:var(--mut);transition:background .15s}
.ln b{display:inline-block;width:18px;color:var(--mut);font-weight:400;opacity:.6}
.ln.on{background:var(--hl);border-left-color:var(--hlbd);color:var(--fg);font-weight:600}
.side{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:10px;min-height:200px;display:flex;flex-direction:column}
.side h4{margin:0 0 8px;font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.tower{flex:1;display:flex;flex-direction:column-reverse;align-items:center;gap:4px;justify-content:flex-start;overflow:hidden}
.box{width:120px;height:28px;border:1.5px solid var(--blue);background:var(--blueb);border-radius:6px;display:flex;
 align-items:center;justify-content:space-between;padding:0 10px;font-family:ui-monospace,Menlo,monospace;font-weight:700}
.box.new{animation:pop .25s}
.popped{display:flex;align-items:center;justify-content:center;gap:10px;margin-bottom:10px;padding:6px;border-radius:8px;border:1px dashed var(--bd)}
.popped .box{width:84px}
.popped.ok{border-color:var(--green)} .popped.ok .box{border-color:var(--green);background:var(--greenb)}
.popped.bad{border-color:var(--red)} .popped.bad .box{border-color:var(--red);background:var(--redb)}
.vs{font-size:12px;color:var(--mut)} .popped.ok .vs{color:var(--green)} .popped.bad .vs{color:var(--red);font-weight:700}
.cur{width:34px;height:28px;line-height:26px;text-align:center;border:1.5px solid var(--hlbd);background:var(--hl);border-radius:6px;font-family:ui-monospace,Menlo,monospace;font-weight:700}
.box small{font-weight:400;color:var(--mut);font-size:11px}
.box.top{box-shadow:0 0 0 2px var(--hlbd)}
.base{width:140px;border-top:3px solid var(--mut);margin-top:2px}
.empty{color:var(--mut);font-size:13px;margin:auto}
.hist{font-family:ui-monospace,Menlo,monospace;font-size:13px;display:flex;flex-direction:column;gap:4px;overflow:auto}
.hist div{padding:3px 8px;border-radius:6px;background:var(--bg);border:1px solid var(--bd);word-break:break-all}
.hist span{color:var(--mut);font-size:11px;margin-right:6px}
@keyframes pop{from{transform:scale(.6);opacity:0}to{transform:none;opacity:1}}
.msg{margin-top:12px;padding:10px 14px;border-radius:10px;border:1px solid var(--bd);background:var(--panel);font-size:15px;line-height:1.45;min-height:48px}
.msg code{background:var(--bg);border:1px solid var(--bd);border-radius:4px;padding:0 4px;font-size:13.5px}
.msg.ok{background:var(--greenb);border-color:var(--green)} .msg.err{background:var(--redb);border-color:var(--red)}
.msg.good{border-color:var(--green)}
.work{margin-top:6px;font-size:12px;color:var(--mut);text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--mut);margin-top:6px}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:4px;vertical-align:-1px;border:1.5px solid}
</style></head><body class="__THEME__"><div class="wrap">
<div class="ctrl">
 <button id="first" title="Start (Home)">⏮</button><button id="prev" title="Back (←)">◀ Back</button>
 <button id="play" class="play">▶ Play</button><button id="next" title="Next (→)">Next ▶</button>
 <button id="last" title="End (End)">⏭</button>
 <label class="speed">speed <input id="spd" type="range" min="1" max="10" value="5"></label>
 <span class="count" id="count"></span>
</div>
<div class="bar"><div id="prog"></div></div>
<div class="strip" id="strip"></div>
<div class="legend">__LEGEND__</div>
<div class="grid"><div class="code" id="code"></div><div class="side"><h4 id="sideh"></h4><div id="side" style="flex:1;display:flex;flex-direction:column"></div></div></div>
<div class="msg" id="msg"></div><div class="work" id="work"></div>
</div>
<script>
const F=__FRAMES__, CODE=__CODE__;
let k=0, timer=null, prevLen=0;
const $=id=>document.getElementById(id);
$("code").innerHTML=CODE.map((l,i)=>`<div class="ln" id="l${i}"><b>${i+1}</b>${l.replace(/&/g,"&amp;").replace(/</g,"&lt;")}</div>`).join("");
function esc(c){return c===" "?"&nbsp;":c.replace(/&/g,"&amp;").replace(/</g,"&lt;")}
function draw(){
 const f=F[k];
 $("strip").innerHTML=f.cells.length?f.cells.map((c,i)=>`<div class="cell s-${c.s}">${i===f.ptr?'<div class="ptr">▼</div>':''}<div class="ch">${esc(c.c)}</div><div class="ix">${i}</div></div>`).join("")
   :'<div class="empty">(empty string)</div>';
 document.querySelectorAll(".ln").forEach(e=>e.classList.remove("on"));
 if(f.line>=0) $("l"+f.line).classList.add("on");
 if(f.side.kind==="stack"){
  $("sideh").textContent="Stack (top is highlighted)";
  const it=f.side.items, grew=it.length>prevLen; prevLen=it.length;
  const p=f.side.popped;
  const pop=p?`<div class="popped ${p[3]||''}"><span class="box">${esc(p[0])}<small>idx ${p[1]}</small></span>
     <span class="vs">${p[3]==='ok'?'matches':p[3]==='bad'?'does NOT match':'vs'}</span><span class="cur">${esc(p[2])}</span></div>`:'';
  $("side").innerHTML=pop+(it.length?`<div class="tower"><div class="base"></div>${it.map((x,j)=>`<div class="box ${j===it.length-1?'top':''} ${grew&&j===it.length-1?'new':''}">${esc(x[0])}<small>idx ${x[1]}</small></div>`).join("")}</div>`
   :'<div class="tower"><div class="base"></div><div class="empty">empty</div></div>');
 }else{
  $("sideh").textContent="String after each pass";
  $("side").innerHTML='<div class="hist">'+f.side.items.map((x,j)=>`<div><span>${j===0?'start':'pass '+j}</span>${esc(x)}</div>`).join("")+'</div>';
 }
 $("msg").className="msg "+f.status; $("msg").innerHTML=f.msg; $("work").textContent=f.work;
 $("count").textContent=`step ${k+1} / ${F.length}`;
 $("prog").style.width=((k+1)/F.length*100)+"%";
}
function go(n){const t=Math.max(0,Math.min(F.length-1,n));if(t<k)prevLen=999;k=t;draw();if(k===F.length-1)stop();}
function delay(){return 2200/ $("spd").value}
function tick(){go(k+1);if(timer)timer=setTimeout(tick,delay())}
function stop(){clearTimeout(timer);timer=null;$("play").textContent="▶ Play"}
function play(){if(k===F.length-1)k=-1;$("play").textContent="⏸ Pause";timer=setTimeout(tick,50)}
$("play").onclick=()=>timer?stop():play();
$("next").onclick=()=>{stop();go(k+1)}; $("prev").onclick=()=>{stop();go(k-1)};
$("first").onclick=()=>{stop();go(0)}; $("last").onclick=()=>{stop();go(F.length-1)};
document.addEventListener("keydown",e=>{if(e.key==="ArrowRight"){stop();go(k+1)}else if(e.key==="ArrowLeft"){stop();go(k-1)}
 else if(e.key===" "){e.preventDefault();timer?stop():play()}});
draw();
</script></body></html>
"""

LEGENDS = {
    "stack": [("var(--hlbd)", "var(--hl)", "reading now"), ("var(--blue)", "var(--blueb)", "on the stack"),
              ("var(--green)", "var(--greenb)", "matched"), ("var(--red)", "var(--red)", "error"),
              ("#d4a72c", "var(--orb)", "never closed")],
    "replace": [("var(--bd)", "var(--bg)", "bracket"), ("var(--red)", "var(--redb)", "about to be deleted / left over")],
}


def render(kind: str, s: str, dark: bool = True, narrow: bool = False) -> None:
    """narrow=True for half-width columns: the panels stack vertically, so the frame is taller."""
    frames = build_stack_steps(s) if kind == "stack" else build_replace_steps(s)
    code = STACK_CODE if kind == "stack" else REPLACE_CODE
    legend = "".join(f'<span><i style="border-color:{b};background:{f}"></i>{t}</span>'
                     for b, f, t in LEGENDS[kind])
    page = (TEMPLATE.replace("__FRAMES__", json.dumps(frames))
            .replace("__CODE__", json.dumps(code))
            .replace("__LEGEND__", legend)
            .replace("__THEME__", "dark" if dark else ""))
    width = 330 if narrow else 700
    rows = 1 + (len(s) * 31) // width
    components.html(page, height=(800 if narrow else 470) + 52 * rows, scrolling=False)
