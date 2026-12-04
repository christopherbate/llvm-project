#!/usr/bin/env python3
"""Generate a self-contained, offline interactive HTML explorer & analytics
report from an MLIR IR History JSON Lines log (`.mlir-history.jsonl`).

Uses only the Python standard library and embeds the entire compressed history
payload inside a single HTML file that requires no web server or external CDN.
"""

from __future__ import annotations

import argparse
import base64
import collections
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any

DIALECT_OP_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.[a-zA-Z_][a-zA-Z0-9_.]*")
KNOWN_DIALECT_EXCLUDES = {"e", "E"}


def prettify_name(raw: str) -> str:
    s = raw.replace("(anonymous namespace)::", "")
    s = s.replace("mlir::detail::", "").replace("mlir::", "")
    lt = s.find("<")
    if lt != -1 and len(s) > 40:
        gt = s.rfind(">")
        if gt > lt:
            s = s[:lt] + s[gt + 1 :]
    return s


def apply_hunks(lines: list[str], hunks: list[dict[str, Any]]) -> None:
    for h in reversed(hunks):
        start = min(int(h.get("start", 0)), len(lines))
        del_count = int(h.get("del", 0))
        end = min(start + del_count, len(lines))
        lines[start:end] = list(h.get("ins", []))


def count_dialects(lines: list[str]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for line in lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("//"):
            continue
        # Strip inline comment and string literals before scanning op names.
        code = stripped.split("//", 1)[0]
        code = re.sub(r'"(?:\\.|[^"\\])*"', "", code)
        for m in DIALECT_OP_RE.finditer(code):
            dialect = m.group(1)
            if dialect in KNOWN_DIALECT_EXCLUDES:
                continue
            # Skip float exponents or decimal fragments.
            start = m.start()
            if start > 0 and code[start - 1].isdigit():
                continue
            counts[dialect] += 1
    return dict(counts)


def load_and_analyze(path: Path) -> dict[str, Any]:
    header: dict[str, Any] = {}
    footer: dict[str, Any] = {}
    events: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                if footer:
                    break
                raise ValueError(
                    f"Invalid JSON at line {line_no} of {path}: {exc}"
                ) from exc

            rtype = rec.get("type")
            if rtype == "header":
                header = rec
            elif rtype == "footer":
                footer = rec
            elif rtype in ("initial", "pass_begin", "frame"):
                if "name" in rec:
                    rec["pretty_name"] = prettify_name(rec["name"])
                if "detail" in rec:
                    rec["pretty_detail"] = prettify_name(rec["detail"])
                events.append(rec)

    if not events:
        raise ValueError(f"IR history log '{path}' contains no events")

    # Precompute dialect lowering river snapshots at initial + pass boundaries
    # and aggregate pass/pattern hotspot tables.
    cur_lines: list[str] = []
    dialect_timeline: list[dict[str, Any]] = []
    dialect_totals: collections.Counter[str] = collections.Counter()

    pass_stack: list[int] = []
    passes: list[dict[str, Any]] = []
    action_to_pass: dict[int, int] = {}
    pattern_stats: dict[str, dict[str, Any]] = {}

    for idx, ev in enumerate(events):
        etype = ev.get("type")
        if etype == "initial":
            cur_lines = ev.get("ir", "").splitlines()
            d_counts = count_dialects(cur_lines)
            dialect_totals.update(d_counts)
            dialect_timeline.append(
                {
                    "event_idx": idx,
                    "label": "initial",
                    "symbol": "",
                    "num_ops": ev.get("num_ops", 0),
                    "num_lines": len(cur_lines),
                    "dialects": d_counts,
                }
            )
        elif etype == "pass_begin":
            p_idx = len(passes)
            label = ev.get("pretty_detail") or ev.get("pretty_name") or ev.get("name", "pass")
            anchor_path = ev.get("anchor_path")
            if not anchor_path:
                root_op = events[0].get("root_op", "builtin.module") if events else "builtin.module"
                op_name = ev.get("op_name", root_op)
                sym = ev.get("symbol", "")
                if op_name == root_op and not sym:
                    anchor_path = [{"op": root_op}]
                else:
                    entry: dict[str, Any] = {"op": op_name}
                    if sym:
                        entry["symbol"] = sym
                    anchor_path = [{"op": root_op}, entry]
            passes.append(
                {
                    "index": p_idx,
                    "label": label,
                    "name": ev.get("pretty_name", label),
                    "symbol": ev.get("symbol", ""),
                    "op_name": ev.get("op_name", ""),
                    "anchor_path": anchor_path,
                    "begin_idx": idx,
                    "end_idx": idx,
                    "rewrites": 0,
                    "skipped_attempts": 0,
                    "duration_us": 0,
                    "op_delta": 0,
                    "line_delta": 0,
                    "children": [],
                }
            )
            action_to_pass[int(ev.get("action_id", -1))] = p_idx
            pass_stack.append(p_idx)
            ev["pass_idx"] = p_idx
        elif etype == "frame":
            mutated = bool(ev.get("mutated", False))
            if mutated:
                if ev.get("encoding") == "keyframe":
                    cur_lines = ev.get("ir", "").splitlines()
                else:
                    apply_hunks(cur_lines, ev.get("hunks", []))

            kind = ev.get("kind", "")
            aid = int(ev.get("action_id", -1))
            if kind == "pass":
                p_idx = action_to_pass.get(aid, pass_stack[-1] if pass_stack else -1)
                ev["pass_idx"] = p_idx
                if p_idx >= 0:
                    p = passes[p_idx]
                    p["end_idx"] = idx
                    p["duration_us"] = int(ev.get("duration_us", 0))
                    p["skipped_attempts"] += int(ev.get("skipped_attempts", 0))
                    if mutated:
                        p["rewrites"] += 1
                        st = ev.get("stats", {})
                        p["op_delta"] += int(st.get("op_delta", 0))
                        p["line_delta"] += int(st.get("line_delta", 0))
                    if p_idx in pass_stack:
                        pass_stack.remove(p_idx)
                    # Sample dialect mix at each pass that actually changed IR.
                    if p["rewrites"] > 0:
                        d_counts = count_dialects(cur_lines)
                        dialect_totals.update(d_counts)
                        dialect_timeline.append(
                            {
                                "event_idx": idx,
                                "label": p["label"],
                                "symbol": p["symbol"],
                                "num_ops": ev.get("stats", {}).get("num_ops", 0),
                                "num_lines": len(cur_lines),
                                "dialects": d_counts,
                            }
                        )
            else:
                p_idx = pass_stack[-1] if pass_stack else -1
                ev["pass_idx"] = p_idx
                if p_idx >= 0 and mutated:
                    p = passes[p_idx]
                    p["rewrites"] += 1
                    p["end_idx"] = idx
                    p["children"].append(idx)
                    st = ev.get("stats", {})
                    p["op_delta"] += int(st.get("op_delta", 0))
                    p["line_delta"] += int(st.get("line_delta", 0))

                if mutated:
                    key = f"{kind}:{ev.get('pretty_name', ev.get('name', ''))}"
                    ps = pattern_stats.setdefault(
                        key,
                        {
                            "kind": kind,
                            "name": ev.get("pretty_name", ev.get("name", "")),
                            "tag": ev.get("tag", ""),
                            "hits": 0,
                            "skipped": 0,
                            "duration_us": 0,
                            "op_delta": 0,
                            "line_delta": 0,
                            "first_event_idx": idx,
                        },
                    )
                    ps["hits"] += 1
                    ps["skipped"] += int(ev.get("skipped_attempts", 0))
                    ps["duration_us"] += int(ev.get("duration_us", 0))
                    st = ev.get("stats", {})
                    ps["op_delta"] += int(st.get("op_delta", 0))
                    ps["line_delta"] += int(st.get("line_delta", 0))

    # Keep top 9 dialects + "other" for clean stacked area rendering.
    top_dialects = [d for d, _ in dialect_totals.most_common(9)]

    return {
        "header": header,
        "footer": footer,
        "events": events,
        "passes": passes,
        "dialect_timeline": dialect_timeline,
        "top_dialects": top_dialects,
        "pattern_stats": sorted(
            pattern_stats.values(), key=lambda x: (-x["hits"], -x["duration_us"])
        ),
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f111a;
    --bg-alt: #161926;
    --bg-card: #1c2030;
    --bg-pill: #262c42;
    --border: #2c334d;
    --fg: #d5ddf8;
    --fg-muted: #7f8bb3;
    --fg-bright: #f4f7ff;
    --accent: #7aa2f7;
    --accent-pattern: #7dcfff;
    --accent-fold: #e0af68;
    --accent-dce: #f7768e;
    --accent-conv: #bb9af7;
    --accent-iter: #73daca;
    --ins-bg: rgba(115, 218, 202, 0.14);
    --ins-fg: #9ece6a;
    --del-bg: rgba(247, 118, 142, 0.14);
    --del-fg: #f7768e;
    --syn-comment: #6c779e;
    --syn-string: #9ece6a;
    --syn-number: #ff9e64;
    --syn-ssa: #7dcfff;
    --syn-symbol: #e0af68;
    --syn-block: #bb9af7;
    --syn-dialect: #7aa2f7;
    --syn-op: #b4f9f8;
    --syn-type: #73daca;
    --syn-attr: #ff9e64;
    --syn-keyword: #bb9af7;
    --mono: ui-monospace, "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  body.light {
    --bg: #f7f8fc;
    --bg-alt: #eef1f8;
    --bg-card: #ffffff;
    --bg-pill: #e2e7f4;
    --border: #d0d7e8;
    --fg: #242938;
    --fg-muted: #626d8a;
    --fg-bright: #0d111a;
    --accent: #2563eb;
    --accent-pattern: #0284c7;
    --accent-fold: #b45309;
    --accent-dce: #dc2626;
    --accent-conv: #7c3aed;
    --accent-iter: #0d9488;
    --ins-bg: rgba(22, 163, 74, 0.12);
    --ins-fg: #15803d;
    --del-bg: rgba(220, 38, 38, 0.12);
    --del-fg: #b91c1c;
    --syn-comment: #7c87a3;
    --syn-string: #15803d;
    --syn-number: #c2410c;
    --syn-ssa: #0369a1;
    --syn-symbol: #b45309;
    --syn-block: #7c3aed;
    --syn-dialect: #2563eb;
    --syn-op: #0f766e;
    --syn-type: #0d9488;
    --syn-attr: #c2410c;
    --syn-keyword: #7c3aed;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 13px; }
  #app { display: flex; flex-direction: column; height: 100vh; overflow: hidden; }

  /* Top Bar */
  header {
    display: flex; align-items: center; gap: 12px; padding: 8px 14px;
    background: var(--bg-alt); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .brand {
    font-weight: 700; letter-spacing: 0.04em; color: var(--bg);
    background: var(--accent); padding: 3px 9px; border-radius: 5px; font-size: 12px;
  }
  .hdr-meta { color: var(--fg-muted); font-family: var(--mono); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tabs { display: flex; gap: 4px; margin-left: auto; }
  .tab-btn {
    background: transparent; color: var(--fg-muted); border: 1px solid transparent;
    padding: 5px 11px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12px;
  }
  .tab-btn:hover { color: var(--fg-bright); background: var(--bg-pill); }
  .tab-btn.active { color: var(--fg-bright); background: var(--bg-card); border-color: var(--border); }
  .icon-btn {
    background: var(--bg-pill); color: var(--fg); border: 1px solid var(--border);
    padding: 4px 9px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .icon-btn:hover { border-color: var(--accent); color: var(--fg-bright); }

  /* Main Views */
  .view { display: none; flex: 1; min-height: 0; overflow: hidden; }
  .view.active { display: flex; }

  /* Explorer Layout */
  .sidebar {
    width: 310px; min-width: 240px; max-width: 420px; background: var(--bg-alt);
    border-right: 1px solid var(--border); display: flex; flex-direction: column; flex-shrink: 0;
  }
  .sidebar-controls { padding: 8px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .search-input {
    width: 100%; background: var(--bg); color: var(--fg-bright); border: 1px solid var(--border);
    border-radius: 5px; padding: 5px 8px; font-family: var(--mono); font-size: 12px; outline: none;
  }
  .search-input:focus { border-color: var(--accent); }
  .filter-row { display: flex; gap: 4px; align-items: center; }
  .check-label {
    display: flex; align-items: center; gap: 5px; font-size: 11px; color: var(--fg-muted);
    cursor: pointer; user-select: none; padding: 2px 2px 0 2px;
  }
  .check-label:hover { color: var(--fg-bright); }
  .check-label input { accent-color: var(--accent); margin: 0; }
  .tree-folder-row {
    display: flex; align-items: center; gap: 5px; padding: 4px 6px; border-radius: 5px;
    cursor: pointer; font-family: var(--mono); font-size: 11.5px; font-weight: 600;
    color: var(--fg-bright); user-select: none; margin-top: 2px;
  }
  .tree-folder-row:hover { background: var(--bg-pill); }
  .tree-folder-children { padding-left: 12px; border-left: 1px solid var(--border); margin-left: 9px; }
  .seq-num { color: var(--fg-muted); font-size: 10px; flex-shrink: 0; min-width: 24px; }
  .folder-op { color: var(--syn-dialect); font-weight: 600; }
  .folder-sym { color: var(--syn-symbol); font-weight: 700; }
  .pill-btn {
    flex: 1; background: var(--bg); color: var(--fg-muted); border: 1px solid var(--border);
    border-radius: 5px; padding: 3px 6px; font-size: 11px; cursor: pointer; font-weight: 600;
  }
  .pill-btn.active { background: var(--accent); color: var(--bg); border-color: var(--accent); }
  .tree { flex: 1; overflow-y: auto; padding: 6px; }

  .pass-group { margin-bottom: 4px; border: 1px solid transparent; border-radius: 6px; }
  .pass-row, .child-row {
    display: flex; align-items: center; gap: 6px; padding: 4px 7px; border-radius: 5px;
    cursor: pointer; font-family: var(--mono); font-size: 11.5px; user-select: none;
  }
  .pass-row:hover, .child-row:hover { background: var(--bg-pill); }
  .pass-row.selected, .child-row.selected { background: var(--bg-card); outline: 1px solid var(--accent); color: var(--fg-bright); }
  .child-list { padding-left: 16px; border-left: 1px solid var(--border); margin-left: 10px; margin-top: 2px; }
  .caret { width: 12px; color: var(--fg-muted); font-size: 10px; flex-shrink: 0; text-align: center; }
  .badge {
    font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 4px;
    text-transform: uppercase; letter-spacing: 0.03em; flex-shrink: 0;
  }
  .badge-pass { background: rgba(122,162,247,0.2); color: var(--accent); }
  .badge-pattern { background: rgba(125,207,255,0.2); color: var(--accent-pattern); }
  .badge-fold { background: rgba(224,175,104,0.2); color: var(--accent-fold); }
  .badge-dce { background: rgba(247,118,142,0.2); color: var(--accent-dce); }
  .badge-conversion { background: rgba(187,154,247,0.2); color: var(--accent-conv); }
  .badge-iteration { background: rgba(115,218,202,0.2); color: var(--accent-iter); }
  .badge-initial { background: var(--bg-pill); color: var(--fg-bright); }
  .row-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .row-count { color: var(--fg-muted); font-size: 10.5px; flex-shrink: 0; }
  .row-count.has-mut { color: var(--accent-pattern); font-weight: 600; }

  /* Center Stage */
  .stage { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
  .stage-toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 12px;
    background: var(--bg-card); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .nav-group { display: flex; gap: 4px; align-items: center; }
  .compare-select {
    background: var(--bg); color: var(--fg); border: 1px solid var(--border);
    border-radius: 5px; padding: 3px 6px; font-family: var(--mono); font-size: 11.5px; max-width: 240px;
  }
  .meta-strip {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 6px 12px;
    background: var(--bg-alt); border-bottom: 1px solid var(--border);
    font-family: var(--mono); font-size: 11.5px; flex-shrink: 0;
  }
  .meta-chip { background: var(--bg-pill); padding: 2px 7px; border-radius: 4px; color: var(--fg); }
  .meta-chip strong { color: var(--fg-bright); }
  .delta-pos { color: var(--ins-fg); font-weight: 700; }
  .delta-neg { color: var(--del-fg); font-weight: 700; }
  .bisect-box {
    margin-left: auto; display: flex; align-items: center; gap: 6px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 2px 6px;
  }
  .bisect-code { color: var(--accent-fold); font-size: 11px; }
  .copy-btn {
    background: var(--bg-pill); color: var(--fg-bright); border: none; border-radius: 4px;
    padding: 2px 6px; font-size: 10.5px; cursor: pointer; font-weight: 600;
  }
  .copy-btn:hover { background: var(--accent); color: var(--bg); }

  /* Code / Diff Panes */
  .code-scroll { flex: 1; overflow: auto; font-family: var(--mono); font-size: 12.5px; line-height: 1.48; }
  .diff-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
  .diff-table td { padding: 0 8px; vertical-align: top; white-space: pre; overflow-x: hidden; text-overflow: clip; }
  .diff-table td.ln {
    width: 48px; text-align: right; color: var(--fg-muted); user-select: none;
    border-right: 1px solid var(--border); padding-right: 8px;
  }
  .diff-table td.mark { width: 22px; text-align: center; user-select: none; font-weight: 700; padding: 0 2px; }
  .diff-table td.code { width: auto; white-space: pre-wrap; word-break: break-all; }
  .row-ins { background: var(--ins-bg); }
  .row-ins td.mark, .row-ins td.ln { color: var(--ins-fg); }
  .row-del { background: var(--del-bg); }
  .row-del td.mark, .row-del td.ln { color: var(--del-fg); }
  .row-del td.code { text-decoration: line-through; opacity: 0.85; }
  .row-sep td { background: var(--bg-alt); color: var(--fg-muted); padding: 3px 10px; font-size: 11px; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }

  /* Side-by-side */
  .sbs-wrap { display: grid; grid-template-columns: 1fr 1fr; min-height: 100%; }
  .sbs-pane { border-right: 1px solid var(--border); overflow-x: auto; }
  .sbs-hdr {
    position: sticky; top: 0; background: var(--bg-card); padding: 4px 10px;
    border-bottom: 1px solid var(--border); font-size: 11px; color: var(--fg-muted); font-weight: 600;
  }

  /* Syntax Highlighting */
  .tok-cmt { color: var(--syn-comment); font-style: italic; }
  .tok-str { color: var(--syn-string); }
  .tok-num { color: var(--syn-number); }
  .tok-ssa { color: var(--syn-ssa); }
  .tok-sym { color: var(--syn-symbol); font-weight: 600; }
  .tok-blk { color: var(--syn-block); font-weight: 600; }
  .tok-dia { color: var(--syn-dialect); }
  .tok-op  { color: var(--syn-op); font-weight: 600; }
  .tok-typ { color: var(--syn-type); }
  .tok-att { color: var(--syn-attr); }
  .tok-kw  { color: var(--syn-keyword); font-weight: 600; }

  /* Pickaxe View */
  .pickaxe-view { flex-direction: column; padding: 16px; gap: 12px; overflow: auto; width: 100%; }
  .pickaxe-bar { display: flex; gap: 8px; max-width: 820px; }
  .pickaxe-results { display: flex; flex-direction: column; gap: 8px; max-width: 1100px; }
  .pickaxe-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 7px;
    padding: 10px 12px; cursor: pointer;
  }
  .pickaxe-card:hover { border-color: var(--accent); }
  .pickaxe-card-hdr { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-family: var(--mono); font-size: 12px; }
  .pickaxe-snippet { font-family: var(--mono); font-size: 11.5px; background: var(--bg); padding: 6px 8px; border-radius: 4px; overflow-x: auto; }
  .snip-ins { color: var(--ins-fg); }
  .snip-del { color: var(--del-fg); }

  /* Analytics View */
  .analytics-view { flex-direction: column; padding: 16px 20px; gap: 16px; overflow: auto; width: 100%; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
  .kpi-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
  .kpi-label { font-size: 11px; color: var(--fg-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 22px; font-weight: 700; color: var(--fg-bright); font-family: var(--mono); margin-top: 3px; }
  .kpi-sub { font-size: 11px; color: var(--fg-muted); margin-top: 2px; font-family: var(--mono); }
  .chart-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .chart-title { font-weight: 700; font-size: 13px; color: var(--fg-bright); margin-bottom: 8px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; font-family: var(--mono); color: var(--fg-muted); }
  .legend-item { display: flex; align-items: center; gap: 4px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .stats-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
  .stats-table th, .stats-table td { padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  .stats-table th { color: var(--fg-muted); font-size: 11px; text-transform: uppercase; cursor: pointer; user-select: none; }
  .stats-table th:hover { color: var(--fg-bright); }
  .stats-table tr:hover td { background: var(--bg-pill); cursor: pointer; }
  .num { text-align: right !important; }
  .loading-banner { padding: 40px; text-align: center; font-family: var(--mono); color: var(--fg-muted); }
</style>
</head>
<body>
<div id="app">
  <header>
    <span class="brand">◈ MLIR IR HISTORY</span>
    <span class="hdr-meta" id="hdr-meta">Loading…</span>
    <div class="tabs">
      <button class="tab-btn active" data-tab="explorer">Explorer &amp; Diff</button>
      <button class="tab-btn" data-tab="pickaxe">IR Pickaxe</button>
      <button class="tab-btn" data-tab="analytics">Analytics &amp; River</button>
      <button class="icon-btn" id="theme-toggle" title="Toggle dark/light theme">☀/☾</button>
    </div>
  </header>

  <div id="loading" class="loading-banner">Decompressing IR history payload…</div>

  <!-- Tab 1: Explorer -->
  <section id="view-explorer" class="view">
    <aside class="sidebar">
      <div class="sidebar-controls">
        <input id="tree-filter" class="search-input" placeholder="Filter passes, symbols, or patterns…" />
        <div class="filter-row">
          <button class="pill-btn active" data-tlayout="tree" title="Group passes by IR nesting path (like --mlir-print-ir-tree-dir)">IR Tree</button>
          <button class="pill-btn" data-tlayout="timeline" title="Show passes in chronological execution order">Timeline</button>
          <span style="width:1px;height:16px;background:var(--border);margin:0 2px;"></span>
          <button class="pill-btn active" data-tgran="patterns" title="Allow expanding passes into pattern/fold/DCE rewrites">Patterns</button>
          <button class="pill-btn" data-tgran="passes" title="Show pass boundaries only">Passes</button>
        </div>
        <label class="check-label">
          <input type="checkbox" id="hide-noop" checked />
          <span>Hide no-op passes (0 rewrites)</span>
        </label>
      </div>
      <div id="tree" class="tree"></div>
    </aside>

    <main class="stage">
      <div class="stage-toolbar">
        <div class="nav-group">
          <button class="icon-btn" id="btn-prev-pass" title="Previous Pass ([)">⏮ Pass</button>
          <button class="icon-btn" id="btn-prev" title="Previous Event (←)">◀</button>
          <button class="icon-btn" id="btn-next" title="Next Event (→)">▶</button>
          <button class="icon-btn" id="btn-next-pass" title="Next Pass (])">Pass ⏭</button>
        </div>
        <div class="nav-group">
          <button class="pill-btn active" data-vmode="unified">Unified Diff</button>
          <button class="pill-btn" data-vmode="sbs">Side-by-Side</button>
          <button class="pill-btn" data-vmode="ir">Full IR</button>
        </div>
        <div class="nav-group" style="margin-left:auto;">
          <label style="color:var(--fg-muted);font-size:11px;">Compare:</label>
          <select id="cmp-base" class="compare-select" title="Base state for diff comparison"></select>
        </div>
      </div>
      <div id="meta-strip" class="meta-strip"></div>
      <div id="code-scroll" class="code-scroll"></div>
    </main>
  </section>

  <!-- Tab 2: Pickaxe -->
  <section id="view-pickaxe" class="view pickaxe-view">
    <div style="color:var(--fg-muted);font-size:12.5px;">
      Search across every line hunk in the compilation history (like <code>git log -S</code> for MLIR) to find the exact pass and pattern that introduced, modified, or erased any operation, SSA value, or symbol.
    </div>
    <div class="pickaxe-bar">
      <input id="pickaxe-input" class="search-input" placeholder="Search IR diff hunks (substring or /regex/, e.g. math.rsqrt, linalg.fill, @dead_helper)…" />
      <button class="icon-btn" id="pickaxe-go">Search</button>
    </div>
    <div id="pickaxe-status" style="font-family:var(--mono);font-size:11.5px;color:var(--fg-muted);"></div>
    <div id="pickaxe-results" class="pickaxe-results"></div>
  </section>

  <!-- Tab 3: Analytics -->
  <section id="view-analytics" class="view analytics-view">
    <div id="kpi-grid" class="kpi-grid"></div>
    <div class="chart-card">
      <div class="chart-title">
        <span>Dialect Lowering River (Op Count Across Passes)</span>
        <div id="river-legend" class="legend"></div>
      </div>
      <div id="river-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">
        <span>IR Size Curve (Operations Over Compilation Steps)</span>
      </div>
      <div id="ops-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title"><span>Pass Hotspots (Click any row to jump to pass)</span></div>
      <div style="overflow-x:auto;"><table id="pass-table" class="stats-table"></table></div>
    </div>
    <div class="chart-card">
      <div class="chart-title"><span>Top Patterns / Folds / DCE (Click any row to inspect first hit)</span></div>
      <div style="overflow-x:auto;"><table id="pattern-table" class="stats-table"></table></div>
    </div>
  </section>
</div>

<script id="ir-history-payload" type="application/octet-stream" data-encoding="__ENCODING__">__PAYLOAD__</script>
<script>
(function() {
  let DATA = null;
  let STATE_CACHE = new Map();
  let selectedIdx = 0;
  let compareBase = -1; // -1 = previous state
  let viewMode = "unified";
  let treeLayout = "tree";       // "tree" (IR nesting) | "timeline" (chronological)
  let treeGran = "patterns";     // "patterns" | "passes"
  let hideNoop = true;
  let expandedPasses = new Set();
  let collapsedFolders = new Set();

  const PALETTE = [
    "#7aa2f7", "#73daca", "#e0af68", "#bb9af7", "#f7768e",
    "#7dcfff", "#9ece6a", "#ff9e64", "#c0caf5", "#565f89"
  ];

  async function loadPayload() {
    const el = document.getElementById("ir-history-payload");
    const enc = el.dataset.encoding;
    const raw = el.textContent.trim();
    if (enc === "gzip+base64") {
      const bin = atob(raw);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const ds = new DecompressionStream("gzip");
      const stream = new Response(bytes).body.pipeThrough(ds);
      const text = await new Response(stream).text();
      return JSON.parse(text);
    }
    return JSON.parse(raw);
  }

  function escHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function applyHunks(lines, hunks) {
    const out = lines.slice();
    for (let i = hunks.length - 1; i >= 0; i--) {
      const h = hunks[i];
      const start = Math.min(h.start || 0, out.length);
      const del = h.del || 0;
      const ins = h.ins || [];
      out.splice(start, del, ...ins);
    }
    return out;
  }

  function getStateIdx(evIdx) {
    const evs = DATA.events;
    for (let i = Math.min(evIdx, evs.length - 1); i >= 0; i--) {
      const e = evs[i];
      if (e.type === "initial" || (e.type === "frame" && e.mutated)) return i;
    }
    return 0;
  }

  function getPrevStateIdx(evIdx) {
    const cur = getStateIdx(evIdx);
    const evs = DATA.events;
    for (let i = cur - 1; i >= 0; i--) {
      const e = evs[i];
      if (e.type === "initial" || (e.type === "frame" && e.mutated)) return i;
    }
    return 0;
  }

  function getLinesAt(evIdx) {
    const target = getStateIdx(evIdx);
    if (STATE_CACHE.has(target)) return STATE_CACHE.get(target);
    const evs = DATA.events;
    let kf = target;
    while (kf > 0 && !(evs[kf].type === "initial" || evs[kf].encoding === "keyframe")) kf--;
    let lines = (evs[kf].ir || "").split("\n");
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    for (let i = kf + 1; i <= target; i++) {
      const e = evs[i];
      if (e.type !== "frame" || !e.mutated) continue;
      if (e.encoding === "keyframe") {
        lines = (e.ir || "").split("\n");
        if (lines.length && lines[lines.length - 1] === "") lines.pop();
      } else {
        lines = applyHunks(lines, e.hunks || []);
      }
    }
    if (STATE_CACHE.size > 80) {
      const firstKey = STATE_CACHE.keys().next().value;
      STATE_CACHE.delete(firstKey);
    }
    STATE_CACHE.set(target, lines);
    return lines;
  }

  // Fast client-side line diff (prefix/suffix trim + Myers bounded O((N+M)D))
  function diffLines(a, b) {
    const n = a.length, m = b.length;
    let pre = 0;
    while (pre < n && pre < m && a[pre] === b[pre]) pre++;
    let suf = 0;
    while (suf + pre < n && suf + pre < m && a[n - 1 - suf] === b[m - 1 - suf]) suf++;
    const aLen = n - pre - suf, bLen = m - pre - suf;
    if (aLen === 0 && bLen === 0) return [];
    if (aLen === 0 || bLen === 0) {
      return [{ start: pre, del: aLen, ins: b.slice(pre, pre + bLen) }];
    }
    const maxD = Math.min(aLen + bLen, 256);
    const off = maxD;
    let v = new Int32Array(2 * maxD + 1);
    const trace = [];
    let finalD = -1;
    for (let d = 0; d <= maxD; d++) {
      trace.push(v.slice());
      for (let k = -d; k <= d; k += 2) {
        let x = (k === -d || (k !== d && v[k - 1 + off] < v[k + 1 + off]))
          ? v[k + 1 + off] : v[k - 1 + off] + 1;
        let y = x - k;
        while (x < aLen && y < bLen && a[pre + x] === b[pre + y]) { x++; y++; }
        v[k + off] = x;
        if (x >= aLen && y >= bLen) { finalD = d; break; }
      }
      if (finalD >= 0) break;
    }
    if (finalD < 0) return [{ start: pre, del: aLen, ins: b.slice(pre, pre + bLen) }];
    const steps = [];
    let x = aLen, y = bLen;
    for (let d = finalD; d > 0; d--) {
      const prevV = trace[d];
      const k = x - y;
      const prevK = (k === -d || (k !== d && prevV[k - 1 + off] < prevV[k + 1 + off])) ? k + 1 : k - 1;
      const prevX = prevV[prevK + off], prevY = prevX - prevK;
      while (x > prevX && y > prevY) { x--; y--; steps.push([0, pre + x, pre + y]); }
      if (x === prevX) { y--; steps.push([2, pre + x, pre + y]); }
      else { x--; steps.push([1, pre + x, pre + y]); }
    }
    while (x > 0 && y > 0) { x--; y--; steps.push([0, pre + x, pre + y]); }
    steps.reverse();
    const hunks = [];
    for (let i = 0; i < steps.length; ) {
      if (steps[i][0] === 0) { i++; continue; }
      const h = { start: steps[i][1], del: 0, ins: [] };
      while (i < steps.length && steps[i][0] !== 0) {
        if (steps[i][0] === 1) h.del++;
        else h.ins.push(b[steps[i][2]]);
        i++;
      }
      hunks.push(h);
    }
    return hunks;
  }

  const KW = new Set(["module","func","return","ins","outs","iter_args","to","step","attributes","dense","affine_map","affine_set","loc","true","false","private","public","parallel","reduction","indexing_maps","iterator_types","yield"]);
  const SCALAR_RE = /^(index|none|bf16|tf32|f16|f32|f64|f128|i\d+|si\d+|ui\d+|tensor|memref|vector|complex|tuple)$/;

  function highlightMLIR(line) {
    const out = [];
    let i = 0, n = line.length;
    while (i < n) {
      const c = line[i];
      if (c === "/" && line[i + 1] === "/") {
        out.push(`<span class="tok-cmt">${escHtml(line.slice(i))}</span>`);
        break;
      }
      if (c === '"') {
        let j = i + 1;
        while (j < n) { if (line[j] === "\\" && j + 1 < n) { j += 2; continue; } if (line[j++] === '"') break; }
        out.push(`<span class="tok-str">${escHtml(line.slice(i, j))}</span>`);
        i = j; continue;
      }
      if (c === "%" || c === "@" || c === "^" || c === "#" || c === "!") {
        let j = i + 1;
        if (c === "@" && line[j] === '"') {
          j++;
          while (j < n) { if (line[j] === "\\" && j + 1 < n) { j += 2; continue; } if (line[j++] === '"') break; }
        } else {
          while (j < n && /[A-Za-z0-9_.$#:-]/.test(line[j])) {
            if (line[j] === "-" && line[j + 1] === ">") break;
            j++;
          }
        }
        const cls = c === "%" ? "tok-ssa" : c === "@" ? "tok-sym" : c === "^" ? "tok-blk" : c === "#" ? "tok-att" : "tok-typ";
        out.push(`<span class="${cls}">${escHtml(line.slice(i, j))}</span>`);
        i = j; continue;
      }
      if (/[0-9]/.test(c) || (c === "-" && /[0-9]/.test(line[i + 1] || ""))) {
        let j = i + 1;
        while (j < n && /[0-9a-fA-FxX.?eE+-]/.test(line[j])) {
          if ((line[j] === "+" || line[j] === "-") && !/[eE]/.test(line[j - 1])) break;
          j++;
        }
        const tok = line.slice(i, j);
        const cls = /^\d+x/.test(tok) ? "tok-typ" : "tok-num";
        out.push(`<span class="${cls}">${escHtml(tok)}</span>`);
        i = j; continue;
      }
      if (/[A-Za-z_]/.test(c)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_$]/.test(line[j])) j++;
        if (line[j] === "." && /[A-Za-z_]/.test(line[j + 1] || "")) {
          let k = j + 1;
          while (k < n && /[A-Za-z0-9_$.]/.test(line[k])) k++;
          out.push(`<span class="tok-dia">${escHtml(line.slice(i, j))}</span>.<span class="tok-op">${escHtml(line.slice(j + 1, k))}</span>`);
          i = k; continue;
        }
        const word = line.slice(i, j);
        if (SCALAR_RE.test(word)) out.push(`<span class="tok-typ">${escHtml(word)}</span>`);
        else if (KW.has(word)) out.push(`<span class="tok-kw">${escHtml(word)}</span>`);
        else out.push(escHtml(word));
        i = j; continue;
      }
      out.push(escHtml(c));
      i++;
    }
    return out.join("");
  }

  function fmtDur(us) {
    if (!us) return "0us";
    if (us < 1000) return `${us}us`;
    if (us < 1e6) return `${(us / 1000).toFixed(2)}ms`;
    return `${(us / 1e6).toFixed(2)}s`;
  }

  function fmtLoc(loc) {
    if (!loc) return "";
    let s = "";
    if (loc.file) {
      const base = loc.file.split("/").pop();
      s = `${base}:${loc.line}:${loc.col}`;
    }
    if (loc.name) s = s ? `${s} (${loc.name})` : loc.name;
    return s;
  }

  function badgeHtml(kind) {
    const k = kind || "custom";
    return `<span class="badge badge-${escHtml(k)}">${escHtml(k)}</span>`;
  }

  function anchorKey(entry) {
    return entry.symbol ? `${entry.op}:${entry.symbol}` : entry.op;
  }

  function renderPassItem(p, q, showSymbolInline) {
    const seqStr = `[${String(p.index + 1).padStart(2, "0")}]`;
    const passMatches = !q || p.label.toLowerCase().includes(q) || p.name.toLowerCase().includes(q) || (p.symbol || "").toLowerCase().includes(q);
    const matchingChildren = p.children.filter(ci => {
      const ce = DATA.events[ci];
      return !q || (ce.pretty_name || "").toLowerCase().includes(q) || (ce.pretty_detail || "").toLowerCase().includes(q) || (ce.kind || "").toLowerCase().includes(q);
    });
    const hasKids = treeGran === "patterns" && p.children.length > 0;
    const isOpen = expandedPasses.has(p.index) || (q && matchingChildren.length > 0);
    const targetIdx = p.end_idx;
    const isSel = selectedIdx === p.begin_idx || selectedIdx === p.end_idx;
    const symTag = (showSymbolInline && p.symbol) ? ` <span style="color:var(--syn-symbol)">${escHtml(p.symbol)}</span>` : "";

    const parts = [];
    parts.push(`<div class="pass-group">
      <div class="pass-row ${isSel ? "selected" : ""}" data-idx="${targetIdx}" data-pass="${p.index}">
        <span class="caret" data-toggle="${p.index}">${hasKids ? (isOpen ? "▾" : "▸") : "·"}</span>
        <span class="seq-num">${seqStr}</span>
        ${badgeHtml("pass")}
        <span class="row-name" title="${escHtml(p.name)}">${escHtml(p.label)}${symTag}</span>
        <span class="row-count ${p.rewrites ? "has-mut" : ""}">${p.rewrites ? "+" + p.rewrites : "0"}</span>
      </div>`);

    if (hasKids && isOpen) {
      parts.push(`<div class="child-list">`);
      const showKids = q && !passMatches ? matchingChildren : p.children;
      for (const ci of showKids) {
        const ce = DATA.events[ci];
        const ld = ce.stats ? ce.stats.line_delta : 0;
        const ldStr = ld > 0 ? `+${ld}L` : ld < 0 ? `${ld}L` : "";
        parts.push(`<div class="child-row ${selectedIdx === ci ? "selected" : ""}" data-idx="${ci}">
          ${badgeHtml(ce.kind)}
          <span class="row-name" title="${escHtml(ce.pretty_detail || "")}">${escHtml(ce.pretty_name || ce.name)}</span>
          <span class="row-count">${ldStr}</span>
        </div>`);
      }
      parts.push(`</div>`);
    }
    parts.push(`</div>`);
    return parts.join("");
  }

  function renderTree() {
    const q = document.getElementById("tree-filter").value.trim().toLowerCase();
    const container = document.getElementById("tree");
    const parts = [];

    // Initial IR entry
    parts.push(`<div class="pass-row ${selectedIdx === 0 ? "selected" : ""}" data-idx="0">
      <span class="caret">•</span>${badgeHtml("initial")}
      <span class="row-name">Initial IR (${DATA.events[0].num_ops || 0} ops)</span>
    </div>`);

    // Filter passes by hideNoop + search query.
    const visiblePasses = DATA.passes.filter(p => {
      if (hideNoop && p.rewrites === 0 && !q) return false;
      if (!q) return true;
      const passMatches = p.label.toLowerCase().includes(q) || p.name.toLowerCase().includes(q) ||
        (p.symbol || "").toLowerCase().includes(q) || (p.op_name || "").toLowerCase().includes(q);
      if (passMatches) return true;
      if (treeGran === "patterns") {
        return p.children.some(ci => {
          const ce = DATA.events[ci];
          return (ce.pretty_name || "").toLowerCase().includes(q) ||
            (ce.pretty_detail || "").toLowerCase().includes(q) ||
            (ce.kind || "").toLowerCase().includes(q);
        });
      }
      return false;
    });

    if (treeLayout === "tree") {
      // Build hierarchical IR nesting tree from `anchor_path` (mirrors --mlir-print-ir-tree-dir).
      const rootMap = new Map();
      const ensureNode = (map, entry, pathPrefix) => {
        const key = anchorKey(entry);
        const fullId = pathPrefix ? `${pathPrefix}/${key}` : key;
        if (!map.has(key)) {
          map.set(key, { id: fullId, entry, passes: [], children: new Map(), totalRewrites: 0, totalPasses: 0 });
        }
        return map.get(key);
      };

      for (const p of visiblePasses) {
        const ap = (p.anchor_path && p.anchor_path.length) ? p.anchor_path : [{ op: "builtin.module" }];
        let curMap = rootMap;
        let node = null;
        let prefix = "";
        for (const seg of ap) {
          node = ensureNode(curMap, seg, prefix);
          node.totalRewrites += p.rewrites;
          node.totalPasses += 1;
          prefix = node.id;
          curMap = node.children;
        }
        if (node) node.passes.push(p);
      }

      const renderNode = (node) => {
        const isCollapsed = collapsedFolders.has(node.id) && !q;
        const symPart = node.entry.symbol ? ` <span class="folder-sym">${escHtml(node.entry.symbol)}</span>` : "";
        parts.push(`<div class="tree-folder-row" data-folder="${escHtml(node.id)}">
          <span class="caret">${isCollapsed ? "▸" : "▾"}</span>
          <span class="row-name"><span class="folder-op">${escHtml(node.entry.op)}</span>${symPart}</span>
          <span class="row-count ${node.totalRewrites ? "has-mut" : ""}">${node.totalPasses}p${node.totalRewrites ? " · +" + node.totalRewrites : ""}</span>
        </div>`);
        if (!isCollapsed) {
          parts.push(`<div class="tree-folder-children">`);
          for (const p of node.passes) parts.push(renderPassItem(p, q, false));
          for (const child of node.children.values()) renderNode(child);
          parts.push(`</div>`);
        }
      };

      for (const rootNode of rootMap.values()) renderNode(rootNode);
    } else {
      // Chronological Timeline: batch consecutive passes sharing the same symbol/anchor.
      let i = 0;
      while (i < visiblePasses.length) {
        const first = visiblePasses[i];
        const apKey = (first.anchor_path || []).map(anchorKey).join("/");
        let j = i + 1;
        while (j < visiblePasses.length && (visiblePasses[j].anchor_path || []).map(anchorKey).join("/") === apKey) {
          j++;
        }
        const batchLen = j - i;
        if (batchLen >= 2 && first.symbol) {
          const batchId = `batch:${i}:${apKey}`;
          const isCollapsed = collapsedFolders.has(batchId) && !q;
          let sumRew = 0;
          for (let k = i; k < j; k++) sumRew += visiblePasses[k].rewrites;
          parts.push(`<div class="tree-folder-row" data-folder="${escHtml(batchId)}">
            <span class="caret">${isCollapsed ? "▸" : "▾"}</span>
            <span class="row-name"><span class="folder-op">${escHtml(first.op_name || "op")}</span> <span class="folder-sym">${escHtml(first.symbol)}</span></span>
            <span class="row-count ${sumRew ? "has-mut" : ""}">${batchLen}p${sumRew ? " · +" + sumRew : ""}</span>
          </div>`);
          if (!isCollapsed) {
            parts.push(`<div class="tree-folder-children">`);
            for (let k = i; k < j; k++) parts.push(renderPassItem(visiblePasses[k], q, false));
            parts.push(`</div>`);
          }
        } else {
          for (let k = i; k < j; k++) parts.push(renderPassItem(visiblePasses[k], q, true));
        }
        i = j;
      }
    }

    container.innerHTML = parts.join("");
  }

  function populateCompareDropdown() {
    const sel = document.getElementById("cmp-base");
    const opts = [`<option value="-1">Previous state (auto)</option>`, `<option value="0">Step 0 — Initial IR</option>`];
    for (const p of DATA.passes) {
      if (p.rewrites > 0) {
        opts.push(`<option value="${p.end_idx}">After [${p.index + 1}] ${escHtml(p.label)} ${escHtml(p.symbol || "")}</option>`);
      }
    }
    sel.innerHTML = opts.join("");
  }

  function renderStage() {
    const ev = DATA.events[selectedIdx];
    const meta = document.getElementById("meta-strip");
    const curStateIdx = getStateIdx(selectedIdx);
    const baseIdx = compareBase >= 0 ? compareBase : getPrevStateIdx(selectedIdx);
    const beforeLines = getLinesAt(baseIdx);
    const afterLines = getLinesAt(curStateIdx);

    // Metadata chips
    const chips = [];
    chips.push(`${badgeHtml(ev.kind || ev.type)} <strong>${escHtml(ev.pretty_name || ev.name || "Initial IR")}</strong>`);
    if (ev.pretty_detail && ev.pretty_detail !== ev.pretty_name)
      chips.push(`<span class="meta-chip">${escHtml(ev.pretty_detail)}</span>`);
    if (ev.symbol)
      chips.push(`<span class="meta-chip" style="color:var(--syn-symbol)">${escHtml(ev.symbol)}</span>`);
    const locStr = fmtLoc(ev.loc);
    if (locStr)
      chips.push(`<span class="meta-chip">loc: <strong>${escHtml(locStr)}</strong></span>`);
    if (ev.stats) {
      const od = ev.stats.op_delta || 0;
      const odCls = od > 0 ? "delta-pos" : od < 0 ? "delta-neg" : "";
      chips.push(`<span class="meta-chip">ops: <strong>${ev.stats.num_ops}</strong> <span class="${odCls}">(${od >= 0 ? "+" : ""}${od})</span></span>`);
    }
    if (ev.duration_us)
      chips.push(`<span class="meta-chip">${fmtDur(ev.duration_us)}</span>`);
    if (ev.skipped_attempts)
      chips.push(`<span class="meta-chip">skipped: ${ev.skipped_attempts}</span>`);

    let bisectHtml = "";
    if (ev.tag && ev.tag !== "ir-update" && ev.tag_index !== undefined) {
      const cmd = `--mlir-debug-counter=${ev.tag}-skip=${ev.tag_index},${ev.tag}-count=1`;
      bisectHtml = `<div class="bisect-box">
        <code class="bisect-code">${escHtml(cmd)}</code>
        <button class="copy-btn" data-copy="${escHtml(cmd)}">Copy</button>
      </div>`;
    }
    meta.innerHTML = chips.join("") + bisectHtml;

    const scroll = document.getElementById("code-scroll");
    if (viewMode === "ir" || selectedIdx === 0) {
      const rows = afterLines.map((l, i) =>
        `<tr><td class="ln">${i + 1}</td><td class="mark"> </td><td class="code">${highlightMLIR(l)}</td></tr>`
      ).join("");
      scroll.innerHTML = `<table class="diff-table">${rows}</table>`;
      return;
    }

    // Use precomputed hunks when diffing adjacent single-step same-scope state;
    // otherwise run client-side Myers diff (handles pass-level or arbitrary Compare).
    let hunks;
    const prevEv = DATA.events[baseIdx];
    const sameScope = (ev.scope || "") === (prevEv.scope || "");
    if (compareBase < 0 && ev.type === "frame" && ev.mutated && ev.hunks && sameScope && baseIdx === getPrevStateIdx(curStateIdx)) {
      hunks = ev.hunks;
    } else {
      hunks = diffLines(beforeLines, afterLines);
    }

    if (viewMode === "unified") {
      renderUnifiedDiff(scroll, beforeLines, afterLines, hunks);
    } else {
      renderSideBySideDiff(scroll, beforeLines, afterLines, hunks, baseIdx, curStateIdx);
    }
  }

  function renderUnifiedDiff(container, beforeLines, afterLines, hunks) {
    if (!hunks.length) {
      const rows = afterLines.map((l, i) =>
        `<tr><td class="ln">${i + 1}</td><td class="mark"> </td><td class="code">${highlightMLIR(l)}</td></tr>`
      ).join("");
      container.innerHTML = `<div style="padding:8px 12px;color:var(--fg-muted);font-family:var(--mono);font-size:11.5px;border-bottom:1px solid var(--border);">No textual IR changes between selected states.</div><table class="diff-table">${rows}</table>`;
      return;
    }

    const rows = [];
    let oldIdx = 0, newLn = 1, firstDiffId = false;
    for (const h of hunks) {
      const hStart = Math.min(h.start || 0, beforeLines.length);
      while (oldIdx < hStart) {
        rows.push(`<tr><td class="ln">${newLn++}</td><td class="mark"> </td><td class="code">${highlightMLIR(beforeLines[oldIdx++])}</td></tr>`);
      }
      const delEnd = Math.min(hStart + (h.del || 0), beforeLines.length);
      for (let d = hStart; d < delEnd; d++) {
        const idAttr = !firstDiffId ? ' id="first-diff"' : "";
        firstDiffId = true;
        rows.push(`<tr class="row-del"${idAttr}><td class="ln">·</td><td class="mark">−</td><td class="code">${highlightMLIR(beforeLines[d])}</td></tr>`);
      }
      oldIdx = delEnd;
      for (const ins of (h.ins || [])) {
        const idAttr = !firstDiffId ? ' id="first-diff"' : "";
        firstDiffId = true;
        rows.push(`<tr class="row-ins"${idAttr}><td class="ln">${newLn++}</td><td class="mark">+</td><td class="code">${highlightMLIR(ins)}</td></tr>`);
      }
    }
    while (oldIdx < beforeLines.length) {
      rows.push(`<tr><td class="ln">${newLn++}</td><td class="mark"> </td><td class="code">${highlightMLIR(beforeLines[oldIdx++])}</td></tr>`);
    }
    container.innerHTML = `<table class="diff-table">${rows.join("")}</table>`;
    const anchor = document.getElementById("first-diff");
    if (anchor) anchor.scrollIntoView({ block: "center" });
  }

  function renderSideBySideDiff(container, beforeLines, afterLines, hunks, baseIdx, curIdx) {
    const leftRows = [], rightRows = [];
    let oldIdx = 0, newIdx = 0, firstDiffId = false;
    for (const h of hunks) {
      const hStart = Math.min(h.start || 0, beforeLines.length);
      while (oldIdx < hStart) {
        const html = highlightMLIR(beforeLines[oldIdx]);
        leftRows.push(`<tr><td class="ln">${oldIdx + 1}</td><td class="mark"> </td><td class="code">${html}</td></tr>`);
        rightRows.push(`<tr><td class="ln">${newIdx + 1}</td><td class="mark"> </td><td class="code">${html}</td></tr>`);
        oldIdx++; newIdx++;
      }
      const delN = h.del || 0, insArr = h.ins || [], insN = insArr.length;
      const span = Math.max(delN, insN);
      for (let k = 0; k < span; k++) {
        const idAttr = !firstDiffId ? ' id="first-diff"' : "";
        firstDiffId = true;
        if (k < delN) {
          leftRows.push(`<tr class="row-del"${idAttr}><td class="ln">${oldIdx + 1}</td><td class="mark">−</td><td class="code">${highlightMLIR(beforeLines[oldIdx++])}</td></tr>`);
        } else {
          leftRows.push(`<tr><td class="ln"> </td><td class="mark"> </td><td class="code"> </td></tr>`);
        }
        if (k < insN) {
          rightRows.push(`<tr class="row-ins"><td class="ln">${newIdx + 1}</td><td class="mark">+</td><td class="code">${highlightMLIR(insArr[k])}</td></tr>`);
          newIdx++;
        } else {
          rightRows.push(`<tr><td class="ln"> </td><td class="mark"> </td><td class="code"> </td></tr>`);
        }
      }
    }
    while (oldIdx < beforeLines.length) {
      const html = highlightMLIR(beforeLines[oldIdx]);
      leftRows.push(`<tr><td class="ln">${oldIdx + 1}</td><td class="mark"> </td><td class="code">${html}</td></tr>`);
      rightRows.push(`<tr><td class="ln">${newIdx + 1}</td><td class="mark"> </td><td class="code">${html}</td></tr>`);
      oldIdx++; newIdx++;
    }
    container.innerHTML = `<div class="sbs-wrap">
      <div class="sbs-pane"><div class="sbs-hdr">Before (Event #${baseIdx})</div><table class="diff-table">${leftRows.join("")}</table></div>
      <div class="sbs-pane"><div class="sbs-hdr">After (Event #${curIdx})</div><table class="diff-table">${rightRows.join("")}</table></div>
    </div>`;
    const anchor = document.getElementById("first-diff");
    if (anchor) anchor.scrollIntoView({ block: "center" });
  }

  function selectEvent(idx) {
    selectedIdx = Math.max(0, Math.min(idx, DATA.events.length - 1));
    const ev = DATA.events[selectedIdx];
    if (ev.pass_idx !== undefined && ev.pass_idx >= 0 && ev.kind !== "pass") {
      expandedPasses.add(ev.pass_idx);
    }
    renderTree();
    renderStage();
  }

  function stepEvent(delta) {
    let i = selectedIdx + delta;
    while (i >= 0 && i < DATA.events.length) {
      const e = DATA.events[i];
      if (treeGran === "passes") {
        if (e.type === "initial") { selectEvent(i); return; }
        if (e.type === "frame" && e.kind === "pass") {
          const p = DATA.passes[e.pass_idx];
          if (!hideNoop || (p && p.rewrites > 0)) { selectEvent(i); return; }
        }
      } else {
        if (e.type === "initial" || (e.type === "frame" && e.mutated)) { selectEvent(i); return; }
        if (!hideNoop && e.type === "frame" && e.kind === "pass") { selectEvent(i); return; }
      }
      i += delta;
    }
  }

  function jumpPass(delta) {
    const curP = DATA.events[selectedIdx].pass_idx ?? -1;
    let nextP = curP + delta;
    while (nextP >= 0 && nextP < DATA.passes.length) {
      if (!hideNoop || DATA.passes[nextP].rewrites > 0) {
        selectEvent(DATA.passes[nextP].end_idx);
        return;
      }
      nextP += delta;
    }
  }

  // Tab 2: IR Pickaxe Search
  function runPickaxe() {
    const rawQ = document.getElementById("pickaxe-input").value.trim();
    const status = document.getElementById("pickaxe-status");
    const out = document.getElementById("pickaxe-results");
    if (!rawQ) { status.textContent = ""; out.innerHTML = ""; return; }

    let matcher;
    if (rawQ.startsWith("/") && rawQ.endsWith("/") && rawQ.length > 2) {
      try { const re = new RegExp(rawQ.slice(1, -1)); matcher = s => re.test(s); }
      catch (err) { status.textContent = `Invalid regex: ${err.message}`; return; }
    } else {
      const needle = rawQ.toLowerCase();
      matcher = s => s.toLowerCase().includes(needle);
    }

    const hits = [];
    for (let i = 1; i < DATA.events.length; i++) {
      const ev = DATA.events[i];
      if (ev.type !== "frame" || !ev.mutated) continue;
      const before = getLinesAt(getPrevStateIdx(i));
      const hunks = ev.hunks || diffLines(before, getLinesAt(i));
      const matchedLines = [];
      for (const h of hunks) {
        const s = Math.min(h.start || 0, before.length);
        const delEnd = Math.min(s + (h.del || 0), before.length);
        for (let d = s; d < delEnd; d++) {
          if (matcher(before[d])) matchedLines.push(["-", before[d]]);
        }
        for (const ins of (h.ins || [])) {
          if (matcher(ins)) matchedLines.push(["+", ins]);
        }
      }
      if (matchedLines.length) hits.push({ idx: i, ev, lines: matchedLines.slice(0, 6), total: matchedLines.length });
    }

    status.textContent = `Found ${hits.length} mutating event(s) touching "${rawQ}"`;
    out.innerHTML = hits.map(h => {
      const ev = h.ev;
      const snips = h.lines.map(([sign, txt]) =>
        `<div class="${sign === "+" ? "snip-ins" : "snip-del"}">${sign} ${escHtml(txt)}</div>`
      ).join("");
      const more = h.total > h.lines.length ? `<div style="color:var(--fg-muted)">… +${h.total - h.lines.length} more matching line(s)</div>` : "";
      const loc = fmtLoc(ev.loc);
      return `<div class="pickaxe-card" data-jump="${h.idx}">
        <div class="pickaxe-card-hdr">
          ${badgeHtml(ev.kind)}
          <strong>${escHtml(ev.pretty_name || ev.name)}</strong>
          <span style="color:var(--fg-muted)">#${h.idx}</span>
          ${ev.symbol ? `<span style="color:var(--syn-symbol)">${escHtml(ev.symbol)}</span>` : ""}
          ${loc ? `<span style="color:var(--fg-muted)">${escHtml(loc)}</span>` : ""}
        </div>
        <div class="pickaxe-snippet">${snips}${more}</div>
      </div>`;
    }).join("");
  }

  // Tab 3: Analytics & SVG Charts
  function renderAnalytics() {
    const ftr = DATA.footer || {};
    const evs = DATA.events;
    const initOps = evs[0].num_ops || 0;
    let peakOps = initOps, finalOps = initOps;
    for (const e of evs) {
      const o = e.stats ? e.stats.num_ops : (e.num_ops || 0);
      if (o > 0) { peakOps = Math.max(peakOps, o); finalOps = o; }
    }
    const mutating = ftr.mutating_frames || evs.filter(e => e.mutated).length;
    const attempts = ftr.total_attempts || mutating;
    const hitRate = attempts ? ((100 * mutating) / attempts).toFixed(1) : "100.0";

    document.getElementById("kpi-grid").innerHTML = [
      ["Pipeline Stages", DATA.passes.length, `${DATA.passes.filter(p => p.rewrites > 0).length} mutating`],
      ["Mutating Frames", mutating, `${ftr.keyframes || 0} keyframes`],
      ["Action Attempts", attempts.toLocaleString(), `${hitRate}% mutated IR`],
      ["IR Ops (Init → Peak → End)", `${initOps} → ${finalOps}`, `peak ${peakOps} ops`],
      ["Record Duration", fmtDur(ftr.duration_us || 0), ftr.succeeded === false ? "status: failed" : "status: success"],
    ].map(([l, v, s]) => `<div class="kpi-card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-sub">${s}</div></div>`).join("");

    renderRiverChart();
    renderOpsChart();
    renderHotspotTables();
  }

  function renderRiverChart() {
    const tl = DATA.dialect_timeline || [];
    const dialects = (DATA.top_dialects || []).concat(["other"]);
    const legendEl = document.getElementById("river-legend");
    legendEl.innerHTML = dialects.map((d, i) =>
      `<span class="legend-item"><span class="swatch" style="background:${PALETTE[i % PALETTE.length]}"></span>${escHtml(d)}</span>`
    ).join("");

    const W = 960, H = 220, padL = 44, padR = 12, padT = 10, padB = 26;
    const cw = W - padL - padR, ch = H - padT - padB;
    if (tl.length < 2) {
      document.getElementById("river-chart").innerHTML = `<div style="color:var(--fg-muted)">Not enough pass points for river chart.</div>`;
      return;
    }

    const topSet = new Set(DATA.top_dialects || []);
    const stacks = tl.map(pt => {
      const vals = dialects.map(() => 0);
      let total = 0;
      for (const [d, c] of Object.entries(pt.dialects || {})) {
        const di = topSet.has(d) ? DATA.top_dialects.indexOf(d) : dialects.length - 1;
        vals[di] += c;
        total += c;
      }
      return { pt, vals, total };
    });
    const maxTotal = Math.max(1, ...stacks.map(s => s.total));
    const xAt = i => padL + (i / (stacks.length - 1)) * cw;
    const yAt = v => padT + ch - (v / maxTotal) * ch;

    const polys = [];
    const cumLow = stacks.map(() => 0);
    for (let di = 0; di < dialects.length; di++) {
      const topPts = [], botPts = [];
      for (let i = 0; i < stacks.length; i++) {
        const lo = cumLow[i];
        const hi = lo + stacks[i].vals[di];
        topPts.push(`${xAt(i).toFixed(1)},${yAt(hi).toFixed(1)}`);
        botPts.push(`${xAt(i).toFixed(1)},${yAt(lo).toFixed(1)}`);
        cumLow[i] = hi;
      }
      botPts.reverse();
      polys.push(`<polygon points="${topPts.concat(botPts).join(" ")}" fill="${PALETTE[di % PALETTE.length]}" fill-opacity="0.82"><title>${escHtml(dialects[di])}</title></polygon>`);
    }

    const clickBars = stacks.map((s, i) => {
      const x = xAt(i), w = Math.max(6, cw / stacks.length);
      return `<rect x="${(x - w / 2).toFixed(1)}" y="${padT}" width="${w.toFixed(1)}" height="${ch}" fill="transparent" style="cursor:pointer" data-jump="${s.pt.event_idx}"><title>${escHtml(s.pt.label)} ${escHtml(s.pt.symbol || "")} (${s.total} dialect ops)</title></rect>`;
    }).join("");

    document.getElementById("river-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:240px;display:block;">
      ${polys.join("")}
      <line x1="${padL}" y1="${padT + ch}" x2="${W - padR}" y2="${padT + ch}" stroke="var(--border)" />
      <text x="${padL - 6}" y="${padT + 10}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">${maxTotal}</text>
      <text x="${padL - 6}" y="${padT + ch}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">0</text>
      <text x="${padL}" y="${H - 6}" fill="var(--fg-muted)" font-size="10" font-family="monospace">initial</text>
      <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">${escHtml(tl[tl.length - 1].label)}</text>
      ${clickBars}
    </svg>`;
  }

  function renderOpsChart() {
    const pts = [];
    for (let i = 0; i < DATA.events.length; i++) {
      const e = DATA.events[i];
      if (e.type === "initial") pts.push({ idx: i, ops: e.num_ops || 0, label: "initial" });
      else if (e.type === "frame" && e.mutated && e.stats) pts.push({ idx: i, ops: e.stats.num_ops || 0, label: e.pretty_name || e.name });
    }
    const W = 960, H = 160, padL = 44, padR = 12, padT = 10, padB = 22;
    const cw = W - padL - padR, ch = H - padT - padB;
    const maxOps = Math.max(1, ...pts.map(p => p.ops));
    const xAt = i => padL + (pts.length > 1 ? (i / (pts.length - 1)) * cw : 0);
    const yAt = v => padT + ch - (v / maxOps) * ch;
    const linePts = pts.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.ops).toFixed(1)}`).join(" ");
    const areaPts = `${padL},${padT + ch} ${linePts} ${xAt(pts.length - 1).toFixed(1)},${padT + ch}`;
    document.getElementById("ops-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:175px;display:block;">
      <polygon points="${areaPts}" fill="var(--accent)" fill-opacity="0.18" />
      <polyline points="${linePts}" fill="none" stroke="var(--accent)" stroke-width="2" />
      <text x="${padL - 6}" y="${padT + 10}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">${maxOps}</text>
      <text x="${padL - 6}" y="${padT + ch}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">0</text>
      <text x="${padL}" y="${H - 4}" fill="var(--fg-muted)" font-size="10" font-family="monospace">step 0</text>
      <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="var(--fg-muted)" font-size="10" font-family="monospace">step ${pts.length - 1}</text>
    </svg>`;
  }

  function renderHotspotTables() {
    const passRows = DATA.passes
      .slice()
      .sort((a, b) => (b.duration_us - a.duration_us) || (b.rewrites - a.rewrites))
      .slice(0, 30)
      .map(p => `<tr data-jump="${p.end_idx}">
        <td>${escHtml(p.label)}</td>
        <td style="color:var(--syn-symbol)">${escHtml(p.symbol || "—")}</td>
        <td class="num">${p.rewrites}</td>
        <td class="num">${p.skipped_attempts}</td>
        <td class="num ${p.op_delta > 0 ? "delta-pos" : p.op_delta < 0 ? "delta-neg" : ""}">${p.op_delta >= 0 ? "+" : ""}${p.op_delta}</td>
        <td class="num">${fmtDur(p.duration_us)}</td>
      </tr>`).join("");
    document.getElementById("pass-table").innerHTML = `<thead><tr><th>Pass</th><th>Symbol</th><th class="num">Rewrites</th><th class="num">Skipped</th><th class="num">Op Δ</th><th class="num">Duration</th></tr></thead><tbody>${passRows}</tbody>`;

    const patRows = (DATA.pattern_stats || []).slice(0, 40).map(p => `<tr data-jump="${p.first_event_idx}">
      <td>${badgeHtml(p.kind)}</td>
      <td>${escHtml(p.name)}</td>
      <td class="num">${p.hits}</td>
      <td class="num">${p.skipped}</td>
      <td class="num ${p.op_delta > 0 ? "delta-pos" : p.op_delta < 0 ? "delta-neg" : ""}">${p.op_delta >= 0 ? "+" : ""}${p.op_delta}</td>
      <td class="num">${fmtDur(p.duration_us)}</td>
    </tr>`).join("");
    document.getElementById("pattern-table").innerHTML = `<thead><tr><th>Kind</th><th>Action / Pattern</th><th class="num">Hits</th><th class="num">Skipped</th><th class="num">Op Δ</th><th class="num">Total Time</th></tr></thead><tbody>${patRows}</tbody>`;
  }

  function switchTab(name) {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${name}`));
  }

  function wireEvents() {
    document.querySelectorAll(".tab-btn").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.getElementById("theme-toggle").addEventListener("click", () => document.body.classList.toggle("light"));
    document.getElementById("tree-filter").addEventListener("input", renderTree);

    document.querySelectorAll("[data-tlayout]").forEach(btn => btn.addEventListener("click", () => {
      treeLayout = btn.dataset.tlayout;
      document.querySelectorAll("[data-tlayout]").forEach(b => b.classList.toggle("active", b === btn));
      renderTree();
    }));

    document.querySelectorAll("[data-tgran]").forEach(btn => btn.addEventListener("click", () => {
      treeGran = btn.dataset.tgran;
      document.querySelectorAll("[data-tgran]").forEach(b => b.classList.toggle("active", b === btn));
      renderTree();
    }));

    document.getElementById("hide-noop").addEventListener("change", e => {
      hideNoop = e.target.checked;
      renderTree();
    });

    document.querySelectorAll("[data-vmode]").forEach(btn => btn.addEventListener("click", () => {
      viewMode = btn.dataset.vmode;
      document.querySelectorAll("[data-vmode]").forEach(b => b.classList.toggle("active", b === btn));
      renderStage();
    }));

    document.getElementById("cmp-base").addEventListener("change", e => {
      compareBase = parseInt(e.target.value, 10);
      renderStage();
    });

    document.getElementById("btn-prev").addEventListener("click", () => stepEvent(-1));
    document.getElementById("btn-next").addEventListener("click", () => stepEvent(1));
    document.getElementById("btn-prev-pass").addEventListener("click", () => jumpPass(-1));
    document.getElementById("btn-next-pass").addEventListener("click", () => jumpPass(1));

    document.getElementById("tree").addEventListener("click", e => {
      const folder = e.target.closest("[data-folder]");
      if (folder) {
        const fid = folder.dataset.folder;
        if (collapsedFolders.has(fid)) collapsedFolders.delete(fid); else collapsedFolders.add(fid);
        renderTree();
        return;
      }
      const toggle = e.target.closest("[data-toggle]");
      if (toggle) {
        const pi = parseInt(toggle.dataset.toggle, 10);
        if (expandedPasses.has(pi)) expandedPasses.delete(pi); else expandedPasses.add(pi);
        renderTree();
        return;
      }
      const row = e.target.closest("[data-idx]");
      if (row) selectEvent(parseInt(row.dataset.idx, 10));
    });

    document.getElementById("meta-strip").addEventListener("click", e => {
      const btn = e.target.closest("[data-copy]");
      if (!btn) return;
      navigator.clipboard?.writeText(btn.dataset.copy).then(() => {
        btn.textContent = "Copied!";
        setTimeout(() => btn.textContent = "Copy", 1200);
      });
    });

    document.getElementById("pickaxe-go").addEventListener("click", runPickaxe);
    document.getElementById("pickaxe-input").addEventListener("keydown", e => { if (e.key === "Enter") runPickaxe(); });

    document.body.addEventListener("click", e => {
      const j = e.target.closest("[data-jump]");
      if (!j) return;
      const idx = parseInt(j.dataset.jump, 10);
      compareBase = -1;
      document.getElementById("cmp-base").value = "-1";
      switchTab("explorer");
      selectEvent(idx);
    });

    window.addEventListener("keydown", e => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "ArrowRight" || e.key === "l") stepEvent(1);
      else if (e.key === "ArrowLeft" || e.key === "h") stepEvent(-1);
      else if (e.key === "]") jumpPass(1);
      else if (e.key === "[") jumpPass(-1);
      else if (e.key === "/") { e.preventDefault(); switchTab("pickaxe"); document.getElementById("pickaxe-input").focus(); }
    });
  }

  loadPayload().then(data => {
    DATA = data;
    document.getElementById("loading").style.display = "none";
    const hdr = DATA.header || {};
    document.getElementById("hdr-meta").textContent =
      `${hdr.tool || "mlir-opt"} · ${hdr.input || "<stdin>"} · ${DATA.events.length} events · ${DATA.passes.length} passes`;
    populateCompareDropdown();
    renderAnalytics();
    wireEvents();
    switchTab("explorer");
    // Land on the first mutating frame if available so the diff shines immediately.
    const firstMut = DATA.events.findIndex(e => e.type === "frame" && e.mutated);
    selectEvent(firstMut >= 0 ? firstMut : 0);
  }).catch(err => {
    document.getElementById("loading").textContent = "Failed to load IR history: " + err;
  });
})();
</script>
</body>
</html>
"""


def generate_report(input_path: Path, output_path: Path, compress: bool) -> None:
    data = load_and_analyze(input_path)
    raw_json = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    if compress:
        payload = base64.b64encode(gzip.compress(raw_json, compresslevel=9)).decode("ascii")
        encoding = "gzip+base64"
    else:
        # Escape </script> defensively for inline script tags.
        payload = raw_json.decode("utf-8").replace("</", "<\\/")
        encoding = "json"

    title_input = data["header"].get("input") or input_path.name
    title = f"MLIR IR History — {title_input}"
    html = (
        HTML_TEMPLATE.replace("__TITLE__", title.replace("<", "&lt;"))
        .replace("__ENCODING__", encoding)
        .replace("__PAYLOAD__", payload)
    )
    output_path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a single-file offline HTML explorer and analytics "
        "report from an MLIR IR History JSONL log."
    )
    parser.add_argument("input", type=Path, help="Input .mlir-history.jsonl file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output HTML file (default: <input>.html)",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Embed uncompressed JSON instead of gzip+base64",
    )
    args = parser.parse_args()

    out_path = args.output or args.input.with_suffix(".html")
    generate_report(args.input, out_path, compress=not args.no_compress)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote self-contained MLIR IR History report to {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
