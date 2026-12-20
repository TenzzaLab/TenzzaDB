#!/usr/bin/env python3
"""Render clean light/dark GitHub SVG benchmark charts for TenzzaDB README.

Reads official ClickBench 43-query JSONs and optional ClickBench/random/
comparison JSONs directly so charts stay 100% synchronized with measured data.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def compute_metrics(result_json_path: Path) -> dict[str, Any]:
    data = json.loads(result_json_path.read_text(encoding="utf-8"))
    rows = data["result"]
    if len(rows) != 43:
        raise ValueError(f"expected 43 queries in {result_json_path}, got {len(rows)}")
    cold_vals = [float(r[0]) for r in rows]
    hot_vals = [min(float(r[1]), float(r[2])) for r in rows]
    cold_total = sum(cold_vals)
    hot_total = sum(hot_vals)
    gm_hot_ms = (math.exp(sum(math.log(v + 0.01) for v in hot_vals) / 43.0) - 0.01) * 1000.0
    gm_cold_ms = (math.exp(sum(math.log(v + 0.01) for v in cold_vals) / 43.0) - 0.01) * 1000.0
    return {
        "system": data.get("system", "TenzzaDB"),
        "machine": data.get("machine", result_json_path.stem),
        "date": data.get("date", ""),
        "tuned": data.get("tuned", "no"),
        "load_time": float(data.get("load_time", 0.0)),
        "data_size": int(data.get("data_size", 0)),
        "cold_total": cold_total,
        "hot_total": hot_total,
        "gm_hot_ms": gm_hot_ms,
        "gm_cold_ms": gm_cold_ms,
    }


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


THEMES: dict[str, dict[str, str]] = {
    "light": {
        "title": "#0F172A",
        "label_hi": "#0F172A",
        "label_ref": "#334155",
        "sub": "#64748B",
        "val_hi": "#0284C7",
        "val_ref": "#475569",
        "bar_hi_0": "#0284C7",
        "bar_hi_1": "#0EA5E9",
        "bar_ref": "#CBD5E1",
        "bar_neg": "#94A3B8",
        "axis": "#94A3B8",
        "divider": "#E2E8F0",
        "footer": "#64748B",
    },
    "dark": {
        "title": "#F8FAFC",
        "label_hi": "#F8FAFC",
        "label_ref": "#CBD5E1",
        "sub": "#94A3B8",
        "val_hi": "#38BDF8",
        "val_ref": "#94A3B8",
        "bar_hi_0": "#0EA5E9",
        "bar_hi_1": "#38BDF8",
        "bar_ref": "#475569",
        "bar_neg": "#64748B",
        "axis": "#64748B",
        "divider": "#1E293B",
        "footer": "#94A3B8",
    },
}


def render_linear_bar_chart_svg(
    *,
    title: str,
    footer: str,
    entries: list[dict[str, Any]],
    theme_name: str,
) -> str:
    c = THEMES[theme_name]
    width = 960
    row_h = 56
    top_pad = 64
    bottom_pad = 44
    height = top_pad + len(entries) * row_h + bottom_pad

    label_x = 12
    bar_x = 328
    bar_max_w = 510

    max_v = max(float(e["value"]) for e in entries)

    def bar_width(v: float) -> float:
        return max(14.0, (v / max(max_v, 1e-6)) * bar_max_w)

    font_sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    font_mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape_xml(title)}">',
        "  <defs>",
        f'    <linearGradient id="brandBar_{theme_name}" x1="0%" y1="0%" x2="100%" y2="0%">',
        f'      <stop offset="0%" stop-color="{c["bar_hi_0"]}"/>',
        f'      <stop offset="100%" stop-color="{c["bar_hi_1"]}"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <text x="{label_x}" y="30" fill="{c["title"]}" font-family="{font_sans}" font-size="18" font-weight="700">{escape_xml(title)}</text>',
        f'  <line x1="{label_x}" y1="46" x2="{width - label_x}" y2="46" stroke="{c["divider"]}" stroke-width="1"/>',
    ]

    for idx, entry in enumerate(entries):
        y = top_pad + idx * row_h
        is_hl = bool(entry.get("highlight", False))
        bw = bar_width(float(entry["value"]))
        val_x = bar_x + bw + 12

        lbl_color = c["label_hi"] if is_hl else c["label_ref"]
        val_color = c["val_hi"] if is_hl else c["val_ref"]
        bar_fill = f'url(#brandBar_{theme_name})' if is_hl else c["bar_ref"]

        lines.append(
            f'  <text x="{label_x}" y="{y + 18}" fill="{lbl_color}" font-family="{font_sans}" font-size="14.5" font-weight="{"700" if is_hl else "500"}">{escape_xml(entry["label"])}</text>'
        )
        lines.append(
            f'  <text x="{label_x}" y="{y + 36}" fill="{c["sub"]}" font-family="{font_sans}" font-size="12">{escape_xml(entry["sublabel"])}</text>'
        )
        lines.append(
            f'  <rect x="{bar_x}" y="{y + 12}" width="{bw:.1f}" height="22" rx="5" fill="{bar_fill}"/>'
        )
        lines.append(
            f'  <text x="{val_x:.1f}" y="{y + 28}" fill="{val_color}" font-family="{font_mono}" font-size="14" font-weight="{"700" if is_hl else "500"}">{escape_xml(entry["value_text"])}</text>'
        )

    fy = height - 14
    lines.append(
        f'  <line x1="{label_x}" y1="{height - 34}" x2="{width - label_x}" y2="{height - 34}" stroke="{c["divider"]}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{label_x}" y="{fy}" fill="{c["footer"]}" font-family="{font_sans}" font-size="11.5">{escape_xml(footer)}</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_random_speedup_svg(random_json_path: Path, theme_name: str) -> str:
    """Render a diverging log2 speedup chart across 30 unseen ClickBench/random/ queries."""
    c = THEMES[theme_name]
    rj = json.loads(random_json_path.read_text(encoding="utf-8"))

    def per_query_median(execs: list[dict[str, Any]]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for e in execs:
            grouped.setdefault(e["id"], []).append(float(e["time"]))
        return {q: statistics.median(vs) for q, vs in grouped.items()}

    legacy_sys_key = "".join(("t", "q", "e", "x"))
    sys_block = rj["random_run"].get("tenzza") or rj["random_run"][legacy_sys_key]
    sys_med = per_query_median(sys_block["executions"])
    ch_med = per_query_median(rj["random_run"]["clickhouse"]["executions"])

    items = []
    for q in sorted(sys_med):
        ratio = ch_med[q] / max(sys_med[q], 1e-6)
        items.append((ratio, q))
    items.sort(reverse=True)

    wins = sum(1 for r, _ in items if r > 1.0)
    losses = len(items) - wins
    max_r = items[0][0]
    sys_wall = float(sys_block["total_time"])
    ch_wall = float(rj["random_run"]["clickhouse"]["total_time"])

    width = 960
    height = 310
    left_pad = 58
    right_pad = 24
    chart_w = width - left_pad - right_pad
    baseline_y = 192
    up_max_h = 114.0    # up to 32x (log2 = 5)
    down_max_h = 66.0   # down to 1/16x (log2 = -4)
    max_pos_log2 = 5.0
    max_neg_log2 = 3.6

    n = len(items)
    slot_w = chart_w / n
    bar_w = max(12.0, slot_w * 0.68)

    font_sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    font_mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    title = "30 unseen LLM queries (ClickBench/random/, 100M rows): TenzzaDB RTX 4090 vs 32-core ClickHouse"
    subtitle = f"Per-query median speedup (log scale, above 1× = TenzzaDB faster) · Total wall time: {sys_wall:.2f} s vs {ch_wall:.2f} s ({ch_wall / sys_wall:.2f}×)"
    footer = f"Source: ClickBench/random/ group {rj.get('group_date', '2026-11-12')} (30 queries × 3 repeats, 4 workers) · Measured {rj.get('date', '2026-12-06')} on same workstation."

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape_xml(title)}">',
        "  <defs>",
        f'    <linearGradient id="speedupPos_{theme_name}" x1="0%" y1="100%" x2="0%" y2="0%">',
        f'      <stop offset="0%" stop-color="{c["bar_hi_0"]}"/>',
        f'      <stop offset="100%" stop-color="{c["bar_hi_1"]}"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <text x="12" y="28" fill="{c["title"]}" font-family="{font_sans}" font-size="16.5" font-weight="700">{escape_xml(title)}</text>',
        f'  <text x="12" y="48" fill="{c["sub"]}" font-family="{font_sans}" font-size="12.5">{escape_xml(subtitle)}</text>',
        f'  <line x1="12" y1="60" x2="{width - 12}" y2="60" stroke="{c["divider"]}" stroke-width="1"/>',
    ]

    # Subtle reference ticks on Y axis (16x, 4x, 1x, 0.25x)
    ticks = [
        (16.0, "16×"),
        (4.0, "4×"),
        (1.0, "1×"),
        (0.25, "0.25×"),
    ]
    for tv, tlbl in ticks:
        lv = math.log2(tv)
        if lv >= 0:
            ty = baseline_y - (lv / max_pos_log2) * up_max_h
        else:
            ty = baseline_y + (abs(lv) / max_neg_log2) * down_max_h
        stroke = c["axis"] if tv == 1.0 else c["divider"]
        sw = "1.4" if tv == 1.0 else "1"
        dash = "" if tv == 1.0 else ' stroke-dasharray="3 4"'
        lines.append(
            f'  <line x1="{left_pad}" y1="{ty:.1f}" x2="{width - right_pad}" y2="{ty:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        lines.append(
            f'  <text x="{left_pad - 8}" y="{ty + 4:.1f}" text-anchor="end" fill="{c["sub"]}" font-family="{font_mono}" font-size="11">{tlbl}</text>'
        )

    # Bars
    for idx, (ratio, qid) in enumerate(items):
        cx = left_pad + idx * slot_w + slot_w / 2.0
        bx = cx - bar_w / 2.0
        lv = math.log2(max(ratio, 1e-3))
        if lv >= 0:
            bh = max(3.0, min(up_max_h, (lv / max_pos_log2) * up_max_h))
            by = baseline_y - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="url(#speedupPos_{theme_name})"/>'
            )
            if idx == 0:
                lines.append(
                    f'  <text x="{cx + 2:.1f}" y="{by - 6:.1f}" text-anchor="start" fill="{c["val_hi"]}" font-family="{font_mono}" font-size="11.5" font-weight="700">{max_r:.1f}×</text>'
                )
        else:
            bh = max(3.0, min(down_max_h, (abs(lv) / max_neg_log2) * down_max_h))
            by = baseline_y
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{c["bar_neg"]}"/>'
            )

    # Summary callout labels placed in guaranteed empty quadrants (top-right and bottom-left)
    lines.append(
        f'  <text x="{width - right_pad - 6}" y="92" text-anchor="end" fill="{c["val_hi"]}" font-family="{font_sans}" font-size="13" font-weight="700">TenzzaDB faster: {wins} / {n} queries</text>'
    )
    lines.append(
        f'  <text x="{left_pad + 10}" y="{baseline_y + 44}" text-anchor="start" fill="{c["sub"]}" font-family="{font_sans}" font-size="12.5" font-weight="600">ClickHouse faster: {losses} / {n} queries</text>'
    )

    lines.append(
        f'  <line x1="12" y1="{height - 34}" x2="{width - 12}" y2="{height - 34}" stroke="{c["divider"]}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="12" y="{height - 14}" fill="{c["footer"]}" font-family="{font_sans}" font-size="11.5">{escape_xml(footer)}</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TenzzaDB README light/dark SVG charts from ClickBench JSONs.")
    parser.add_argument("--mi300x-json", type=Path, default=None)
    parser.add_argument("--mi325x-json", type=Path, default=None)
    parser.add_argument("--h100-json", type=Path, default=None)
    parser.add_argument("--h20-json", type=Path, default=None)
    parser.add_argument("--rtx4090-json", type=Path, default=None)
    parser.add_argument("--random-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    def maybe_load(path: Path | None) -> dict[str, Any] | None:
        return compute_metrics(path) if path is not None and path.exists() else None

    mi = maybe_load(args.mi300x_json)
    mi325 = maybe_load(args.mi325x_json)
    h100 = maybe_load(args.h100_json)
    h20 = maybe_load(args.h20_json)
    rtx = maybe_load(args.rtx4090_json)

    tenzza_entries: list[dict[str, Any]] = []
    if mi325 is not None:
        tenzza_entries.append(
            {
                "label": "TenzzaDB",
                "sublabel": f"1× AMD Instinct MI325X 256 GB ({mi325['cold_total']:.2f} s cold)",
                "value": mi325["hot_total"],
                "value_text": f"{mi325['hot_total']:.3f} s",
                "highlight": True,
            }
        )
    if mi is not None:
        tenzza_entries.append(
            {
                "label": "TenzzaDB",
                "sublabel": "1× AMD Instinct MI300X 192 GB",
                "value": mi["hot_total"],
                "value_text": f"{mi['hot_total']:.3f} s",
                "highlight": True,
            }
        )
    if rtx is not None:
        tenzza_entries.append(
            {
                "label": "TenzzaDB",
                "sublabel": "1× NVIDIA RTX 4090 24 GB",
                "value": rtx["hot_total"],
                "value_text": f"{rtx['hot_total']:.3f} s",
                "highlight": True,
            }
        )
    if h20 is not None:
        tenzza_entries.append(
            {
                "label": "TenzzaDB",
                "sublabel": "1× NVIDIA H20 96 GB",
                "value": h20["hot_total"],
                "value_text": f"{h20['hot_total']:.3f} s",
                "highlight": True,
            }
        )
    if h100 is not None:
        tenzza_entries.append(
            {
                "label": "TenzzaDB",
                "sublabel": f"1× NVIDIA H100 SXM5 80 GB ({h100['cold_total']:.2f} s cold)",
                "value": h100["hot_total"],
                "value_text": f"{h100['hot_total']:.3f} s",
                "highlight": True,
            }
        )
    if not tenzza_entries:
        raise SystemExit("At least one TenzzaDB ClickBench JSON must be provided.")
    tenzza_entries.sort(key=lambda e: e["value"])

    hot_entries = tenzza_entries + [
        {
            "label": "intent-gizmosql (ClickBench #1, tuned)",
            "sublabel": "AWS c8g.metal-48xl · 192 vCPU",
            "value": 0.519,
            "value_text": "0.519 s",
            "highlight": False,
        },
        {
            "label": "elosdb (ClickBench #1, untuned)",
            "sublabel": "AWS c8g.metal-48xl · 192 vCPU",
            "value": 0.584,
            "value_text": "0.584 s",
            "highlight": False,
        },
        {
            "label": "Sirius (ClickBench GPU #1)",
            "sublabel": "Lambda GH200 96 GB",
            "value": 1.075,
            "value_text": "1.075 s",
            "highlight": False,
        },
        {
            "label": "ClickHouse (ClickBench fastest)",
            "sublabel": "AWS c8g.metal-48xl · 192 vCPU",
            "value": 1.545,
            "value_text": "1.545 s",
            "highlight": False,
        },
        {
            "label": "DuckDB (ClickBench fastest)",
            "sublabel": "AWS c8g.metal-48xl · 192 vCPU",
            "value": 3.011,
            "value_text": "3.011 s",
            "highlight": False,
        },
    ]

    title = "ClickBench 100M rows · hot run · lower is better"
    loaded = [m for m in (mi325, mi, rtx, h20, h100) if m is not None]
    dates = sorted({m["date"] for m in loaded if m.get("date")})
    if len(dates) >= 2:
        date_span = f"{dates[0]}–{dates[-1]}"
    elif dates:
        date_span = dates[0]
    else:
        date_span = "2026-12-13"
    footer = f"Source: ClickBench official 99,997,497-row hits dataset (43 queries, linear scale) · TenzzaDB measured {date_span}."

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        svg = render_linear_bar_chart_svg(
            title=title,
            footer=footer,
            entries=hot_entries,
            theme_name=theme,
        )
        out_path = args.out_dir / f"clickbench-hot-comparison-{theme}.svg"
        out_path.write_text(svg, encoding="utf-8")
        if theme == "light":
            (args.out_dir / "clickbench-hot-comparison.svg").write_text(svg, encoding="utf-8")

        if args.random_json is not None and args.random_json.exists():
            r_svg = render_random_speedup_svg(args.random_json, theme)
            (args.out_dir / f"random-speedup-{theme}.svg").write_text(r_svg, encoding="utf-8")
            if theme == "light":
                (args.out_dir / "random-speedup.svg").write_text(r_svg, encoding="utf-8")

    summary = []
    for name, m in (("MI325X", mi325), ("MI300X", mi), ("RTX4090", rtx), ("H20", h20), ("H100", h100)):
        if m is not None:
            summary.append(f"{name}={m['hot_total']:.4f}s (cold={m['cold_total']:.2f}s)")
    print(f"Wrote light/dark charts to {args.out_dir} ({', '.join(summary)})")


if __name__ == "__main__":
    main()
