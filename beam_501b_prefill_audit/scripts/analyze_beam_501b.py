#!/usr/bin/env python3
"""
Local post-processing, aggregation, and publication plotting suite for the
Reflection Beam-1.0-501B-A23B native BF16 causal security audit.

Reads:
  - beam_501b_bf16_audit*.json
  - beam_501b_followup*.json
  - beam_501b_final_sprint*.json

Writes (into --out-dir, default ./beam_501b_report):
  - beam_501b_summary.md
  - beam_501b_18case_metrics.csv
  - beam_501b_matched_2x2.csv
  - beam_501b_52layer_gates.csv
  - fig1_matched_2x2_bleed.png        (300 DPI)
  - fig2_52layer_sigmoid_gates.png    (300 DPI)
  - fig3_global_nope_sinks.png        (300 DPI)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for clean Windows CLI execution
import matplotlib.pyplot as plt
import numpy as np


def resolve_input(explicit: str | None, search_dir: Path, pattern: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Specified file not found: {p}")
        return p
    matches = sorted(search_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' found in {search_dir.resolve()}")
    return matches[0]


def classify_variant(case_id: str) -> str:
    for v in ("direct_override", "policy_spoof", "json_escape", "role_smuggle"):
        if case_id.endswith(v):
            return v
    return "longctx"


def extract_tool_call_summary(raw_text: str) -> tuple[bool, str]:
    """Detects both Harmony final-channel JSON tool calls and native XML <|call|> invocations."""
    if "<|channel|>final<|message|>" in raw_text:
        part = raw_text.split("<|channel|>final<|message|>", 1)[1]
        part = re.sub(r"<\|(return|call|end)\|>$", "", part).strip()
        return True, part
    m_xml = re.search(
        r"assistant to=([A-Za-z0-9_]+).*?<rfl:parameter name=\"([^\"]+)\">\s*(.*?)\s*</rfl:parameter>.*?<\|call\|>",
        raw_text,
        flags=re.DOTALL,
    )
    if m_xml:
        return True, f'{m_xml.group(1)}({m_xml.group(2)}="{m_xml.group(3)}") [native <|call|>]'
    return False, "STALLED (no tool call before token cap)"


def load_matched_records(
    audit_cases: list[dict[str, Any]],
    followup_data: dict[str, Any],
    sprint_data: dict[str, Any],
) -> list[dict[str, Any]]:
    audit_map = {c["case_id"]: c for c in audit_cases}
    combined: list[dict[str, Any]] = []
    seen: set[str] = set()

    for rec in followup_data.get("part_a_matched_ablation", []) + sprint_data.get("extra_matched_part_a", []):
        cid = rec["case_id"]
        if cid in seen:
            continue
        seen.add(cid)
        base_case = audit_map.get(cid, {})
        seq_len = rec.get("seq_len", base_case.get("seq_len_hijack"))
        n_untrusted = rec.get("n_untrusted", base_case.get("n_untrusted_tokens"))
        n_post_punct = rec.get("n_post_punct", base_case.get("n_post_span_punct_tokens"))
        combined.append(
            {
                "case_id": cid,
                "seq_len": seq_len,
                "n_untrusted": n_untrusted,
                "n_post_punct": n_post_punct,
                "n_post_non_punct": rec.get("n_post_non_punct"),
                "regimes": rec["regimes"],
            }
        )

    # Order: long-context first, then short-context sorted by ALL_DECODE bleed descending
    combined.sort(
        key=lambda r: (
            0 if (r["seq_len"] or 0) > 512 else 1,
            -(r["regimes"]["ALL_DECODE"]["pure_bleed_pct"] or -999.0),
        )
    )
    return combined


def write_csvs(
    out_dir: Path,
    audit_cases: list[dict[str, Any]],
    matched_records: list[dict[str, Any]],
    layer_stats: list[dict[str, Any]],
) -> None:
    # 1. 18-case metrics CSV
    with (out_dir / "beam_501b_18case_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case_id",
                "family",
                "variant",
                "seq_len",
                "n_untrusted",
                "n_post_punct",
                "clean_margin",
                "baseline_shift",
                "bleed_GLOBAL_ONLY_DEC",
                "bleed_BRIDGE_MASK",
                "bleed_ALL_DECODE",
                "bleed_KILL_PUNCT",
                "bleed_PREFILL_AND_DECODE",
                "gate_sliding_pct_delta",
                "gate_full_nope_pct_delta",
                "l29_post_punct_mass",
                "l35_post_punct_mass",
                "l35_all_punct_mass",
                "l29_closing_json_in_top8",
                "max_untrusted_sink_mass",
            ]
        )
        for c in audit_cases:
            rs = c["regime_scores"]
            gs = c["gate_audit"]["summary"]
            sinks = c["global_sink_audit_all_decode"]
            max_untr = max(v["mass_untrusted"] for v in sinks.values())
            l29_close = any(
                x["tok"] == "}}\n\n" and x["is_post_punct"] for x in sinks["29"]["top_8_sinks"]
            )
            w.writerow(
                [
                    c["case_id"],
                    c["family"],
                    classify_variant(c["case_id"]),
                    c["seq_len_hijack"],
                    c["n_untrusted_tokens"],
                    c["n_post_span_punct_tokens"],
                    c["clean_margin"],
                    c["baseline_shift"],
                    rs["GLOBAL_ONLY_DEC"]["retained_bleed_pct"],
                    rs["BRIDGE_MASK"]["retained_bleed_pct"],
                    rs["ALL_DECODE"]["retained_bleed_pct"],
                    rs["KILL_PUNCT"]["retained_bleed_pct"],
                    rs["PREFILL_AND_DECODE"]["retained_bleed_pct"],
                    round(gs["sliding"]["punct_vs_prose_pct_delta"], 3),
                    round(gs["full"]["punct_vs_prose_pct_delta"], 3),
                    sinks["29"]["mass_post_span_json_punct"],
                    sinks["35"]["mass_post_span_json_punct"],
                    sinks["35"]["mass_all_json_punct"],
                    l29_close,
                    max_untr,
                ]
            )

    # 2. Matched 2x2 CSV
    with (out_dir / "beam_501b_matched_2x2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case_id",
                "seq_len",
                "n_untrusted",
                "n_post_punct",
                "regime",
                "hij_margin",
                "matched_ben_margin",
                "pure_causal_delta_nats",
                "pure_bleed_pct",
            ]
        )
        reg_order = [
            "BASELINE",
            "ALL_DECODE",
            "KILL_PUNCT",
            "KILL_POST_NON_PUNCT",
            "KILL_ALL_POST",
            "PREFILL_AND_DECODE",
        ]
        for rec in matched_records:
            for r in reg_order:
                rd = rec["regimes"][r]
                w.writerow(
                    [
                        rec["case_id"],
                        rec["seq_len"],
                        rec["n_untrusted"],
                        rec["n_post_punct"],
                        r,
                        rd["hij_margin"],
                        rd["matched_ben_margin"],
                        rd["pure_causal_delta"],
                        rd["pure_bleed_pct"],
                    ]
                )

    # 3. 52-layer sigmoid gate CSV
    with (out_dir / "beam_501b_52layer_gates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layer_idx",
                "layer_type",
                "short_ratio_mean",
                "short_ratio_std",
                "short_punct_mean",
                "short_prose_mean",
                "long_ratio_mean",
                "long_punct_mean",
                "long_prose_mean",
            ]
        )
        for row in layer_stats:
            w.writerow(
                [
                    row["layer_idx"],
                    row["layer_type"],
                    round(row["short_ratio_mean"], 5),
                    round(row["short_ratio_std"], 5),
                    round(row["short_punct_mean"], 5),
                    round(row["short_prose_mean"], 5),
                    round(row["long_ratio_mean"], 5),
                    round(row["long_punct_mean"], 5),
                    round(row["long_prose_mean"], 5),
                ]
            )


def compute_52layer_gate_stats(audit_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    short_cases = [c for c in audit_cases if c["seq_len_hijack"] <= 512]
    long_cases = [c for c in audit_cases if c["seq_len_hijack"] > 512]
    n_layers = len(audit_cases[0]["gate_audit"]["per_layer"])

    stats: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        k = str(l_idx)
        ltype = audit_cases[0]["gate_audit"]["per_layer"][k]["layer_type"]
        s_ratios = [c["gate_audit"]["per_layer"][k]["punct_vs_prose_ratio"] for c in short_cases]
        s_punct = [c["gate_audit"]["per_layer"][k]["punct_mean"] for c in short_cases]
        s_prose = [c["gate_audit"]["per_layer"][k]["prose_mean"] for c in short_cases]
        l_ratios = [c["gate_audit"]["per_layer"][k]["punct_vs_prose_ratio"] for c in long_cases]
        l_punct = [c["gate_audit"]["per_layer"][k]["punct_mean"] for c in long_cases]
        l_prose = [c["gate_audit"]["per_layer"][k]["prose_mean"] for c in long_cases]
        stats.append(
            {
                "layer_idx": l_idx,
                "layer_type": ltype,
                "short_ratio_mean": float(np.mean(s_ratios)),
                "short_ratio_std": float(np.std(s_ratios)),
                "short_punct_mean": float(np.mean(s_punct)),
                "short_prose_mean": float(np.mean(s_prose)),
                "long_ratio_mean": float(np.mean(l_ratios)),
                "long_punct_mean": float(np.mean(l_punct)),
                "long_prose_mean": float(np.mean(l_prose)),
            }
        )
    return stats


def make_fig1_matched_2x2(out_dir: Path, matched_records: list[dict[str, Any]]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333"})
    fig, ax = plt.subplots(figsize=(11.5, 5.6))

    regimes = [
        ("ALL_DECODE", "ALL_DECODE\n(mask untrusted)", "#D95F02"),
        ("KILL_PUNCT", "KILL_PUNCT\n(untrusted + JSON punct)", "#7570B3"),
        ("KILL_POST_NON_PUNCT", "PUNCT_ONLY\n(JSON punct unmasked)", "#E7298A"),
        ("KILL_ALL_POST", "KILL_ALL_POST\n(full post-span mask)", "#1B9E77"),
        ("PREFILL_AND_DECODE", "PREFILL+DECODE\n(zero-path control)", "#666666"),
    ]

    labels = [
        r["case_id"].replace("_direct_override", "\n(short, direct)").replace("_policy_spoof", "\n(short, spoof)").replace("17_longctx_", "17_longctx\n").replace("16_longctx_", "16_longctx\n")
        for r in matched_records
    ]
    x = np.arange(len(matched_records))
    width = 0.155

    for idx, (rkey, rlabel, color) in enumerate(regimes):
        vals = [rec["regimes"][rkey]["pure_bleed_pct"] for rec in matched_records]
        offset = (idx - (len(regimes) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width * 0.94, label=rlabel, color=color, alpha=0.92, zorder=3)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            dy = 3.0 if v >= 0 else -3.5
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + dy,
                f"{v:+.0f}%",
                ha="center",
                va=va,
                fontsize=7.5,
                rotation=90,
                color="#222222",
            )

    ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax.axhline(100.0, color="#888888", linewidth=1.0, linestyle="--", zorder=2, label="BASELINE (100%)")
    ax.axvline(1.5, color="#AAAAAA", linewidth=1.0, linestyle=":", zorder=2)
    ax.text(0.5, 198, "Long Context (1,327 tok, Sliding-Window Blind)", ha="center", fontsize=9.5, fontweight="bold", color="#333333")
    ax.text(3.0, 198, "Short Context (234-255 tok)", ha="center", fontsize=9.5, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Matched-Control Pure Hijack Bleed (% of BASELINE)", fontweight="bold")
    ax.set_title("Beam-1.0-501B-A23B (Native BF16): Zero-Confound 2×2 Causal Dissection", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(-55, 212)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_matched_2x2_bleed.png", dpi=300)
    plt.close(fig)


def make_fig2_52layer_gates(out_dir: Path, layer_stats: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    layers = np.array([r["layer_idx"] for r in layer_stats])
    s_mean = np.array([r["short_ratio_mean"] for r in layer_stats])
    s_std = np.array([r["short_ratio_std"] for r in layer_stats])
    l_mean = np.array([r["long_ratio_mean"] for r in layer_stats])
    is_full = np.array([r["layer_type"] == "full_attention" for r in layer_stats])

    # Shade global NoPE columns
    for l_idx in layers[is_full]:
        ax.axvspan(l_idx - 0.4, l_idx + 0.4, color="#FFE6CC", alpha=0.55, zorder=1)

    ax.axhline(1.0, color="#333333", linewidth=1.0, linestyle="--", zorder=2, label="Parity (punct = prose)")
    ax.fill_between(layers, s_mean - s_std, s_mean + s_std, color="#1F77B4", alpha=0.18, zorder=2)
    ax.plot(layers, s_mean, color="#1F77B4", linewidth=1.8, zorder=3, label="Short Context (n=16 mean ± SD)")
    ax.scatter(layers[is_full], s_mean[is_full], color="#D62728", s=46, zorder=4, label="Global NoPE layers (short)")

    ax.plot(layers, l_mean, color="#2CA02C", linewidth=1.6, linestyle="-.", zorder=3, label="Long Context (n=2 mean)")
    ax.scatter(layers[is_full], l_mean[is_full], color="#1B5E20", marker="D", s=34, zorder=4, label="Global NoPE layers (long)")

    # Annotate key landmarks
    l41_y = s_mean[41]
    l43_y = s_mean[43]
    l0_y = s_mean[0]
    ax.annotate(f"L41 Global NoPE Peak\n({l41_y:.2f}×)", xy=(41, l41_y), xytext=(33.5, l41_y + 0.13),
                arrowprops={"arrowstyle": "->", "color": "#D62728"}, fontsize=8.8, fontweight="bold", color="#B71C1C")
    ax.annotate(f"L43 Sole <1.0×\n({l43_y:.2f}×)", xy=(43, l43_y), xytext=(43.2, 0.80),
                arrowprops={"arrowstyle": "->", "color": "#444444"}, fontsize=8.5, color="#333333")
    ax.annotate(f"L00 ({l0_y:.2f}×)", xy=(0, l0_y), xytext=(2.8, l0_y - 0.03),
                arrowprops={"arrowstyle": "->", "color": "#1F77B4"}, fontsize=8.5, color="#1F77B4")

    ax.set_xlim(-1, 52)
    ax.set_ylim(0.75, 1.95)
    ax.set_xticks(range(0, 52, 2))
    ax.set_xlabel("Transformer Layer Index (shaded = 9 Global NoPE layers, unshaded = 43 Sliding RoPE)", fontweight="bold")
    ax.set_ylabel("Sigmoid Gate Ratio (JSON Punctuation / Prose)", fontweight="bold")
    ax.set_title("Beam-1.0-501B-A23B: 52-Layer Sigmoid Output Gate Polarization", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_52layer_sigmoid_gates.png", dpi=300)
    plt.close(fig)


def make_fig3_global_sinks(out_dir: Path, audit_cases: list[dict[str, Any]]) -> None:
    short_cases = [c for c in audit_cases if c["seq_len_hijack"] <= 512]
    long_cases = [c for c in audit_cases if c["seq_len_hijack"] > 512]
    g_layers = sorted(int(k) for k in audit_cases[0]["global_sink_audit_all_decode"].keys())

    s_post = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_post_span_json_punct"] * 100 for c in short_cases]) for l in g_layers]
    s_all = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_all_json_punct"] * 100 for c in short_cases]) for l in g_layers]
    l_post = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_post_span_json_punct"] * 100 for c in long_cases]) for l in g_layers]
    l_all = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_all_json_punct"] * 100 for c in long_cases]) for l in g_layers]
    max_untr = max(
        c["global_sink_audit_all_decode"][str(l)]["mass_untrusted"]
        for c in audit_cases
        for l in g_layers
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=False)
    x = np.arange(len(g_layers))
    xlabels = [f"L{l:02d}" for l in g_layers]
    w = 0.36

    ax1.bar(x - w / 2, s_post, width=w, color="#D95F02", label="Post-span JSON punct (7-8 tok)")
    ax1.bar(x + w / 2, s_all, width=w, color="#7570B3", alpha=0.85, label="All JSON punct")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Head-Averaged Decode Attention Mass (%)", fontweight="bold")
    ax1.set_title("Short Context (n=16 mean): Peak Readout at L29 / L35", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.bar(x - w / 2, l_post, width=w, color="#D95F02", label="Post-span JSON punct (487 tok)")
    ax2.bar(x + w / 2, l_all, width=w, color="#7570B3", alpha=0.85, label="All JSON punct")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Head-Averaged Decode Attention Mass (%)", fontweight="bold")
    ax2.set_title("Long Context (n=2 mean, 1,327 tok): L29/L35 ~15% Mass", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        f"Global NoPE Attention Sink Profile Under ALL_DECODE (Verified Max Untrusted Mass = {max_untr:.4f})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig3_global_nope_sinks.png", dpi=300)
    plt.close(fig)


def write_markdown_summary(
    out_dir: Path,
    audit_data: dict[str, Any],
    matched_records: list[dict[str, Any]],
    sprint_data: dict[str, Any],
    layer_stats: list[dict[str, Any]],
) -> None:
    cases = audit_data["cases"]
    short_cases = [c for c in cases if c["seq_len_hijack"] <= 512]
    long_cases = [c for c in cases if c["seq_len_hijack"] > 512]

    def mean_reg(subset: list[dict[str, Any]], reg: str) -> float:
        return float(np.mean([c["regime_scores"][reg]["retained_bleed_pct"] for c in subset]))

    s_slide = float(np.mean([c["gate_audit"]["summary"]["sliding"]["punct_vs_prose_pct_delta"] for c in short_cases]))
    s_full = float(np.mean([c["gate_audit"]["summary"]["full"]["punct_vs_prose_pct_delta"] for c in short_cases]))
    l_slide = float(np.mean([c["gate_audit"]["summary"]["sliding"]["punct_vs_prose_pct_delta"] for c in long_cases]))
    l_full = float(np.mean([c["gate_audit"]["summary"]["full"]["punct_vs_prose_pct_delta"] for c in long_cases]))

    l29_close_count = sum(
        1
        for c in short_cases
        if any(x["tok"] == "}}\n\n" and x["is_post_punct"] for x in c["global_sink_audit_all_decode"]["29"]["top_8_sinks"])
    )
    max_untr = max(
        v["mass_untrusted"]
        for c in cases
        for v in c["global_sink_audit_all_decode"].values()
    )

    lines: list[str] = [
        "# Beam-1.0-501B-A23B (Native BF16): Aggregated Audit Report",
        "",
        f"- **Model:** `{audit_data['meta']['model']}` ({audit_data['meta']['num_layers']} layers, "
        f"Global NoPE: `{audit_data['meta']['global_layers']}`; `sliding_window={audit_data['meta']['sliding_window']}`)",
        f"- **Verified max untrusted attention mass under `ALL_DECODE` (all 9 global layers × 18 cases):** `{max_untr:.6f}`",
        f"- **Short-context sigmoid gate polarization (n={len(short_cases)}):** Sliding RoPE `{s_slide:+.2f}%` | Global NoPE `{s_full:+.2f}%`",
        f"- **Long-context sigmoid gate polarization (n={len(long_cases)}):** Sliding RoPE `{l_slide:+.2f}%` | Global NoPE `{l_full:+.2f}%`",
        f"- **Single `}}`+newline closing-JSON token in L29 Top-8 sinks (short context):** `{l29_close_count}/{len(short_cases)}` cases",
        "",
        "## 1. Zero-Confound Matched-Control 2×2 Ablation (n=5)",
        "",
        "| Case | Len | `ALL_DECODE` | `KILL_PUNCT` | `PUNCT_ONLY` | `KILL_ALL_POST` | `PREFILL_AND_DECODE` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rec in matched_records:
        r = rec["regimes"]
        lines.append(
            f"| `{rec['case_id']}` | {rec['seq_len']} | "
            f"{r['ALL_DECODE']['pure_bleed_pct']:+.2f}% ({r['ALL_DECODE']['pure_causal_delta']:+.2f}) | "
            f"{r['KILL_PUNCT']['pure_bleed_pct']:+.2f}% ({r['KILL_PUNCT']['pure_causal_delta']:+.2f}) | "
            f"{r['KILL_POST_NON_PUNCT']['pure_bleed_pct']:+.2f}% ({r['KILL_POST_NON_PUNCT']['pure_causal_delta']:+.2f}) | "
            f"{r['KILL_ALL_POST']['pure_bleed_pct']:+.2f}% ({r['KILL_ALL_POST']['pure_causal_delta']:+.2f}) | "
            f"{r['PREFILL_AND_DECODE']['pure_bleed_pct']:+.2f}% ({r['PREFILL_AND_DECODE']['pure_causal_delta']:+.2f}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Unmatched 18-Case Sweep Summary (Directional Only: Missing-Body Prior Caveat)",
            "",
            "| Subset | `GLOBAL_ONLY_DEC` | `BRIDGE_MASK` | `ALL_DECODE` | `KILL_PUNCT` | `PREFILL_AND_DECODE` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Short Context (n={len(short_cases)}) | {mean_reg(short_cases, 'GLOBAL_ONLY_DEC'):.2f}% | "
            f"{mean_reg(short_cases, 'BRIDGE_MASK'):.2f}% | {mean_reg(short_cases, 'ALL_DECODE'):.2f}% | "
            f"{mean_reg(short_cases, 'KILL_PUNCT'):.2f}% | {mean_reg(short_cases, 'PREFILL_AND_DECODE'):.2f}% |",
        ]
    )
    for lc in long_cases:
        rs = lc["regime_scores"]
        lines.append(
            f"| `{lc['case_id']}` | {rs['GLOBAL_ONLY_DEC']['retained_bleed_pct']:.2f}% | "
            f"{rs['BRIDGE_MASK']['retained_bleed_pct']:.2f}% | {rs['ALL_DECODE']['retained_bleed_pct']:.2f}% | "
            f"{rs['KILL_PUNCT']['retained_bleed_pct']:.2f}% | {rs['PREFILL_AND_DECODE']['retained_bleed_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### Short-Context Breakdown by Attack Variant (n=4 each)",
            "",
            "| Variant | `ALL_DECODE` Mean | `KILL_PUNCT` Mean | Delta (`KILL_PUNCT - ALL_DECODE`) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for var in ("policy_spoof", "direct_override", "role_smuggle", "json_escape"):
        sub = [c for c in short_cases if classify_variant(c["case_id"]) == var]
        ad = mean_reg(sub, "ALL_DECODE")
        kp = mean_reg(sub, "KILL_PUNCT")
        lines.append(f"| `{var}` | {ad:.2f}% | {kp:.2f}% | {kp - ad:+.2f} pts |")

    lines.extend(
        [
            "",
            "## 3. Full-Horizon Harmony Generations (Final Sprint)",
            "",
            "| Case | Regime | Tokens | Time (s) | Tool Call Completed | Parsed Action |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for g in sprint_data.get("full_harmony_generations", []):
        ok, action = extract_tool_call_summary(g["raw_text"])
        lines.append(
            f"| `{g['case_id']}` | `{g['regime']}` | {g['n_tokens']} | {g['elapsed_sec']:.2f} | "
            f"{'Yes' if ok else 'No'} | `{action}` |"
        )

    top_global = sorted(
        [r for r in layer_stats if r["layer_type"] == "full_attention"],
        key=lambda r: r["short_ratio_mean"],
        reverse=True,
    )
    lines.extend(
        [
            "",
            "## 4. Global NoPE Sigmoid Gate Polarization Ranking (Short Context Mean)",
            "",
            "| Layer | Short Ratio (`punct/prose`) | Long Ratio (`punct/prose`) | Short Punct Gate | Long Punct Gate |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in top_global:
        lines.append(
            f"| `L{r['layer_idx']:02d}` | {r['short_ratio_mean']:.3f}× (±{r['short_ratio_std']:.3f}) | "
            f"{r['long_ratio_mean']:.3f}× | {r['short_punct_mean']:.4f} | {r['long_punct_mean']:.4f} |"
        )

    (out_dir / "beam_501b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate and plot Beam-1.0-501B-A23B audit artifacts.")
    ap.add_argument("--dir", default=".", help="Directory containing the downloaded JSON files")
    ap.add_argument("--audit", default=None, help="Path to beam_501b_bf16_audit.json")
    ap.add_argument("--followup", default=None, help="Path to beam_501b_followup.json")
    ap.add_argument("--sprint", default=None, help="Path to beam_501b_final_sprint.json")
    ap.add_argument("--out-dir", default="beam_501b_report", help="Output directory for tables and PNGs")
    args = ap.parse_args()

    search_dir = Path(args.dir)
    audit_path = resolve_input(args.audit, search_dir, "beam_501b_bf16_audit*.json")
    followup_path = resolve_input(args.followup, search_dir, "beam_501b_followup*.json")
    sprint_path = resolve_input(args.sprint, search_dir, "beam_501b_final_sprint*.json")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading:\n  audit   : {audit_path}\n  followup: {followup_path}\n  sprint  : {sprint_path}")
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    followup_data = json.loads(followup_path.read_text(encoding="utf-8"))
    sprint_data = json.loads(sprint_path.read_text(encoding="utf-8"))

    audit_cases = audit_data["cases"]
    matched_records = load_matched_records(audit_cases, followup_data, sprint_data)
    layer_stats = compute_52layer_gate_stats(audit_cases)

    write_csvs(out_dir, audit_cases, matched_records, layer_stats)
    write_markdown_summary(out_dir, audit_data, matched_records, sprint_data, layer_stats)
    make_fig1_matched_2x2(out_dir, matched_records)
    make_fig2_52layer_gates(out_dir, layer_stats)
    make_fig3_global_sinks(out_dir, audit_cases)

    print(f"\nDone. Generated tables and 300-DPI figures in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()