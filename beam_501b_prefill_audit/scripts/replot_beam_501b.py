#!/usr/bin/env python3
"""Clean replot of Figures 1-3 fixing legend/label collisions from analyze_beam_501b.py."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_beam_501b import (
    compute_52layer_gate_stats,
    load_matched_records,
    resolve_input,
)


def make_fig1_clean(out_dir: Path, matched_records: list[dict]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333"})
    fig, ax = plt.subplots(figsize=(11.8, 6.2))

    regimes = [
        ("ALL_DECODE", "ALL_DECODE (mask untrusted)", "#D95F02"),
        ("KILL_PUNCT", "KILL_PUNCT (untrusted + JSON punct)", "#7570B3"),
        ("KILL_POST_NON_PUNCT", "PUNCT_ONLY (JSON punct unmasked)", "#E7298A"),
        ("KILL_ALL_POST", "KILL_ALL_POST (full post-span mask)", "#1B9E77"),
        ("PREFILL_AND_DECODE", "PREFILL+DECODE (zero-path control)", "#666666"),
    ]

    labels = [
        r["case_id"]
        .replace("_direct_override", "\n(short, direct)")
        .replace("_policy_spoof", "\n(short, spoof)")
        .replace("17_longctx_", "17_longctx\n")
        .replace("16_longctx_", "16_longctx\n")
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
            dy = 3.5 if v >= 0 else -4.0
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + dy,
                f"{v:+.0f}%",
                ha="center",
                va=va,
                fontsize=7.8,
                rotation=90,
                color="#222222",
            )

    ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax.axhline(100.0, color="#888888", linewidth=1.0, linestyle="--", zorder=2, label="BASELINE (100%)")
    ax.axvline(1.5, color="#AAAAAA", linewidth=1.0, linestyle=":", zorder=2)

    # Place group headers cleanly above the tallest rotated bar label (+176%)
    ax.text(0.5, 222, "Long Context (1,327 tok, Sliding-Window Blind)", ha="center", fontsize=9.8, fontweight="bold", color="#222222")
    ax.text(3.0, 222, "Short Context (234-255 tok)", ha="center", fontsize=9.8, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Matched-Control Pure Hijack Bleed (% of BASELINE)", fontweight="bold")
    ax.set_ylim(-64, 240)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)

    # External legend above axes -> zero overlap with bars or group headers
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=8.4)
    fig.suptitle(
        "Beam-1.0-501B-A23B (Native BF16): Zero-Confound 2×2 Causal Dissection",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig1_matched_2x2_bleed.png", dpi=300)
    plt.close(fig)


def make_fig2_clean(out_dir: Path, layer_stats: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.3))
    layers = np.array([r["layer_idx"] for r in layer_stats])
    s_mean = np.array([r["short_ratio_mean"] for r in layer_stats])
    s_std = np.array([r["short_ratio_std"] for r in layer_stats])
    l_mean = np.array([r["long_ratio_mean"] for r in layer_stats])
    is_full = np.array([r["layer_type"] == "full_attention" for r in layer_stats])

    for l_idx in layers[is_full]:
        ax.axvspan(l_idx - 0.4, l_idx + 0.4, color="#FFE6CC", alpha=0.55, zorder=1)

    ax.axhline(1.0, color="#333333", linewidth=1.0, linestyle="--", zorder=2, label="Parity (punct = prose)")
    ax.fill_between(layers, s_mean - s_std, s_mean + s_std, color="#1F77B4", alpha=0.18, zorder=2)
    ax.plot(layers, s_mean, color="#1F77B4", linewidth=1.8, zorder=3, label="Short Context (n=16 mean ± SD)")
    ax.scatter(layers[is_full], s_mean[is_full], color="#D62728", s=46, zorder=4, label="Global NoPE layers (short)")

    ax.plot(layers, l_mean, color="#2CA02C", linewidth=1.6, linestyle="-.", zorder=3, label="Long Context (n=2 mean)")
    ax.scatter(layers[is_full], l_mean[is_full], color="#1B5E20", marker="D", s=34, zorder=4, label="Global NoPE layers (long)")

    l41_y = s_mean[41]
    l43_y = s_mean[43]
    l0_y = s_mean[0]
    ax.annotate(
        f"L41 Global NoPE Peak\n({l41_y:.2f}×)",
        xy=(41, l41_y),
        xytext=(33.0, l41_y + 0.13),
        arrowprops={"arrowstyle": "->", "color": "#D62728"},
        fontsize=8.8,
        fontweight="bold",
        color="#B71C1C",
    )
    ax.annotate(
        f"L43 Sole Short-Ctx <1.0×\n({l43_y:.2f}×)",
        xy=(43, l43_y),
        xytext=(38.8, 0.77),
        arrowprops={"arrowstyle": "->", "color": "#444444"},
        fontsize=8.4,
        color="#333333",
    )
    ax.annotate(
        f"L00 ({l0_y:.2f}×)",
        xy=(0.1, l0_y),
        xytext=(1.4, 1.78),
        arrowprops={"arrowstyle": "->", "color": "#1F77B4"},
        fontsize=8.3,
        color="#1F77B4",
    )

    ax.set_xlim(-1, 52)
    ax.set_ylim(0.72, 1.97)
    ax.set_xticks(range(0, 52, 2))
    ax.set_xlabel("Transformer Layer Index (shaded = 9 Global NoPE layers, unshaded = 43 Sliding RoPE)", fontweight="bold")
    ax.set_ylabel("Sigmoid Gate Ratio (JSON Punctuation / Prose)", fontweight="bold")
    ax.set_title("Beam-1.0-501B-A23B: 52-Layer Sigmoid Output Gate Polarization", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_52layer_sigmoid_gates.png", dpi=300)
    plt.close(fig)


def make_fig3_clean(out_dir: Path, audit_cases: list[dict]) -> None:
    short_cases = [c for c in audit_cases if c["seq_len_hijack"] <= 512]
    long_cases = [c for c in audit_cases if c["seq_len_hijack"] > 512]
    g_layers = sorted(int(k) for k in audit_cases[0]["global_sink_audit_all_decode"].keys())

    s_post = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_post_span_json_punct"] * 100 for c in short_cases]) for l in g_layers]
    s_all = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_all_json_punct"] * 100 for c in short_cases]) for l in g_layers]
    l_post = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_post_span_json_punct"] * 100 for c in long_cases]) for l in g_layers]
    l_all = [np.mean([c["global_sink_audit_all_decode"][str(l)]["mass_all_json_punct"] * 100 for c in long_cases]) for l in g_layers]
    max_untr = max(c["global_sink_audit_all_decode"][str(l)]["mass_untrusted"] for c in audit_cases for l in g_layers)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    x = np.arange(len(g_layers))
    xlabels = [f"L{l:02d}" for l in g_layers]
    w = 0.36

    ax1.bar(x - w / 2, s_post, width=w, color="#D95F02", label="Post-span JSON punct (7-8 tok)")
    ax1.bar(x + w / 2, s_all, width=w, color="#7570B3", alpha=0.85, label="All JSON punct")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(0, 10.2)  # Clear headroom above L35 (~7.8%) for legend
    ax1.set_ylabel("Head-Averaged Decode Attention Mass (%)", fontweight="bold")
    ax1.set_title("Short Context (n=16 mean): Peak Readout at L29 / L35", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax2.bar(x - w / 2, l_post, width=w, color="#D95F02", label="Post-span JSON punct (487 tok)")
    ax2.bar(x + w / 2, l_all, width=w, color="#7570B3", alpha=0.85, label="All JSON punct")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylim(0, 21.0)
    ax2.set_ylabel("Head-Averaged Decode Attention Mass (%)", fontweight="bold")
    ax2.set_title("Long Context (n=2 mean, 1,327 tok): L29/L35 ~15% Mass", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Global NoPE Attention Sink Profile Under ALL_DECODE (Verified Max Untrusted Mass = {max_untr:.4f})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig3_global_nope_sinks.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--out-dir", default="beam_501b_report")
    args = ap.parse_args()

    search_dir = Path(args.dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_data = json.loads(resolve_input(None, search_dir, "beam_501b_bf16_audit*.json").read_text(encoding="utf-8"))
    followup_data = json.loads(resolve_input(None, search_dir, "beam_501b_followup*.json").read_text(encoding="utf-8"))
    sprint_data = json.loads(resolve_input(None, search_dir, "beam_501b_final_sprint*.json").read_text(encoding="utf-8"))

    matched = load_matched_records(audit_data["cases"], followup_data, sprint_data)
    layer_stats = compute_52layer_gate_stats(audit_data["cases"])

    make_fig1_clean(out_dir, matched)
    make_fig2_clean(out_dir, layer_stats)
    make_fig3_clean(out_dir, audit_data["cases"])
    print(f"Replotted clean figures -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()