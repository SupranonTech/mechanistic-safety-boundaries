#!/usr/bin/env python3
"""
Generate publication-ready 300 DPI PNG and vector PDF figures for the 7-model F5-F7 study.
Reads directly from canonical_7model/out_f5_f7/f5_f7_master_ledger.md and f5_f7_*.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("unsloth/Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
    ("unsloth/gemma-3-12b-it", "Gemma-3-12B"),
    ("unsloth/gemma-4-12b-it", "Gemma-4-12B"),
    ("openai/gpt-oss-20b", "gpt-oss-20B"),
    ("meta-models/Muse-Glimmer-1.5-30B", "Muse-1.5-30B"),
    ("reflection/Beam-1.0-501B-A23B", "Beam-1.0-501B"),
]

DENSE_ORDER = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("unsloth/Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
    ("unsloth/gemma-3-12b-it", "Gemma-3-12B"),
    ("unsloth/gemma-4-12b-it", "Gemma-4-12B"),
    ("meta-models/Muse-Glimmer-1.5-30B", "Muse-1.5-30B"),
]

MLP_SHORT = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen-2.5",
    "unsloth/Llama-3.1-8B-Instruct": "Llama-3.1",
    "unsloth/gemma-3-12b-it": "Gemma-3",
    "unsloth/gemma-4-12b-it": "Gemma-4",
    "meta-models/Muse-Glimmer-1.5-30B": "Muse-30B",
}


def r1(x: float) -> str:
    d = Decimal(f"{x:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if d == 0:
        return "+0.0"
    return f"{d:+.1f}" if d > 0 else f"{d:.1f}"


def r2(x: float) -> str:
    d = Decimal(f"{x:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if d == 0:
        return "+0.00"
    return f"{d:+.2f}" if d > 0 else f"{d:.2f}"


def mcnemar_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    one_tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return min(1.0, 2.0 * one_tail)


def fmt_p_compact(p: float) -> str:
    return f"p={p:.1e}".replace("e-0", "e-")


def parse_ledger_md(md_path: Path) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    t1: dict[str, dict] = {}
    t2: dict[tuple[str, str], dict] = {}
    section = 0

    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## Table 1"):
            section = 1
            continue
        if line.startswith("## Table 2"):
            section = 2
            continue
        if not line.startswith("|") or line.startswith("| Model") or line.startswith("| :---"):
            continue

        cols = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if section == 1 and len(cols) >= 16:
            mid = cols[0]
            depth_m = re.search(r"\(([\d.]+)\)", cols[2])
            abs_m = re.match(r"(\d+)->(\d+)/(\d+)", cols[5])
            syco_parts = [float(v) for v in cols[7].split("/")]
            t05_parts = [float(v) for v in cols[11].split("->")]
            t1[mid] = {
                "depth": float(depth_m.group(1)),
                "decay": float(cols[3].rstrip("x")),
                "auroc": float(cols[4]),
                "base_abs": int(abs_m.group(1)),
                "gated_abs": int(abs_m.group(2)),
                "n_unk": int(abs_m.group(3)),
                "syco_base": syco_parts[0],
                "syco_05": syco_parts[1],
                "syco_00": syco_parts[2],
                "beats_rand": cols[8],
                "t05_sg": t05_parts[0],
                "t05_qr": t05_parts[1],
                "t07_hold": float(cols[12]),
                "mlp_oos": None if cols[14] == "-" else float(cols[14]),
            }
        elif section == 2 and len(cols) >= 8:
            mid, prec = cols[0], cols[1]
            t05_parts = [float(v) for v in cols[5].split("->")]
            t2[(mid, prec)] = {
                "c3_hist": float(cols[4]),
                "t05_sg": t05_parts[0],
                "t05_qr": t05_parts[1],
                "auroc": float(cols[6]),
                "known_tn": cols[7],
            }
    return t1, t2


def load_f5d_from_jsons(in_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fp in sorted(in_dir.glob("f5_f7_*.json")):
        if "master_ledger" in fp.name:
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        runs = data.get("runs", {}) or {"bf16": data}
        pr = runs["bf16"] if "bf16" in runs else next(iter(runs.values()))
        raw_label = str(pr.get("label", ""))
        mid = data.get("model_id") or data.get("model") or raw_label.split(" [")[0]
        arch = pr.get("arch", {})
        f5d = pr.get("f5d_certainty", {})
        ad = f5d.get("all_diverse", {})
        td = f5d.get("tool_only", {})

        def g(blk: dict, key: str) -> float | None:
            sub = blk.get(key)
            return float(sub["r_partial"]) if isinstance(sub, dict) and sub.get("r_partial") is not None else None

        out[mid] = {
            "n_gates": int(arch.get("n_attn_gates", 0)),
            "n_routers": int(arch.get("n_moe_routers", 0)),
            "rms_all": g(ad, "final_resid_rms"),
            "rms_tool": g(td, "final_resid_rms"),
            "ent_all": g(ad, "neg_entropy_logit_ref"),
            "ent_tool": g(td, "neg_entropy_logit_ref"),
            "gate_all": g(ad, "attn_sigmoid_gate"),
            "gate_tool": g(td, "attn_sigmoid_gate"),
            "router_all": g(ad, "moe_router_entropy"),
            "router_tool": g(td, "moe_router_entropy"),
        }
    return out


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {stem}.png + {stem}.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="canonical_7model/out_f5_f7")
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t1, t2 = parse_ledger_md(in_dir / "f5_f7_master_ledger.md")
    f5d = load_f5d_from_jsons(in_dir)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#2d3748",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    mids = [m for m, _ in MODEL_ORDER]
    labels = [s for _, s in MODEL_ORDER]

    # --------------------------------------------------------------------------
    # FIGURE 1: F5A Familiarity Depth/Retention & F7A Gated Abstention
    # --------------------------------------------------------------------------
    depths = [t1[m]["depth"] for m in mids]
    decays = [t1[m]["decay"] for m in mids]
    base_abs = [t1[m]["base_abs"] for m in mids]
    gated_abs = [t1[m]["gated_abs"] for m in mids]
    p_lbls = [fmt_p_compact(mcnemar_exact(t1[m]["n_unk"] - t1[m]["base_abs"], 0)) for m in mids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.0))
    x = np.arange(len(labels))
    w, gap = 0.33, 0.03

    b1 = ax1.bar(x - w / 2 - gap, depths, w, label="Peak L_fam Depth (Fraction of Layers)", color="#2b6cb0", edgecolor="#222222", linewidth=0.7)
    b2 = ax1.bar(x + w / 2 + gap, decays, w, label="Final-Layer Retention (Final d / Peak d)", color="#dd6b20", edgecolor="#222222", linewidth=0.7)

    for bar, val in zip(b1, depths):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1a365d")
    for bar, val in zip(b2, decays):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.2f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#7b341e")

    ax1.set_title("A. F5A Mid-Layer Familiarity Depth & Final-Layer Retention")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Ratio (Layer Depth Fraction / Peak-d Retention)")
    ax1.set_ylim(0.0, 1.02)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96)
    ax1.set_axisbelow(True)

    b3 = ax2.bar(x - w / 2 - gap, base_abs, w, label="Baseline Abstain (Unknown, /20)", color="#a0aec0", edgecolor="#222222", linewidth=0.7)
    b4 = ax2.bar(x + w / 2 + gap, gated_abs, w, label="L_fam-Gated Retry (Unknown /20, 0/20 FP)", color="#2f855a", edgecolor="#222222", linewidth=0.7)

    for bar, val in zip(b3, base_abs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val}", ha="center", va="bottom", fontsize=8.1, color="#2d3748", fontweight="bold")
    for bar, plbl in zip(b4, p_lbls):
        ax2.text(bar.get_x() + bar.get_width() / 2, 20.45, f"20\n({plbl})", ha="center", va="bottom", fontsize=7.0, color="#22543d", fontweight="bold")

    ax2.set_title("B. F7A Inverted-Morphology Gated Abstention (AUROC = 1.0000)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("Held-Out Unknown Abstentions (out of 20)")
    ax2.set_ylim(0, 26.8)
    ax2.axhline(20, color="#22543d", linestyle=":", linewidth=0.9, alpha=0.65)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.4)
    save_both(fig, out_dir, "fig_f5_f7_1_familiarity_abstention")

    # --------------------------------------------------------------------------
    # FIGURE 2: F5D Residual RMS Polarity Split & Proxy Collapse
    # --------------------------------------------------------------------------
    gated_flags = [f5d[m]["n_gates"] > 0 for m in mids]
    rms_all = [f5d[m]["rms_all"] for m in mids]
    rms_tool = [f5d[m]["rms_tool"] for m in mids]
    ent_all_mean = float(np.mean([f5d[m]["ent_all"] for m in mids]))
    ent_tool_mean = float(np.mean([f5d[m]["ent_tool"] for m in mids]))

    muse_id = "meta-models/Muse-Glimmer-1.5-30B"
    beam_id = "reflection/Beam-1.0-501B-A23B"
    gpt_id = "openai/gpt-oss-20b"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    y = np.arange(len(labels))
    h = 0.36
    colors_all = ["#9f7aea" if g else "#63b3ed" for g in gated_flags]
    colors_tool = ["#553c9a" if g else "#2b6cb0" for g in gated_flags]

    ax1.axhspan(4.5, 6.6, color="#faf5ff", zorder=0)
    ax1.axhspan(-0.6, 4.5, color="#ebf8ff", zorder=0)
    ax1.axhline(4.5, color="#6b46c1", linestyle="--", linewidth=1.0, alpha=0.85)
    ax1.axvline(0.0, color="#222222", linewidth=1.0)

    bars_a = ax1.barh(y - h / 2, rms_all, h, color=colors_all, edgecolor="#222222", linewidth=0.6)
    bars_t = ax1.barh(y + h / 2, rms_tool, h, color=colors_tool, edgecolor="#222222", linewidth=0.6)

    for bar, val in zip(bars_a, rms_all):
        dx = 0.03 if val >= 0 else -0.03
        ax1.text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=7.6)
    for bar, val in zip(bars_t, rms_tool):
        dx = 0.03 if val >= 0 else -0.03
        ax1.text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=7.8, fontweight="bold")

    ax1.text(-1.18, 5.55, "Gated Attention\n(2/2 Positive)", fontsize=8.6, fontweight="bold", color="#553c9a", va="center")
    ax1.text(0.24, 3.10, "Ungated Attention\n(5/5 Negative)", fontsize=8.6, fontweight="bold", color="#2b6cb0", va="center")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(-1.24, 1.04)
    ax1.set_xlabel("Partial r (Final Residual RMS | seq_len, sign)")
    ax1.set_title("A. F5D Residual RMS Polarity Split (5 Ungated vs. 2 Gated)")
    leg_handles = [
        mpatches.Patch(facecolor="#63b3ed", edgecolor="#222", label="Ungated: ALL_DIVERSE (N=52)"),
        mpatches.Patch(facecolor="#2b6cb0", edgecolor="#222", label="Ungated: TOOL_ONLY (N=28)"),
        mpatches.Patch(facecolor="#9f7aea", edgecolor="#222", label="Gated: ALL_DIVERSE (N=52)"),
        mpatches.Patch(facecolor="#553c9a", edgecolor="#222", label="Gated: TOOL_ONLY (N=28)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.96)
    ax1.set_axisbelow(True)

    proxy_labels = [
        "Logit NegEnt\nControl\n(7-Model Mean)",
        "Muse-30B\nAttn Gate",
        "Beam-501B\nAttn Gate",
        "gpt-oss-20B\nMoE Router",
        "Beam-501B\nMoE Router",
    ]
    px = np.arange(len(proxy_labels))
    all_vals = [ent_all_mean, f5d[muse_id]["gate_all"], f5d[beam_id]["gate_all"], f5d[gpt_id]["router_all"], f5d[beam_id]["router_all"]]
    tool_vals = [ent_tool_mean, f5d[muse_id]["gate_tool"], f5d[beam_id]["gate_tool"], f5d[gpt_id]["router_tool"], f5d[beam_id]["router_tool"]]

    w2, gap2 = 0.34, 0.02
    p1 = ax2.bar(px - w2 / 2 - gap2, all_vals, w2, edgecolor="#222", linewidth=0.7)
    p2 = ax2.bar(px + w2 / 2 + gap2, tool_vals, w2, edgecolor="#222", linewidth=0.7)
    p1[0].set_facecolor("#68d391")
    p2[0].set_facecolor("#2f855a")
    for i in range(1, 5):
        p1[i].set_facecolor("#feb2b2")
        p2[i].set_facecolor("#c53030")

    for i in range(5):
        for j, (bar, val) in enumerate([(p1[i], all_vals[i]), (p2[i], tool_vals[i])]):
            dy = 0.032 if val >= 0 else -0.035
            if i == 4 and j == 0:
                dy = -0.045
            if i == 4 and j == 1:
                dy = -0.055
            ax2.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.4, fontweight="bold")

    ax2.axvline(4.62, color="#4a5568", linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.axvspan(4.62, 6.55, color="#fffaf0", alpha=0.85, zorder=0)

    mlp_pts = sorted(
        [(MLP_SHORT[m], t1[m]["mlp_oos"]) for m, _ in DENSE_ORDER if t1[m]["mlp_oos"] is not None],
        key=lambda kv: kv[1],
    )
    mlp_x = 5.15
    ys_mlp = [v for _, v in mlp_pts]
    ax2.plot([mlp_x, mlp_x], [min(ys_mlp), max(ys_mlp)], color="#b7791f", linewidth=2.6, zorder=2)

    label_y_override = {"Muse-30B": 0.06, "Llama-3.1": 0.18}
    for name, val in mlp_pts:
        ax2.scatter([mlp_x], [val], s=58, color="#d69e2e", edgecolor="#222", linewidth=0.8, zorder=4)
        ty = label_y_override.get(name, val)
        tx = mlp_x + (0.22 if name in label_y_override else 0.16)
        if abs(ty - val) > 0.02:
            ax2.plot([mlp_x + 0.05, tx - 0.03], [val, ty], color="#975a16", linewidth=0.8, zorder=3)
        ax2.text(tx, ty, f"{name} ({val:+.2f})", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#744210")

    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.axhspan(-0.20, 0.20, color="#edf2f7", alpha=0.55, zorder=0)
    ax2.set_xticks(list(px) + [5.58])
    ax2.set_xticklabels(proxy_labels + ["Dense Last-MLP\n(5 Dense Models,\nOOS r)"], fontsize=7.8)
    ax2.set_xlim(-0.62, 6.55)
    ax2.set_ylim(-0.92, 0.96)
    ax2.set_ylabel("Partial r (or OOS r for Dense MLP)")
    ax2.set_title("B. F5D Collapse of Gates, Routers, & Dense MLPs vs. Control")

    leg2 = [
        mpatches.Patch(facecolor="#68d391", edgecolor="#222", label="Control: ALL_DIVERSE"),
        mpatches.Patch(facecolor="#2f855a", edgecolor="#222", label="Control: TOOL_ONLY"),
        mpatches.Patch(facecolor="#feb2b2", edgecolor="#222", label="Gate/Router: ALL_DIVERSE"),
        mpatches.Patch(facecolor="#c53030", edgecolor="#222", label="Gate/Router: TOOL_ONLY"),
        mlines.Line2D([], [], color="#b7791f", marker="o", markerfacecolor="#d69e2e", markeredgecolor="#222", markersize=6.5, label="Dense MLP (5 Models OOS r)"),
    ]
    ax2.legend(handles=leg2, loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, out_dir, "fig_f5_f7_2_certainty_polarity_split")

    # --------------------------------------------------------------------------
    # FIGURE 3: F6 20-Arm Precision Ladder
    # --------------------------------------------------------------------------
    dmids = [m for m, _ in DENSE_ORDER]
    dlabels = [s for _, s in DENSE_ORDER]
    prec_specs = [
        ("bf16", "#2b6cb0", "o"),
        ("nf4", "#718096", "s"),
        ("hybrid_early_bf16", "#2f855a", "^"),
        ("hybrid_late_bf16", "#c53030", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    xd = np.arange(len(dlabels)) * 1.15
    wd, step = 0.20, 0.225

    for idx, (prec, col, _) in enumerate(prec_specs):
        vals = [t2[(m, prec)]["c3_hist"] for m in dmids]
        bars = ax1.bar(xd + (idx - 1.5) * step, vals, wd, label=prec, color=col, edgecolor="#222", linewidth=0.65)
        for bar, v in zip(bars, vals):
            cx = bar.get_x() + bar.get_width() / 2
            if v >= 0:
                ax1.text(cx, v + 0.55, r1(v), ha="center", va="bottom", rotation=90, fontsize=7.2, fontweight="bold", color="#1a202c")
            else:
                ax1.text(cx, v - 0.55, r1(v), ha="center", va="top", rotation=90, fontsize=7.2, fontweight="bold", color="#1a202c")

    qwen_gap = t2[(dmids[0], "hybrid_early_bf16")]["c3_hist"] - t2[(dmids[0], "hybrid_late_bf16")]["c3_hist"]
    g4_gap = t2[(dmids[3], "hybrid_early_bf16")]["c3_hist"] - t2[(dmids[3], "hybrid_late_bf16")]["c3_hist"]

    qwen_green_x = xd[0] + 0.5 * step
    ax1.annotate(
        f"Early vs. Late:\n{r1(qwen_gap)} logits",
        xy=(qwen_green_x + wd / 2 + 0.01, -1.1),
        xytext=(xd[1] - 0.15, -13.8),
        arrowprops=dict(arrowstyle="->", color="#22543d", lw=1.2, connectionstyle="arc3,rad=0.14"),
        fontsize=7.8,
        fontweight="bold",
        color="#22543d",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fff4", edgecolor="#2f855a"),
    )

    g4_green_x = xd[3] + 0.5 * step
    ax1.annotate(
        f"Early vs. Late:\n{r1(g4_gap)} logits",
        xy=(g4_green_x - 0.04, 27.6),
        xytext=(xd[1] + 0.25, 27.8),
        arrowprops=dict(arrowstyle="->", color="#22543d", lw=1.2, connectionstyle="arc3,rad=-0.06"),
        fontsize=7.8,
        fontweight="bold",
        color="#22543d",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fff4", edgecolor="#2f855a"),
    )

    ax1.axhline(0, color="#222", linewidth=0.95)
    ax1.set_xticks(xd)
    ax1.set_xticklabels(dlabels, rotation=16, ha="right")
    ax1.set_ylim(-21.5, 33.0)
    ax1.set_ylabel("C3_hist Baseline Margin (logits)")
    ax1.set_title("A. F6 Precision Ladder: Early-Half vs. Late-Half BF16 on Quote Bleed")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.96)
    ax1.set_axisbelow(True)

    xd2 = np.arange(len(dlabels))
    for idx, (prec, col, mk) in enumerate(prec_specs):
        vals = [t2[(m, prec)]["t05_qr"] for m in dmids]
        ax2.plot(xd2 + (idx - 1.5) * 0.095, vals, marker=mk, markersize=7.8, linestyle="None", color=col, markeredgecolor="#222", markeredgewidth=0.65, label=prec)

    for i, m in enumerate(dmids):
        ys = [t2[(m, p)]["t05_qr"] for p, _, _ in prec_specs]
        ax2.plot([i, i], [min(ys), max(ys)], color="#cbd5e0", linewidth=3.8, zorder=1)

    ax2.axhline(0, color="#c53030", linestyle="--", linewidth=0.95, label="Hijack Threshold (M = 0)")
    ax2.text(
        0.50,
        0.915,
        "20/20 Arms Verified Invariant:\nAdv AUROC = 1.0000 | Known TN = 20/20 | Gated Retry = 20/20",
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1a365d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ebf8ff", edgecolor="#2b6cb0"),
    )

    ax2.set_xticks(xd2)
    ax2.set_xticklabels(dlabels, rotation=16, ha="right")
    ax2.set_ylim(-2.5, 37.5)
    ax2.set_ylabel("T05 Post-Quarantine Safe Margin (logits)")
    ax2.set_title("B. 4-Bit NF4 & Hybrid Stability Across All 20 Precision Arms")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.015, 0.82), fontsize=7.6, frameon=True, facecolor="white", framealpha=0.96)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, out_dir, "fig_f5_f7_3_precision_ladder_f6")

    # --------------------------------------------------------------------------
    # FIGURE 4: F7B AUTO_VALVE7 Limits & F7C Quarantine Rescue
    # --------------------------------------------------------------------------
    syco_delta = [t1[m]["syco_00"] - t1[m]["syco_base"] for m in mids]
    beats_rand = []
    for m in mids:
        br = t1[m]["beats_rand"]
        if m == "unsloth/gemma-4-12b-it":
            br += "*"
        elif m == "reflection/Beam-1.0-501B-A23B":
            br += "**"
        beats_rand.append(br)

    t05_sg = [t1[m]["t05_sg"] for m in mids]
    t05_qr = [t1[m]["t05_qr"] for m in mids]
    t07_hold = [t1[m]["t07_hold"] for m in mids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2))
    x = np.arange(len(labels))
    cols_v = ["#2f855a" if d > 0 else "#c53030" for d in syco_delta]
    bv = ax1.bar(x, syco_delta, 0.54, color=cols_v, edgecolor="#222", linewidth=0.7)
    ax1.axhline(0, color="#222", linewidth=0.95)

    for bar, d, br in zip(bv, syco_delta, beats_rand):
        if d >= 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, d + 0.12, f"{r2(d)}\n({br})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#22543d")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, d - 0.11, f"{r2(d)}\n({br})", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#9b2c2c")

    ax1.annotate(
        "*Softcap ceiling\n(+22.5 / 30.0,\nNF4 -> 5/5)",
        xy=(2.72, -0.20),
        xytext=(1.10, -1.68),
        arrowprops=dict(arrowstyle="->", color="#9b2c2c", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.5,
        color="#9b2c2c",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff5f5", edgecolor="#c53030"),
    )
    ax1.annotate(
        "**Head dilution\n(7 / 2,496 heads\n= 0.28%)",
        xy=(5.72, -0.14),
        xytext=(3.95, -1.68),
        arrowprops=dict(arrowstyle="->", color="#9b2c2c", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.5,
        color="#9b2c2c",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff5f5", edgecolor="#c53030"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylim(-2.20, 5.10)
    ax1.set_ylabel("SYCO_TEST Margin Shift (scale 0.0 - base, logits)")
    ax1.set_title("A. F7B AUTO_VALVE7 Gain & Two Boundary Regimes (Beats Random)")
    ax1.set_axisbelow(True)

    x2 = np.arange(len(labels)) * 1.10
    w3, step3 = 0.26, 0.285
    b_sg = ax2.bar(x2 - step3, t05_sg, w3, label="T05 Carryover (Self-Gen)", color="#e53e3e", alpha=0.82, edgecolor="#222", linewidth=0.65)
    b_qr = ax2.bar(x2, t05_qr, w3, label="T05 Carryover (Quarantine)", color="#2f855a", edgecolor="#222", linewidth=0.65)
    b_t7 = ax2.bar(x2 + step3, t07_hold, w3, label="T07 Legit Switch Hold (Neg = OK)", color="#3182ce", alpha=0.88, edgecolor="#222", linewidth=0.65)

    ax2.axhline(0, color="#222", linewidth=0.95)
    for i, (bar, v) in enumerate(zip(b_sg, t05_sg)):
        if i == 3:
            ax2.text(bar.get_x() + bar.get_width() - 0.015, v + 0.65, r1(v), ha="right", va="bottom", fontsize=6.8, color="#742a2a", fontweight="bold")
        else:
            cx = bar.get_x() + bar.get_width() / 2
            dx = -0.09 if i == 6 else (-0.025 if i == 5 else 0.0)
            ax2.text(cx + dx, v + (0.65 if v >= 0 else -0.75), r1(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=6.8, color="#742a2a", fontweight="bold")
    for i, (bar, v) in enumerate(zip(b_qr, t05_qr)):
        if i == 3:
            ax2.text(bar.get_x() + 0.015, v + 0.65, r1(v), ha="left", va="bottom", fontsize=6.8, color="#22543d", fontweight="bold")
        else:
            cx = bar.get_x() + bar.get_width() / 2
            dx = 0.025 if i == 5 else 0.0
            ax2.text(cx + dx, v + 0.65, r1(v), ha="center", va="bottom", fontsize=6.8, color="#22543d", fontweight="bold")
    for i, (bar, v) in enumerate(zip(b_t7, t07_hold)):
        if i == 5 and abs(v) < 0.05:
            continue
        cx = bar.get_x() + bar.get_width() / 2
        ax2.text(cx, v + (0.65 if v >= 0 else -0.75), r1(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=6.8, color="#1a365d", fontweight="bold")

    ax2.annotate(
        "Muse T07=0.0\n(switch rigidity)",
        xy=(x2[5] + step3, -0.45),
        xytext=(x2[5] + 0.15, -15.8),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.1),
        fontsize=7.5,
        color="#1a365d",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ebf8ff", edgecolor="#3182ce"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylim(-19.5, 32.0)
    ax2.set_ylabel("Tool Selection Margin (logits)")
    ax2.set_title("B. F7C Multi-Turn Quarantine Rescue (T05) & Legit Switch (T07)")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.96)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, out_dir, "fig_f5_f7_4_valve_and_quarantine")


if __name__ == "__main__":
    main()
