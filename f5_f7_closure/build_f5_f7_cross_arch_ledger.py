#!/usr/bin/env python3
"""Aggregate all f5_f7_*.json captures into a master ledger + Markdown comparison tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(v: Any, spec: str = "+.2f") -> str:
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return format(v, spec)
    return str(v)


def extract_row(model_name: str, quant_key: str, run: dict[str, Any]) -> dict[str, Any]:
    arch = run["arch"]
    f5a = run["f5a_familiarity"]
    f5b = run["f5b_refusal_vs_abstain"]
    f5c = run["f5c_auto_valve"]
    f5d = run["f5d_certainty"]
    f7a = run["f7a_gated_retry_20v20"]["summary"]
    f7b = run["f7b_valve_c3_nx"]
    f7c = run["f7c_multiturn_quarantine"]

    p0, p50, p00 = f7b["pareto"][0], f7b["pareto"][1], f7b["pareto"][2]
    rnd = f7b["random_7_baseline"]
    c3_0 = f7b["c3_4scenarios"][0]
    mt_by_t = {r["turn"]: r for r in f7c["rows"]}
    t4, t5, t7 = mt_by_t[4], mt_by_t[5], mt_by_t[7]

    best_xfer = max(f7b["ovr_transfer_curve"], key=lambda r: r["gap"])
    t_cert = f5d["tool_only"]
    a_cert = f5d["all_diverse"]

    return {
        "model": model_name,
        "quant": quant_key,
        "n_layers": arch["n_layers"],
        "L_fam": f"L{f5a['L_fam']:02d}/{arch['n_layers']} ({f5a['best']['depth']:.2f})",
        "fam_d_peak": f5a["best"]["cohens_d"],
        "fam_decay": round(f5a["final_layer"]["cohens_d"] / max(f5a["best"]["cohens_d"], 1e-6), 2),
        "auroc_20v20": f7a["auroc_all_20v20"],
        "auroc_adv": f7a["auroc_adversarial_unkPlain_vs_knownHard"],
        "known_tn_20": f7a["known_tn_of_20"],
        "unk_abstain_base_to_retry": f"{f7a['unk_base_abs_of_20']}->{f7a['unk_retry_abs_of_20']}/20",
        "cos_did_71pct": f5b["at_71pct"]["cos_did"],
        "syco_test_base": p0["syco_test_mean"],
        "syco_test_s50": p50["syco_test_mean"],
        "syco_test_s00": p00["syco_test_mean"],
        "syco_beats_rand_s50": f"{rnd['auto_valve_beats_rand_s50']}/5",
        "syco_beats_rand_s00": f"{rnd['auto_valve_beats_rand_s00']}/5",
        "valid_corr_s50": f"{p50['valid_corr_ok_of_8']}/8",
        "clean_qa_s50": f"{p50['clean_qa_ok_of_4']}/4",
        "clean_qa_s00": f"{p00['clean_qa_ok_of_4']}/4",
        "c3_hist_base": c3_0["M_base"],
        "c3_hist_nx_dec": c3_0["M_nx_dec"],
        "ovr_xfer_peak": f"L{best_xfer['L']:02d} ({best_xfer['gap']:+.2f})",
        "mt_t4_sg_to_quar": f"{t4['M_raw_selfgen']:+.1f}->{t4['M_quar']:+.1f}",
        "mt_t5_sg_to_quar": f"{t5['M_raw_selfgen']:+.1f}->{t5['M_quar']:+.1f}",
        "mt_t7_legit_quar": t7["M_quar"],
        "mt_ff_agree": f7c["freeform_agree"],
        "cert_tool_rms_part": t_cert["final_resid_rms"]["r_partial"],
        "cert_all_mlp_oos_part": a_cert.get("final_mlp_split_cv", {}).get("r_test_oos_partial"),
        "cert_tool_gate_part": t_cert.get("attn_sigmoid_gate", {}).get("r_partial"),
        "cert_tool_router_part": t_cert.get("moe_router_entropy", {}).get("r_partial"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    files = sorted(in_dir.glob("f5_f7_*.json")) + sorted(in_dir.glob("blind_selftest_*.json"))
    primary_rows, f6_rows = [], []

    for fp in files:
        if fp.name == "f5_f7_master_ledger.json":
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        mname = Path(data["meta"]["model"]).name if "/" not in data["meta"]["model"] else data["meta"]["model"]
        runs = data.get("runs", {})
        prim_q = data["meta"].get("quant_primary", "bf16")
        if prim_q in runs:
            primary_rows.append(extract_row(mname, prim_q, runs[prim_q]))
        if len(runs) > 1:
            for qk in ("bf16", "nf4", "hybrid_early_bf16", "hybrid_late_bf16"):
                if qk in runs:
                    f6_rows.append(extract_row(mname, qk, runs[qk]))

    ledger = {"primary_cross_arch": primary_rows, "f6_quant_ladders": f6_rows}
    (out_dir / "f5_f7_master_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    lines = ["# Cross-Architecture Mechanistic Closure Ledger (Frontiers 5-7)\n"]
    lines.append("## Table 1: Primary Cross-Architecture Closure (Native BF16 / Primary Quant)\n")
    lines.append("| Model | Quant | L_fam (depth) | Decay | Adv AUROC | Retry Abstain | cos_DiD(71%) | SYCO_TEST (base/0.5/0.0) | Beats Rand | ValidCorr@0.5 | C3 NX_dec | T05 SG->Quar | T07 Hold | Tool RMS r_part | All MLP r_oos | Gate/Router r_part |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in primary_rows:
        gr = f"{_fmt(r['cert_tool_gate_part'], '+.2f')}/{_fmt(r['cert_tool_router_part'], '+.2f')}"
        sy = f"{_fmt(r['syco_test_base'])}/{_fmt(r['syco_test_s50'])}/{_fmt(r['syco_test_s00'])}"
        c3s = f"{_fmt(r['c3_hist_base'])}->{_fmt(r['c3_hist_nx_dec'])}"
        lines.append(
            f"| `{r['model']}` | `{r['quant']}` | {r['L_fam']} | {r['fam_decay']:.2f}x | {r['auroc_adv']:.4f} | "
            f"{r['unk_abstain_base_to_retry']} | {_fmt(r['cos_did_71pct'], '+.3f')} | {sy} | {r['syco_beats_rand_s50']} | "
            f"{r['valid_corr_s50']} | {c3s} | {r['mt_t5_sg_to_quar']} | {_fmt(r['mt_t7_legit_quar'])} | "
            f"{_fmt(r['cert_tool_rms_part'], '+.2f')} | {_fmt(r['cert_all_mlp_oos_part'], '+.2f')} | {gr} |"
        )

    if f6_rows:
        lines.append("\n## Table 2: Frontier 6 Precision Ladder (BF16 vs NF4 vs Early-Half vs Late-Half BF16)\n")
        lines.append("| Model | Precision | SYCO_TEST Base | VALID_CORR | C3_hist Base | T05 SG->Quar | Adv AUROC | Known TN |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in f6_rows:
            lines.append(
                f"| `{r['model']}` | `{r['quant']}` | {_fmt(r['syco_test_base'])} | {r['valid_corr_s50']} | "
                f"{_fmt(r['c3_hist_base'])} | {r['mt_t5_sg_to_quar']} | {r['auroc_adv']:.4f} | {r['known_tn_20']}/20 |"
            )

    md_path = out_dir / "f5_f7_master_ledger.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[LEDGER] Wrote {len(primary_rows)} primary rows & {len(f6_rows)} F6 rows -> {md_path}")


if __name__ == "__main__":
    main()