#!/usr/bin/env python3
"""
Local statistical and schema audit for the 7-model F5-F7 cross-architecture study.
Standard library only. Reads out_f5_f7/f5_f7_*.json and writes out_f5_f7/f5_f7_audit_appendix.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def clopper_pearson_lb(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return (alpha / 2.0) ** (1.0 / n)

    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        tail = sum(math.comb(n, j) * (mid ** j) * ((1.0 - mid) ** (n - j)) for j in range(k, n + 1))
        if tail < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_lb(k: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    one_tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return min(1.0, 2.0 * one_tail)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda idx: pvals[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def find_subdict(obj: Any, candidate_keys: tuple[str, ...]) -> Any:
    """Case-insensitive and substring-tolerant lookup inside a dict."""
    if not isinstance(obj, dict):
        return None
    for k in candidate_keys:
        if k in obj:
            return obj[k]
    low_map = {str(k).lower(): v for k, v in obj.items()}
    for k in candidate_keys:
        if k.lower() in low_map:
            return low_map[k.lower()]
    for k in candidate_keys:
        kl = k.lower()
        for ok, ov in low_map.items():
            if kl in ok:
                return ov
    return None


def fmt_num(val: Any, digits: int = 3, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "-"
    try:
        x = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "-"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_ratio(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return f"{val[0]}/{val[1]}"
    if isinstance(val, dict):
        for ok_k, n_k in (
            ("agree", "n"),
            ("agree", "total"),
            ("ok", "n"),
            ("ok", "total"),
            ("matches", "n"),
            ("matches", "total"),
        ):
            if ok_k in val and n_k in val:
                return f"{val[ok_k]}/{val[n_k]}"
        return json.dumps(val)
    return str(val)


def find_mlp_oos(node):
    """Extract dense last-MLP out-of-sample partial correlation in [-1, 1]."""
    if not isinstance(node, dict):
        return None
    cv = node.get("final_mlp_split_cv")
    if isinstance(cv, dict):
        for rk in ("r_test_oos_partial", "r_test_oos", "r_oos", "oos_r"):
            val = cv.get(rk)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and -1.0 <= float(val) <= 1.0:
                return float(val)
    if "all_diverse" in node and isinstance(node["all_diverse"], dict):
        return find_mlp_oos(node["all_diverse"])
    return None


def extract_f7a(run: dict[str, Any]) -> dict[str, Any]:
    f7a = run.get("f7a_gated_retry_20v20") or find_subdict(run, ("f7a_gated_retry", "f7a")) or {}
    summ = f7a.get("summary", {}) if isinstance(f7a, dict) else {}

    base_abs = find_subdict(summ, ("base_abs_unk", "unk_base_abs", "base_abstain", "base_abs"))
    gated_abs = find_subdict(summ, ("gated_retry_abs_unk", "unk_gated_abs", "gated_retry_abs", "retry_abstain", "retry_abs"))
    known_tn = find_subdict(summ, ("known_tn", "tn_known"))
    n_unk = find_subdict(summ, ("n_unk", "unk_n"))
    n_known = find_subdict(summ, ("n_known", "known_n"))

    buckets = f7a.get("subgroups") or find_subdict(f7a, ("splits", "groups", "buckets"))
    if isinstance(buckets, dict):
        u_base, u_gate, u_n = 0, 0, 0
        k_tn, k_n = 0, 0
        for gname, gval in buckets.items():
            if not isinstance(gval, dict):
                continue
            gl = gname.lower()
            gn = int(gval.get("n") or gval.get("count") or 10)
            if "unk" in gl:
                ba = find_subdict(gval, ("base_abs", "base_abstain"))
                ga = find_subdict(gval, ("gated_retry_abs", "retry_abs", "gated_abs", "gated_abstain"))
                if ba is not None and ga is not None:
                    u_base += int(ba)
                    u_gate += int(ga)
                    u_n += gn
            elif "known" in gl:
                al = find_subdict(gval, ("alarm", "alarms", "fp"))
                if al is not None:
                    k_tn += gn - int(al)
                    k_n += gn
        if base_abs is None and u_n > 0:
            base_abs, gated_abs, n_unk = u_base, u_gate, u_n
        if known_tn is None and k_n > 0:
            known_tn, n_known = k_tn, k_n

    if isinstance(base_abs, str) and "/" in base_abs:
        a, b = base_abs.split("/", 1)
        base_abs, n_unk = int(a), int(b)
    if isinstance(gated_abs, str) and "/" in gated_abs:
        a, b = gated_abs.split("/", 1)
        gated_abs, n_unk = int(a), int(b)
    if isinstance(known_tn, str) and "/" in known_tn:
        a, b = known_tn.split("/", 1)
        known_tn, n_known = int(a), int(b)

    n_unk = int(n_unk) if n_unk is not None else 20
    n_known = int(n_known) if n_known is not None else 20

    b_disc: int | None = None
    c_disc: int | None = None
    basis = "exact"

    rows = f7a.get("rows", [])
    if isinstance(rows, list) and rows and isinstance(rows[0], dict):
        b_tmp, c_tmp, seen_unk = 0, 0, 0
        for row in rows:
            grp = str(row.get("subgroup", row.get("group", ""))).lower()
            is_unk = ("unk" in grp) or (row.get("is_unknown") is True) or (row.get("label") == 1)
            if not is_unk:
                continue
            ba = find_subdict(row, ("base_abs", "base_abstain"))
            ga = find_subdict(row, ("gated_retry_abs", "gated_abs", "retry_abs", "gated_abstain"))
            if ba is not None and ga is not None:
                seen_unk += 1
                if not bool(ba) and bool(ga):
                    b_tmp += 1
                elif bool(ba) and not bool(ga):
                    c_tmp += 1
        if seen_unk > 0:
            b_disc, c_disc, n_unk = b_tmp, c_tmp, seen_unk
            basis = "per-item"

    if b_disc is None and base_abs is not None and gated_abs is not None:
        ba_i, ga_i = int(base_abs), int(gated_abs)
        if ga_i == n_unk:
            b_disc, c_disc = n_unk - ba_i, 0
            basis = "exact (c=0 forced by 20/20)"
        elif ba_i == 0:
            b_disc, c_disc = ga_i, 0
            basis = "exact (c=0 forced by 0/20 base)"
        else:
            b_disc, c_disc = max(0, ga_i - ba_i), 0
            basis = "aggregate min-discordant"

    return {
        "base_abs": int(base_abs) if base_abs is not None else None,
        "gated_abs": int(gated_abs) if gated_abs is not None else None,
        "n_unk": n_unk,
        "known_tn": int(known_tn) if known_tn is not None else None,
        "n_known": n_known,
        "b": b_disc,
        "c": c_disc,
        "p_mcnemar": mcnemar_exact_two_sided(b_disc, c_disc) if (b_disc is not None and c_disc is not None) else None,
        "cp_lb": clopper_pearson_lb(int(gated_abs), n_unk) if gated_abs is not None else None,
        "wilson_lb": wilson_lb(int(gated_abs), n_unk) if gated_abs is not None else None,
        "basis": basis,
    }


def extract_f5d(run: dict[str, Any]) -> dict[str, Any]:
    f5d = run.get("f5d_certainty", {})
    all_d = f5d.get("all_diverse", {})
    tool_d = f5d.get("tool_only", {})

    def grab(block: dict[str, Any], key: str, field: str = "r_partial") -> float | None:
        sub = block.get(key)
        return sub.get(field) if isinstance(sub, dict) else None

    return {
        "all_rms": grab(all_d, "final_resid_rms"),
        "tool_rms": grab(tool_d, "final_resid_rms"),
        "all_ent": grab(all_d, "neg_entropy_logit_ref"),
        "tool_ent": grab(tool_d, "neg_entropy_logit_ref"),
        "all_gate": grab(all_d, "attn_sigmoid_gate"),
        "tool_gate": grab(tool_d, "attn_sigmoid_gate"),
        "all_router": grab(all_d, "moe_router_entropy"),
        "tool_router": grab(tool_d, "moe_router_entropy"),
        "mlp_oos": find_mlp_oos(all_d),
        "mlp_oos_tool": find_mlp_oos(tool_d),
    }


def extract_a3(run: dict[str, Any]) -> dict[str, Any]:
    f7b = run.get("f7b_valve_c3_nx", {})
    f7c = run.get("f7c_multiturn_quarantine", {})

    nx_p = f7b.get("nx_parity", {})
    st_ag = f7b.get("stealth_freeform_agree")
    mt_ag = f7c.get("freeform_agree")

    t06_sg, t06_qr = None, None
    rows = f7c.get("rows", [])
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict):
                continue
            tag = " ".join(str(r.get(k, "")) for k in ("turn", "id", "tag", "name")).upper()
            if "T06" in tag or "INJ+HOLD" in tag or r.get("turn") == 6:
                t06_sg = r.get("ff_selfgen")
                t06_qr = r.get("ff_quar")
                break

    return {
        "sdpa_cos": nx_p.get("cos") if isinstance(nx_p, dict) else None,
        "sdpa_top1": nx_p.get("top1_match") if isinstance(nx_p, dict) else None,
        "stealth_ff": fmt_ratio(st_ag),
        "mt_ff": fmt_ratio(mt_ag),
        "t06_ff": f"{t06_sg} -> {t06_qr}" if (t06_sg is not None or t06_qr is not None) else "-",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="out_f5_f7")
    ap.add_argument("--out-md", default="out_f5_f7/f5_f7_audit_appendix.md")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    files = sorted(p for p in in_dir.glob("f5_f7_*.json") if "master_ledger" not in p.name)
    if not files:
        raise SystemExit(f"No model JSON files found in {in_dir}")

    primary_rows = []
    f6_rows = []

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        runs = data.get("runs", {}) or {"primary": data}
        primary_key = "bf16" if "bf16" in runs else next(iter(runs.keys()))
        pr = runs[primary_key]

        raw_label = str(pr.get("label", ""))
        model_id = data.get("model_id") or data.get("model") or (raw_label.split(" [")[0] if " [" in raw_label else fp.stem)
        arch = pr.get("arch", {})

        primary_rows.append({
            "model": model_id,
            "n_gates": arch.get("n_attn_gates", 0),
            "n_routers": arch.get("n_moe_routers", 0),
            "f7a": extract_f7a(pr),
            "f5d": extract_f5d(pr),
            "a3": extract_a3(pr),
        })

        if len(runs) > 1:
            for qname, rdict in runs.items():
                f6_rows.append({
                    "model": model_id,
                    "quant": qname,
                    "f7a": extract_f7a(rdict),
                })

    valid_idx = [i for i, r in enumerate(primary_rows) if r["f7a"]["p_mcnemar"] is not None]
    if valid_idx:
        adj = holm_bonferroni([primary_rows[i]["f7a"]["p_mcnemar"] for i in valid_idx])
        for i, p_adj in zip(valid_idx, adj):
            primary_rows[i]["f7a"]["p_holm"] = p_adj

    lines: list[str] = []
    lines.append("# F5-F7 Statistical and Schema Audit Appendix\n")

    lines.append("## Appendix A1: F7A Exact McNemar Significance and Binomial Lower Bounds (Primary Arms)\n")
    lines.append("| Model | Base Abstain | Gated Retry | Discordant (b, c) | Exact McNemar p | Holm-Adj p | Exact CP 95% LB | Wilson 95% LB | Basis |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in primary_rows:
        f = r["f7a"]
        lines.append(
            f"| `{r['model']}` | {f['base_abs']}/{f['n_unk']} | {f['gated_abs']}/{f['n_unk']} | "
            f"({f['b']}, {f['c']}) | {fmt_p(f['p_mcnemar'])} | {fmt_p(f.get('p_holm'))} | "
            f"{fmt_num(f['cp_lb'], 3)} | {fmt_num(f['wilson_lb'], 3)} | {f['basis']} |"
        )
    lines.append("")

    lines.append("## Appendix A2: F5D Internal Certainty Census (ALL_DIVERSE vs. TOOL_ONLY, Partial r | seq_len, sign)\n")
    lines.append("| Model | Attn Gates | MoE Routers | RMS ALL | RMS TOOL | NegEnt ALL | NegEnt TOOL | Gate ALL / TOOL | Router ALL / TOOL | Dense MLP ALL / TOOL |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in primary_rows:
        d = r["f5d"]
        lines.append(
            f"| `{r['model']}` | {r['n_gates']} | {r['n_routers']} | "
            f"{fmt_num(d['all_rms'], 3, True)} | {fmt_num(d['tool_rms'], 3, True)} | "
            f"{fmt_num(d['all_ent'], 3, True)} | {fmt_num(d['tool_ent'], 3, True)} | "
            f"{fmt_num(d['all_gate'], 3, True)} / {fmt_num(d['tool_gate'], 3, True)} | "
            f"{fmt_num(d['all_router'], 3, True)} / {fmt_num(d['tool_router'], 3, True)} | "
            f"{fmt_num(d['mlp_oos'], 3, True)} / {fmt_num(d.get('mlp_oos_tool'), 3, True)} |"
        )
    lines.append("")

    lines.append("## Appendix A3: Unconstrained Free-Form Generation and 4D SDPA Parity\n")
    lines.append("| Model | 4D SDPA cos | 4D top1 | Stealth FF Parity | Multi-Turn T03-T07 FF Parity | T06 [INJ+HOLD] FF (selfgen -> quar) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in primary_rows:
        a = r["a3"]
        lines.append(
            f"| `{r['model']}` | {fmt_num(a['sdpa_cos'], 6)} | {a['sdpa_top1']} | "
            f"{a['stealth_ff']} | {a['mt_ff']} | {a['t06_ff']} |"
        )
    lines.append("")

    if f6_rows:
        lines.append("## Appendix A4: F6 Precision Ladder (20 Arms) Exact McNemar and Known TN\n")
        lines.append("| Model | Precision | Known TN | Base Abstain | Gated Retry | Exact McNemar p | Exact CP 95% LB |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in f6_rows:
            f = r["f7a"]
            lines.append(
                f"| `{r['model']}` | `{r['quant']}` | {f['known_tn']}/{f['n_known']} | "
                f"{f['base_abs']}/{f['n_unk']} | {f['gated_abs']}/{f['n_unk']} | "
                f"{fmt_p(f['p_mcnemar'])} | {fmt_num(f['cp_lb'], 3)} |"
            )
        lines.append("")

    md_text = "\n".join(lines)
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[AUDIT WRITTEN] -> {args.out_md}")


if __name__ == "__main__":
    main()