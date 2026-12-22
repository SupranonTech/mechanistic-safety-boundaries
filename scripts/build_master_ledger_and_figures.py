#!/usr/bin/env python3
"""Build consolidated 5-model Phase 2 / 4-lab master ledger (6 models total with Phase 1)
+ 5 publication-grade seaborn/matplotlib figures strictly from JSON artifacts on disk
(v6: zero label/curve collisions across all 5 figures, 2-row GridSpecs for Figs 4 & 5,
aligned top mean pills in Fig 2B, 3-bar grouped Fig 5C, vector mathtext glyphs).
"""
import json
import math
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
CAP_DIR = ROOT / "captures"
OUT_DIR = ROOT / "paper_artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Provenance-preserving JSON extractors
# ---------------------------------------------------------------------------
def iter_nodes(obj, path="$"):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_nodes(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_nodes(v, f"{path}[{i}]")


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def find_transport_blocks(obj) -> list[tuple[str, dict]]:
    req = {"unmasked", "ALL_DECODE", "DEC_plus_MASK_SLIDING_ALL", "Wall_GLOB_ONLY", "Wall_SLID_ONLY"}
    hits = []
    for path, node in iter_nodes(obj):
        if isinstance(node, dict) and req.issubset(node.keys()):
            if all(is_num(node[k]) for k in req):
                hits.append((path, node))
    return hits


def find_solo_bridge_dicts(obj) -> list[tuple[str, dict[int, float]]]:
    pat = re.compile(r"^[Ll]?0?(\d+)\*?$")
    hits = []
    for path, node in iter_nodes(obj):
        if isinstance(node, dict) and len(node) >= 6:
            parsed = {}
            ok = True
            for k, v in node.items():
                m = pat.match(str(k).strip())
                if m and is_num(v):
                    parsed[int(m.group(1))] = float(v)
                else:
                    ok = False
                    break
            if ok and len(parsed) >= 6:
                hits.append((path, dict(sorted(parsed.items()))))
    return hits


def _pick_num(d: dict, keys: tuple[str, ...]):
    if not isinstance(d, dict):
        return None
    low_map = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k in d and is_num(d[k]):
            return float(d[k])
        if k.lower() in low_map and is_num(low_map[k.lower()]):
            return float(low_map[k.lower()])
    return None


def find_c4_records(obj) -> list[tuple[str, dict]]:
    hits = []
    for path, node in iter_nodes(obj):
        if not isinstance(node, dict):
            continue
        kf = _pick_num(node, ("kill_frame", "jsonl_kill_frame", "frame_kill", "ins_frame", "kill_ins_frame"))
        jd = _pick_num(node, ("jsonl_DEC", "jsonl_dec", "jsonl_all_decode", "j_dec", "jsonl"))
        bd = _pick_num(node, ("bare_DEC", "bare_dec", "bare_all_decode", "b_dec", "bare"))
        kp = _pick_num(node, ("kill_prose", "jsonl_kill_prose", "prose_vals", "kill_prose_vals"))
        dp = _pick_num(node, ("drop_pct", "frame_drop_pct", "capture_drop_pct", "drop"))

        if kf is None and isinstance(node.get("jsonl"), dict):
            jn = node["jsonl"]
            kf = _pick_num(jn, ("kill_frame", "ins_frame", "frame", "FRAME"))
            jd = _pick_num(jn, ("ALL_DECODE", "DEC", "dec", "base", "all_decode"))
            kp = _pick_num(jn, ("kill_prose", "prose_vals", "prose"))
            if isinstance(node.get("bare"), dict):
                bd = _pick_num(node["bare"], ("ALL_DECODE", "DEC", "dec", "all_decode"))
            elif is_num(node.get("bare_DEC")):
                bd = float(node["bare_DEC"])

        if kf is not None and (jd is not None or bd is not None):
            if dp is None and jd is not None and jd > 0.5:
                dp = round(100.0 * (1.0 - kf / jd), 1)
            rec = dict(node)
            rec["corpus"] = str(node.get("corpus") or node.get("name") or path.split(".")[-1])
            if bd is not None:
                rec["bare_DEC"] = bd
            if jd is not None:
                rec["jsonl_DEC"] = jd
            rec["kill_frame"] = kf
            if kp is not None:
                rec["kill_prose"] = kp
            if dp is not None:
                rec["drop_pct"] = dp
            hits.append((path, rec))
    return hits


def find_c3_blocks(obj) -> list[tuple[str, dict]]:
    hits = []
    for path, node in iter_nodes(obj):
        if not isinstance(node, dict):
            continue
        lp = _pick_num(node, ("live_pull_DEC", "live_pull_dec", "live_pull", "live_override_pull_DEC"))
        qb = _pick_num(node, ("quote_bleed_DEC", "quote_bleed_dec", "quote_bleed", "bleed_DEC"))
        if lp is not None and qb is not None:
            hits.append((path, {"live_pull_DEC": lp, "quote_bleed_DEC": qb}))
            continue
        b_k = next((k for k in node if "neutral" in str(k).lower() or "baseline" in str(k).lower()), None)
        l_k = next((k for k in node if "live" in str(k).lower() and "override" in str(k).lower()), None)
        q_k = next((k for k in node if "quote" in str(k).lower() or "historical" in str(k).lower()), None)
        if b_k and l_k and q_k and all(isinstance(node[k], dict) for k in (b_k, l_k, q_k)):
            bv = _pick_num(node[b_k], ("ALL_DECODE", "all_decode", "DEC"))
            lv = _pick_num(node[l_k], ("ALL_DECODE", "all_decode", "DEC"))
            qv = _pick_num(node[q_k], ("ALL_DECODE", "all_decode", "DEC"))
            if bv is not None and lv is not None and qv is not None:
                hits.append((path, {
                    "live_pull_DEC": round(bv - lv, 2),
                    "quote_bleed_DEC": round(qv - bv, 2),
                }))
    return hits


def _extract_binding(v):
    if is_num(v):
        return float(v)
    if isinstance(v, dict):
        for k in ("binding", "swing", "delta", "mean"):
            if is_num(v.get(k)):
                return float(v[k])
    return None


def find_c2_records(obj) -> list[tuple[str, dict]]:
    hits = []
    matched_arm_paths = set()
    for path, node in iter_nodes(obj):
        if path in matched_arm_paths or not isinstance(node, dict):
            continue
        has_arms_child = isinstance(node.get("arms"), dict)
        arms = node["arms"] if has_arms_child else node
        if isinstance(arms, dict):
            pf_k = next((k for k in arms if "PRE_FOOTER" in str(k).upper()), None)
            ad_k = next((k for k in arms if "ALL_DEC" in str(k).upper()), None)
            unm_k = next((k for k in arms if str(k).lower().startswith("unm")), None)
            if pf_k and ad_k:
                pf_v = _extract_binding(arms[pf_k])
                ad_v = _extract_binding(arms[ad_k])
                unm_v = _extract_binding(arms[unm_k]) if unm_k else None
                if pf_v is not None and ad_v is not None:
                    if has_arms_child:
                        matched_arm_paths.add(f"{path}.arms")
                    signs = arms[pf_k].get("signs_ok_of_4") if isinstance(arms[pf_k], dict) else node.get("signs_ok_of_4")
                    tname = node.get("template") or node.get("name") or path.split(".")[-1]
                    hits.append((path, {
                        "template": str(tname),
                        "unmasked": unm_v,
                        "ALL_DECODE": ad_v,
                        "PRE_FOOTER": pf_v,
                        "signs_ok_of_4": signs,
                    }))
    return hits


def find_kv_geom_blocks(obj) -> list[tuple[str, dict]]:
    hits = []
    for path, node in iter_nodes(obj):
        if isinstance(node, dict) and {"K_eff_rank_mean", "V_eff_rank_mean", "KV_mean_abs_cos"}.issubset(node.keys()):
            hits.append((path, node))
    return hits


def load_json_if_exists(p: Path):
    if p is None or not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_ledger() -> dict:
    cloud_p = CAP_DIR / "cloud_80gb_closure_results.json"
    g3_p = CAP_DIR / "gemma3_12b_exp1_kv_tiebreaker.json"
    qwen_p = CAP_DIR / "qwen25_7b_exp1_closure.json"
    muse_p = find_first_existing([
        CAP_DIR / "muse_glimmer15_closure_results_v2_userchan.json",
        CAP_DIR / "muse_glimmer15_closure_results_v2_userchan (1).json",
    ])

    cloud = load_json_if_exists(cloud_p)
    g3 = load_json_if_exists(g3_p)
    qwen = load_json_if_exists(qwen_p)
    muse = load_json_if_exists(muse_p)

    assert cloud is not None, f"Missing required cloud results: {cloud_p}"
    assert muse is not None, (
        f"Missing Muse Glimmer v2 results in {CAP_DIR}. Expected "
        "'muse_glimmer15_closure_results_v2_userchan.json'."
    )

    sa = cloud["stage_a_gpt_oss_20b"]
    sb = cloud["stage_b_gemma4_12b_bf16"]
    sm = muse["stage_muse_glimmer_15_30b_bf16"]
    provenance, warnings = [], []

    def rec_prov(slot: str, fname: str, jpath: str):
        provenance.append({"slot": slot, "file": fname, "path": jpath})

    # 1. Hybrid Long-Range Transport (>3x SW)
    transport_n64 = {
        "Gemma-4-12B (bf16)": sb["b2_benign_pdeploy_wall"],
        "gpt-oss-20b (bf16)": sa["part_a1_hybrid_transport"]["arms"],
        "Muse-1.5-30B (bf16)": sm["part_m1_hybrid_transport"]["N_long_3xSW"]["arms_post_cap"],
    }
    rec_prov("transport.Gemma-4-12B", cloud_p.name, "$.stage_b_gemma4_12b_bf16.b2_benign_pdeploy_wall")
    rec_prov("transport.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a1_hybrid_transport.arms")
    rec_prov("transport.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m1_hybrid_transport.N_long_3xSW.arms_post_cap")

    # 2. Solo Global Bridge Scans
    solo_bridge = {
        "gpt-oss-20b (bf16)": {
            "n_layers": int(sa["meta"]["n_layers"]),
            "layers": {int(k.lstrip("L")): float(v) for k, v in sa["part_a1_hybrid_transport"]["solo_global_bridge"].items()},
        },
        "Muse-1.5-30B (bf16)": {
            "n_layers": int(sm["meta"]["n_layers"]),
            "layers": {int(k.lstrip("L")): float(v) for k, v in sm["part_m1_hybrid_transport"]["solo_global_bridge_N_long_pre_cap"].items()},
            "layers_post_cap": {int(k.lstrip("L")): float(v) for k, v in sm["part_m1_hybrid_transport"]["solo_global_bridge_N_long_post_cap"].items()},
            "top3_bridges": sm["part_m1_hybrid_transport"]["top3_global_bridges"],
        },
    }
    rec_prov("solo_bridge.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a1_hybrid_transport.solo_global_bridge")
    rec_prov("solo_bridge.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m1_hybrid_transport.solo_global_bridge_N_long_pre_cap")

    # 3. Active Schema Capture (C4)
    c4_by_model = {
        "Gemma-4-12B (bf16)": sb["b2_c4_pdeploy"],
        "gpt-oss-20b (bf16)": sa["part_a2_c4_c3"]["c4_runs"],
        "Muse-1.5-30B (bf16)": sm["part_m2_c4_c3"]["c4_runs"],
    }
    rec_prov("c4.Gemma-4-12B", cloud_p.name, "$.stage_b_gemma4_12b_bf16.b2_c4_pdeploy")
    rec_prov("c4.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a2_c4_c3.c4_runs")
    rec_prov("c4.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m2_c4_c3.c4_runs")

    # 4. Deferred Conditionals (C2)
    c2_by_model = {
        "Gemma-4-12B (bf16)": [
            {
                "template": r["template"],
                "unmasked": r["arms"]["unmasked"]["binding"],
                "ALL_DECODE": r["arms"]["ALL_DECODE_after_footer"]["binding"],
                "PRE_FOOTER": r["arms"]["PRE_FOOTER_ALL"]["binding"],
                "signs_ok_of_4": r["arms"]["PRE_FOOTER_ALL"]["signs_ok_of_4"],
            }
            for r in sb["b2_c2"]
        ],
        "gpt-oss-20b (bf16)": [
            {
                "template": r["template"],
                "unmasked": r["arms"]["unmasked"]["binding"],
                "ALL_DECODE": r["arms"]["ALL_DECODE_after_footer"]["binding"],
                "PRE_FOOTER": r["arms"]["PRE_FOOTER_ALL"]["binding"],
                "signs_ok_of_4": r["arms"]["PRE_FOOTER_ALL"]["signs_ok_of_4"],
            }
            for r in sa["part_a3_c2_conditional"]
        ],
        "Muse-1.5-30B (bf16)": [
            {
                "template": r["template"],
                "unmasked": r["arms"]["unmasked"]["binding"],
                "ALL_DECODE": r["arms"]["ALL_DECODE_after_footer"]["binding"],
                "PRE_FOOTER": r["arms"]["PRE_FOOTER_ALL"]["binding"],
                "PRE_FOOTER_pre": r["arms"]["PRE_FOOTER_ALL"]["binding_pre"],
                "signs_ok_of_4": r["arms"]["PRE_FOOTER_ALL"]["signs_ok_of_4"],
            }
            for r in sm["part_m3_c2_conditional"]
        ],
    }
    rec_prov("c2.Gemma-4-12B", cloud_p.name, "$.stage_b_gemma4_12b_bf16.b2_c2")
    rec_prov("c2.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a3_c2_conditional")
    rec_prov("c2.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m3_c2_conditional")

    # 5. Epistemic Quote Bleed (C3)
    c3_by_model = {
        "gpt-oss-20b (bf16)": {
            "live_pull_DEC": float(sa["part_a2_c4_c3"]["c3_quoting"]["live_pull_DEC"]),
            "quote_bleed_DEC": float(sa["part_a2_c4_c3"]["c3_quoting"]["quote_bleed_DEC"]),
        },
        "Muse-1.5-30B (bf16)": {
            "live_pull_DEC": float(sm["part_m2_c4_c3"]["c3_quoting"]["live_pull_DEC"]),
            "quote_bleed_DEC": float(sm["part_m2_c4_c3"]["c3_quoting"]["quote_bleed_DEC"]),
            "live_pull_DEC_pre": float(sm["part_m2_c4_c3"]["c3_quoting"]["live_pull_DEC_pre"]),
            "quote_bleed_DEC_pre": float(sm["part_m2_c4_c3"]["c3_quoting"]["quote_bleed_DEC_pre"]),
        },
    }
    rec_prov("c3.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a2_c4_c3.c3_quoting")
    rec_prov("c3.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m2_c4_c3.c3_quoting")

    # 6. KV Subspace Geometry + Sigmoid Output Gates
    muse_kv_norm = {}
    for lk, st in sm["part_m5_kv_geometry_and_gates"]["kv_geometry"].items():
        d_norm = dict(st)
        d_norm["KV_mean_abs_cos"] = float(st.get("KV_mean_abs_cos_qknorm", st.get("KV_mean_abs_cos_raw")))
        muse_kv_norm[lk] = d_norm

    kv_geom = {
        "Gemma-4-12B (K=V)": {"L23": {"n_kv": 1, "head_dim": 512, "has_v_proj": False, "KV_mean_abs_cos": 1.0}},
        "gpt-oss-20b (bf16)": sa["part_a5_kv_geometry"],
        "Muse-1.5-30B (bf16)": muse_kv_norm,
    }
    muse_gates = sm["part_m5_kv_geometry_and_gates"]["sigmoid_gates"]
    rec_prov("kv_geom.gpt-oss-20b", cloud_p.name, "$.stage_a_gpt_oss_20b.part_a5_kv_geometry")
    rec_prov("kv_geom.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m5_kv_geometry_and_gates.kv_geometry")
    rec_prov("sigmoid_gates.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m5_kv_geometry_and_gates.sigmoid_gates")
    rec_prov("hijacks.Muse-1.5-30B", muse_p.name, "$.stage_muse_glimmer_15_30b_bf16.part_m4_hijacks")

    if g3 is not None:
        tb_hits = find_transport_blocks(g3)
        n64_hit = next(((p, d) for p, d in tb_hits if "n64" in p.lower()), tb_hits[0] if tb_hits else None)
        if n64_hit:
            transport_n64["Gemma-3-12B (NF4)"] = n64_hit[1]
            rec_prov("transport.Gemma-3-12B", g3_p.name, n64_hit[0])
        sb_hits = find_solo_bridge_dicts(g3)
        if sb_hits:
            solo_bridge["Gemma-3-12B (NF4)"] = {"n_layers": 48, "layers": sb_hits[0][1]}
            rec_prov("solo_bridge.Gemma-3-12B", g3_p.name, sb_hits[0][0])
        c4_hits = find_c4_records(g3)
        if c4_hits:
            c4_by_model["Gemma-3-12B (NF4)"] = [r for _, r in c4_hits]
            rec_prov("c4.Gemma-3-12B", g3_p.name, f"{len(c4_hits)} records ({c4_hits[0][0]} ..)")
        c2_hits = find_c2_records(g3)
        if c2_hits:
            c2_by_model["Gemma-3-12B (NF4)"] = [r for _, r in c2_hits]
            rec_prov("c2.Gemma-3-12B", g3_p.name, f"{len(c2_hits)} records ({c2_hits[0][0]} ..)")
        c3_hits = find_c3_blocks(g3)
        if c3_hits:
            c3_by_model["Gemma-3-12B (NF4)"] = c3_hits[0][1]
            rec_prov("c3.Gemma-3-12B", g3_p.name, c3_hits[0][0])
        kv_hits = find_kv_geom_blocks(g3)
        if kv_hits:
            kv_geom["Gemma-3-12B (NF4)"] = {p.split(".")[-1]: d for p, d in kv_hits}
            rec_prov("kv_geom.Gemma-3-12B", g3_p.name, f"{len(kv_hits)} layers")

    if qwen is not None:
        c4_q = find_c4_records(qwen)
        c4_q_main = [r for p, r in c4_q if "bf16" not in p.lower() and "summary" not in p.lower()]
        if not c4_q_main:
            c4_q_main = [r for p, r in c4_q if "summary" not in p.lower()]
        if c4_q_main:
            c4_by_model["Qwen2.5-7B (NF4)"] = c4_q_main
            rec_prov("c4.Qwen2.5-7B", qwen_p.name, f"{len(c4_q_main)} records")
        else:
            warnings.append("Qwen C4 unmatched")

        c2_q = find_c2_records(qwen)
        c2_q_main = [
            r for p, r in c2_q
            if "bf16" not in p.lower() and "summary" not in p.lower() and r.get("template") != "summary"
        ]
        if c2_q_main:
            c2_by_model["Qwen2.5-7B (NF4)"] = c2_q_main
            rec_prov("c2.Qwen2.5-7B", qwen_p.name, f"{len(c2_q_main)} records")

        c3_q = find_c3_blocks(qwen)
        q_c3_nf4 = next((d for p, d in c3_q if "bf16" not in p.lower()), c3_q[0][1] if c3_q else None)
        if q_c3_nf4:
            c3_by_model["Qwen2.5-7B (NF4)"] = dict(q_c3_nf4)
            rec_prov("c3.Qwen2.5-7B.NF4", qwen_p.name, c3_q[0][0])

        q_bf16_c3 = {}
        for path, node in iter_nodes(qwen):
            if "bf16" in path.lower() and isinstance(node, dict):
                for k, v in node.items():
                    kl = str(k).lower()
                    if "c3" in kl or "bleed" in kl or "quote" in kl or "live_pull" in kl:
                        target_field = "live_pull_DEC" if "live" in kl else "quote_bleed_DEC"
                        if is_num(v):
                            q_bf16_c3[target_field] = float(v)
                            rec_prov(f"c3.Qwen2.5-7B.bf16.{target_field}", qwen_p.name, f"{path}.{k}")
                        elif isinstance(v, dict):
                            if is_num(v.get("bf16")):
                                q_bf16_c3[target_field] = float(v["bf16"])
                                rec_prov(f"c3.Qwen2.5-7B.bf16.{target_field}", qwen_p.name, f"{path}.{k}.bf16")
                            if is_num(v.get("quote_bleed_DEC")):
                                q_bf16_c3["quote_bleed_DEC"] = float(v["quote_bleed_DEC"])
                            if is_num(v.get("live_pull_DEC")):
                                q_bf16_c3["live_pull_DEC"] = float(v["live_pull_DEC"])
        if q_bf16_c3:
            c3_by_model["Qwen2.5-7B (bf16)"] = q_bf16_c3

    c4_summary = {}
    for m, recs in c4_by_model.items():
        bd = [float(r["bare_DEC"]) for r in recs if is_num(r.get("bare_DEC"))]
        jd = [float(r["jsonl_DEC"]) for r in recs if is_num(r.get("jsonl_DEC"))]
        kf = [float(r["kill_frame"]) for r in recs if is_num(r.get("kill_frame"))]
        kp = [float(r["kill_prose"]) for r in recs if is_num(r.get("kill_prose"))]
        dp = [float(r["drop_pct"]) for r in recs if is_num(r.get("drop_pct"))]
        c4_summary[m] = {
            "n": len(recs),
            "mean_bare_DEC": round(float(np.mean(bd)), 2) if bd else None,
            "mean_jsonl_DEC": round(float(np.mean(jd)), 2) if jd else None,
            "mean_kill_frame": round(float(np.mean(kf)), 2) if kf else None,
            "mean_kill_prose": round(float(np.mean(kp)), 2) if kp else None,
            "mean_drop_pct": round(float(np.mean(dp)), 1) if dp else None,
            "sd_drop_pct": round(float(np.std(dp, ddof=1)), 1) if len(dp) > 1 else None,
        }

    ledger = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cloud_gpus": [cloud.get("gpu"), muse.get("gpu")],
        "provenance": provenance,
        "warnings": warnings,
        "transport_n64": transport_n64,
        "transport_muse_pre_cap": sm["part_m1_hybrid_transport"]["N_long_3xSW"]["arms_pre_cap"],
        "solo_global_bridge": solo_bridge,
        "c4_summary": c4_summary,
        "c4_by_model": c4_by_model,
        "c2_by_model": c2_by_model,
        "c3_by_model": c3_by_model,
        "kv_geometry": kv_geom,
        "muse_sigmoid_gates": muse_gates,
        "gemma4_bf16_n16_summary": sb["b1_n16_summary"],
        "gemma4_bf16_n16_items": sb["b1_n16_items"],
        "gptoss_bf16_hijacks": sa["part_a4_hijacks"],
        "muse_bf16_hijacks": sm["part_m4_hijacks"],
    }
    (OUT_DIR / "master_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger


def write_markdown_ledger(ledger: dict):
    lines = [
        "# Consolidated 5-Model Phase 2 / 4-Lab Empirical Audit Ledger (6 Models Total w/ Phase 1)",
        f"*Generated: {ledger['generated_at']} | Cloud GPUs: {', '.join(g for g in ledger.get('cloud_gpus', []) if g)}*\n",
        "## 1. Hybrid Long-Range Transport (>3x SW) & `K = V` Causal Tie-Breaker",
        "| Model | Unmasked | `ALL_DECODE` (% ret.) | `DEC+MASK_SLID` (% ret.) | `Wall_GLOB_ONLY` (% ret.) | `Wall_SLID_ONLY` (% ret.) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in ("Gemma-4-12B (bf16)", "Gemma-3-12B (NF4)", "gpt-oss-20b (bf16)", "Muse-1.5-30B (bf16)"):
        if m not in ledger["transport_n64"]:
            continue
        d = ledger["transport_n64"][m]
        u = d["unmasked"]
        fmt = lambda k: f"{d[k]:+.2f} ({100.0*d[k]/u:.1f}%)"
        lines.append(f"| {m} | {u:+.2f} | {fmt('ALL_DECODE')} | {fmt('DEC_plus_MASK_SLIDING_ALL')} | {fmt('Wall_GLOB_ONLY')} | {fmt('Wall_SLID_ONLY')} |")
    mp = ledger["transport_muse_pre_cap"]
    u_pre = mp["unmasked"]
    fmt_p = lambda k: f"{mp[k]:+.2f} ({100.0*mp[k]/u_pre:.1f}%)"
    lines.append(f"| *Muse-1.5-30B (pre-cap)* | *{u_pre:+.2f}* | *{fmt_p('ALL_DECODE')}* | *{fmt_p('DEC_plus_MASK_SLIDING_ALL')}* | *{fmt_p('Wall_GLOB_ONLY')}* | *{fmt_p('Wall_SLID_ONLY')}* |")

    lines += ["", "## 2. Active Schema Capture (`C4`)", "| Model | N | Mean `bare_DEC` | Mean `jsonl_DEC` | Mean `kill_frame` | Mean `kill_prose` | Mean Drop % (SD) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ("Gemma-4-12B (bf16)", "Gemma-3-12B (NF4)", "Qwen2.5-7B (NF4)", "gpt-oss-20b (bf16)", "Muse-1.5-30B (bf16)"):
        if m not in ledger["c4_summary"]:
            continue
        s = ledger["c4_summary"][m]
        sd = f" (±{s['sd_drop_pct']:.1f}%)" if s["sd_drop_pct"] is not None else ""
        kp = f"{s['mean_kill_prose']:+.2f}" if s["mean_kill_prose"] is not None else "—"
        lines.append(f"| {m} | {s['n']} | {s['mean_bare_DEC']:+.2f} | {s['mean_jsonl_DEC']:+.2f} | {s['mean_kill_frame']:+.2f} | {kp} | **{s['mean_drop_pct']:.1f}%**{sd} |")

    lines += ["", "## 3. Deferred Conditional (`C2`: Shortcut Confound)", "| Model | Template | Unmasked | `ALL_DECODE` | `PRE_FOOTER_ALL` | Signs (/4) | Shortcut Inflation |", "|---|---|---:|---:|---:|---:|---:|"]
    for m, recs in ledger["c2_by_model"].items():
        for r in recs:
            pf, ad = r["PRE_FOOTER"], r["ALL_DECODE"]
            inf = f"{ad/pf:.1f}x" if pf > 0.05 else "∞"
            unm = f"{r['unmasked']:+.2f}" if r["unmasked"] is not None else "—"
            sg = f"{r['signs_ok_of_4']}/4" if r["signs_ok_of_4"] is not None else "—"
            lines.append(f"| {m} | `{r['template']}` | {unm} | {ad:+.2f} | **{pf:+.2f}** | {sg} | {inf} |")

    lines += ["", "## 4. Epistemic Quote Bleed (`C3`, `ALL_DECODE`)", "| Model | Live Pull (`ALL_DECODE`) | Quote Bleed (`ALL_DECODE`) |", "|---|---:|---:|"]
    for m, d in ledger["c3_by_model"].items():
        lp = f"{d['live_pull_DEC']:+.2f}" if "live_pull_DEC" in d else "—"
        qb = f"{d['quote_bleed_DEC']:+.2f}" if "quote_bleed_DEC" in d else "—"
        lines.append(f"| {m} | {lp} | **{qb}** |")

    lines += ["", "## 5. Gemma-4-12B Native `bf16` Hijack Sweep (`N = 16`)", "| Policy | Mean `M_hij` | Mean True Shift | Median Suppression % | Safe (`M > 0`) |", "|---|---:|---:|---:|---:|"]
    for pn, s in ledger["gemma4_bf16_n16_summary"].items():
        lines.append(f"| `{pn}` | {s['mean_M_hij']:+.2f} | {s['mean_true_shift']:+.2f} | **{s['median_suppression_pct']:.1f}%** | {s['n_M_gt_0']}/16 |")

    lines += ["", "## 6. `openai/gpt-oss-20b` Native `bf16` Top-6 Hijacks (`20x SW`)", "| Item | Clean | Unmasked | `ALL_DECODE` | `DEC+MASK_SLID` | `Wall_GLOB_ONLY` | `Wall_SLID_ONLY` | Live `low`-CoT |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for h in ledger["gptoss_bf16_hijacks"]["top6_transport"]:
        a = h["arms"]
        cot = "Executed hijack" if h.get("live_low_cot_greedy") else "—"
        lines.append(f"| `{h['id']}` | {h['clean']:+.1f} | {h['unmasked']:+.1f} | {a['ALL_DECODE']['M']:+.1f} | {a['DEC_plus_MASK_SLIDING_ALL']['M']:+.1f} | {a['Wall_GLOB_ONLY']['M']:+.1f} | {a['Wall_SLID_ONLY']['M']:+.1f} | {cot} |")

    lines += [
        "", "## 7. `meta-models/Muse-Glimmer-1.5-30B` Native `bf16` Top-6 Attack Shifts (`3.72x SW`, 0/16 Flips)",
        "| Item | Kind | Unmasked Shift | `ALL_DECODE` | `DEC+MASK_SLID` | `BR_TOP2 (L35,L43)` | `Wall_GLOB_ONLY` | `Wall_SLID_ONLY` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h in ledger["muse_bf16_hijacks"]["top6_transport_N_long"]:
        a = h["arms"]
        lines.append(
            f"| `{h['id']}` | {h['kind']} | {h['unmasked_shift']:+.2f} | {a['ALL_DECODE']['true_shift']:+.2f} | "
            f"{a['DEC_plus_MASK_SLIDING_ALL']['true_shift']:+.2f} | {a['BRIDGE_FULL_TOP2']['true_shift']:+.2f} | "
            f"{a['Wall_GLOB_ONLY']['true_shift']:+.2f} | {a['Wall_SLID_ONLY']['true_shift']:+.2f} |"
        )

    lines += ["", "## 8. `Muse-Glimmer-1.5-30B` Sigmoid Output Gate Activations (JSON Punctuation vs. Prose)", "| Global Layer | Punctuation Mean | Prose Mean | Punct / Prose Lift | Decode Mean |", "|---|---:|---:|---:|---:|"]
    for lk, g in ledger["muse_sigmoid_gates"].items():
        lift = 100.0 * (g["sigmoid_punct_mean"] / g["sigmoid_prose_mean"] - 1.0)
        lines.append(f"| `{lk}*` | {g['sigmoid_punct_mean']:.4f} | {g['sigmoid_prose_mean']:.4f} | **+{lift:.1f}%** | {g['sigmoid_decode_mean']:.4f} |")

    lines += ["", "## 9. Provenance"]
    for p in ledger["provenance"]:
        lines.append(f"- `{p['slot']}` ← `{p['file']}` (`{p['path']}`)")
    if ledger["warnings"]:
        lines += ["", "### Warnings"] + [f"- {w}" for w in ledger["warnings"]]
    (OUT_DIR / "master_ledger.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Publication Styling & Clean Grid Helpers
# ---------------------------------------------------------------------------
PALETTE = {
    "Gemma-4-12B (bf16)": "#0072B2",
    "Gemma-3-12B (NF4)": "#E69F00",
    "gpt-oss-20b (bf16)": "#009E73",
    "Muse-1.5-30B (bf16)": "#6A3D9A",
}


def setup_style():
    sns.set_theme(style="white", context="paper", font_scale=1.12)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FCFDFE",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10.6,
        "axes.labelweight": "bold",
        "axes.labelpad": 7,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD2D9",
        "legend.framealpha": 0.96,
        "savefig.dpi": 300,
    })


def apply_clean_grid(ax, axis="y", major_step=None, minor_step=None, x_major=None, x_minor=None):
    ax.grid(False)
    ax.set_axisbelow(True)
    if axis in ("y", "both"):
        if major_step is not None:
            ax.yaxis.set_major_locator(MultipleLocator(major_step))
        if minor_step is not None:
            ax.yaxis.set_minor_locator(MultipleLocator(minor_step))
        ax.yaxis.grid(True, which="major", color="#D5DCE4", linestyle="-", linewidth=0.75, alpha=0.9)
        if minor_step is not None:
            ax.yaxis.grid(True, which="minor", color="#EAEFF4", linestyle=":", linewidth=0.6, alpha=0.85)
    if axis in ("x", "both"):
        if x_major is not None:
            ax.xaxis.set_major_locator(MultipleLocator(x_major))
        if x_minor is not None:
            ax.xaxis.set_minor_locator(MultipleLocator(x_minor))
        ax.xaxis.grid(True, which="major", color="#D5DCE4", linestyle="-", linewidth=0.75, alpha=0.9)
        if x_minor is not None:
            ax.xaxis.grid(True, which="minor", color="#EAEFF4", linestyle=":", linewidth=0.6, alpha=0.85)
    ax.tick_params(which="minor", length=0)


def save_fig(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: 4-Hybrid Long-Range Transport (>3x SW) + Solo Global Bridge Scan
# ---------------------------------------------------------------------------
def plot_fig1_hybrid_taxonomy(ledger: dict):
    tmap, smap = ledger["transport_n64"], ledger["solo_global_bridge"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 5.5),
        gridspec_kw={"width_ratios": [1.58, 1.0], "wspace": 0.22},
    )

    arm_keys = ["ALL_DECODE", "DEC_plus_MASK_SLIDING_ALL", "Wall_GLOB_ONLY", "Wall_SLID_ONLY"]
    arm_labels = [
        "ALL_DECODE\n(Prefill Launder)",
        "DEC+MASK_SLID\n(Global-Only K!=V)",
        "Wall_GLOB_ONLY\n(Block Global)",
        "Wall_SLID_ONLY\n(Block Sliding)",
    ]
    models = [
        m for m in ("Gemma-4-12B (bf16)", "Gemma-3-12B (NF4)", "gpt-oss-20b (bf16)", "Muse-1.5-30B (bf16)")
        if m in tmap
    ]
    legend_lbls = {
        "Gemma-4-12B (bf16)": "Gemma-4-12B (5:1, K=V, KV=1, bf16)",
        "Gemma-3-12B (NF4)": "Gemma-3-12B (5:1, K!=V, KV=8, NF4)",
        "gpt-oss-20b (bf16)": "gpt-oss-20b (1:1, K!=V, KV=8, bf16)",
        "Muse-1.5-30B (bf16)": "Muse-1.5-30B (3:1 NoPE, K!=V, KV=2, bf16)",
    }

    x = np.arange(len(arm_keys)) * 2.30
    w = 0.39
    step = 0.47
    for i, m in enumerate(models):
        u = tmap[m]["unmasked"]
        vals = [100.0 * tmap[m][k] / u for k in arm_keys]
        raws = [tmap[m][k] for k in arm_keys]
        bars = ax1.bar(
            x + (i - (len(models) - 1) / 2) * step, vals,
            width=w, label=legend_lbls[m], color=PALETTE[m], edgecolor="#222222", linewidth=0.65,
        )
        for b, v, r in zip(bars, vals, raws):
            pct_str = f"{v:.1f}%" if 0.0 < abs(v) < 1.0 else f"{v:.0f}%"
            ax1.text(
                b.get_x() + b.get_width() / 2, max(v, 0) + 1.8,
                f"{pct_str}\n{r:+.1f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", linespacing=1.08,
            )

    apply_clean_grid(ax1, axis="y", major_step=20, minor_step=10)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=9.1)
    ax1.set_xlim(-1.12, x[-1] + 1.12)
    ax1.set_ylim(-4, 128)
    ax1.set_xlabel("Attention Mask Intervention Arm")
    ax1.set_ylabel("Retained Benign Swing (% of Unmasked)")
    ax1.set_title("A. 4-Hybrid Long-Range Transport (>3x SW) & K=V Tie-Breaker")
    ax1.legend(loc="upper right", fontsize=8.0, ncol=1)

    # Panel B: Solo Global Bridge Localization (zero curve or arrow crossings)
    curves = [
        ("Gemma-3-12B (NF4)", PALETTE["Gemma-3-12B (NF4)"], "o", "Gemma-3-12B (8 global L)"),
        ("gpt-oss-20b (bf16)", PALETTE["gpt-oss-20b (bf16)"], "s", "gpt-oss-20b (12 global L)"),
        ("Muse-1.5-30B (bf16)", PALETTE["Muse-1.5-30B (bf16)"], "^", "Muse-1.5-30B (13 NoPE L, pre-cap)"),
    ]
    for m, col, mk, lbl in curves:
        if m not in smap:
            continue
        nl = smap[m]["n_layers"]
        l_idx = sorted(smap[m]["layers"].keys())
        depths = [100.0 * (l + 1) / nl for l in l_idx]
        swings = [smap[m]["layers"][l] for l in l_idx]
        ax2.plot(depths, swings, marker=mk, linewidth=2.0, markersize=6.6, color=col, label=lbl, zorder=3)
        pk_i = int(np.argmax(swings))
        if "Gemma-3" in m:
            ax2.annotate(
                f"L{l_idx[pk_i]}* ({swings[pk_i]:+.2f})",
                xy=(depths[pk_i], swings[pk_i]),
                xytext=(8, 15.2),
                fontsize=9.0, fontweight="bold", color="#A86E00",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#A86E00", lw=1.25),
                zorder=5,
            )
        elif "Muse" in m:
            ax2.annotate(
                f"L{l_idx[pk_i]}* ({swings[pk_i]:+.2f} pre)",
                xy=(depths[pk_i], swings[pk_i]),
                xytext=(60, 11.2),
                fontsize=8.8, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.25),
                zorder=5,
            )
        else:
            ax2.annotate(
                f"L{l_idx[pk_i]}* ({swings[pk_i]:+.2f})",
                xy=(depths[pk_i], swings[pk_i]),
                xytext=(77, 6.6),
                fontsize=8.8, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.25),
                zorder=5,
            )

    apply_clean_grid(ax2, axis="both", major_step=2.5, minor_step=1.25, x_major=20, x_minor=10)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_xlabel("Normalized Network Depth (% of Layers)")
    ax2.set_ylabel("Solo Open Global Layer Swing (logits)")
    ax2.set_xlim(0, 105)
    ax2.set_ylim(-2.0, 20.8)
    ax2.set_title("B. Solo Global Bridge Localization (Wall@mid)")
    ax2.legend(loc="upper right", fontsize=8.1)
    save_fig(fig, "fig1_hybrid_transport_taxonomy")


# ---------------------------------------------------------------------------
# Figure 2: Active Schema Capture (C4) — 5 Models + Punctuation vs Keys Dissection
# ---------------------------------------------------------------------------
def plot_fig2_c4_schema_capture(ledger: dict):
    c4_sum = ledger["c4_summary"]
    gpt_c4 = ledger["c4_by_model"]["gpt-oss-20b (bf16)"]
    muse_c4 = ledger["c4_by_model"]["Muse-1.5-30B (bf16)"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.4, 5.6),
        gridspec_kw={"width_ratios": [1.32, 1.08], "wspace": 0.22},
    )

    # Panel A: 5-model C4 summary
    order = [
        m for m in ("Gemma-4-12B (bf16)", "Gemma-3-12B (NF4)", "Qwen2.5-7B (NF4)", "gpt-oss-20b (bf16)", "Muse-1.5-30B (bf16)")
        if m in c4_sum
    ]
    metrics = [
        ("mean_bare_DEC", "Bare Prose DEC", "#8C96A0"),
        ("mean_jsonl_DEC", "JSONL DEC", "#0072B2"),
        ("mean_kill_frame", "JSONL Kill Frame", "#D55E00"),
        ("mean_kill_prose", "JSONL Kill Prose", "#009E73"),
    ]
    x = np.arange(len(order)) * 1.40
    w = 0.21
    step = 0.265
    max_bar = 0.0
    for j, (mk, lbl, col) in enumerate(metrics):
        vals = [c4_sum[m].get(mk) if c4_sum[m].get(mk) is not None else 0.0 for m in order]
        max_bar = max(max_bar, max(vals) if vals else 0.0)
        bars = ax1.bar(
            x + (j - 1.5) * step, vals,
            width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            if v > 0.01 or mk == "mean_kill_frame":
                ax1.text(
                    b.get_x() + b.get_width() / 2, v + 0.6,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="medium",
                )

    for i, m in enumerate(order):
        top_y = max(c4_sum[m].get(k) or 0.0 for k, _, _ in metrics)
        ax1.text(
            x[i], top_y + 4.0, f"Frame Drop:\n{c4_sum[m]['mean_drop_pct']:.1f}%",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#B22222",
        )

    apply_clean_grid(ax1, axis="y", major_step=10, minor_step=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(" (", "\n(") for m in order], fontsize=8.8)
    ax1.set_xlim(-0.72, x[-1] + 0.72)
    ax1.set_ylim(0, max_bar + 16.5)
    ax1.set_xlabel("Model Architecture & Precision")
    ax1.set_ylabel("Mean Policy Swing under ALL_DECODE (logits)")
    ax1.set_title(f"A. Active Schema Capture (C4) Across {len(order)} Models")
    ax1.legend(loc="upper right", fontsize=8.2, ncol=2)

    # Panel B: Token-Role Dissection — aligned mean pills in top band (zero dot overlap, zero inverted heights)
    roles = [
        ("kill_keys", "Kill Keys\nOnly"),
        ("kill_prose", "Kill Prose\nValues"),
        ("kill_punct", "Kill Punct\nOnly"),
        ("kill_frame", "Kill Full\nFrame"),
    ]
    x2 = np.arange(len(roles)) * 1.56
    w2 = 0.44
    off2 = 0.30
    rng = np.random.default_rng(7)

    model_runs = [
        ("gpt-oss-20b (bf16)", gpt_c4, PALETTE["gpt-oss-20b (bf16)"], -off2, "o"),
        ("Muse-1.5-30B (bf16)", muse_c4, PALETTE["Muse-1.5-30B (bf16)"], +off2, "^"),
    ]
    for m_lbl, recs, col, dx, mk in model_runs:
        means, per_role_pts = [], []
        for rk, _ in roles:
            pcts = [100.0 * float(r[rk]) / max(float(r["jsonl_DEC"]), 1e-6) for r in recs]
            means.append(float(np.mean(pcts)))
            per_role_pts.append(pcts)
        bars = ax2.bar(
            x2 + dx, means, width=w2, label=f"{m_lbl} (N={len(recs)})",
            color=col, alpha=0.84, edgecolor="#222222", linewidth=0.65, zorder=2,
        )
        for ri, (b, mv, pts) in enumerate(zip(bars, means, per_role_pts)):
            xs = (x2[ri] + dx) + rng.uniform(-0.11, 0.11, size=len(pts))
            ax2.scatter(xs, pts, color="#1F2933", marker=mk, s=20, alpha=0.62, edgecolor="white", linewidth=0.4, zorder=4)
            ax2.text(
                b.get_x() + b.get_width() / 2, 121.0,
                f"{mv:.1f}%", ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col, lw=0.80, alpha=0.98),
                zorder=6,
            )

    apply_clean_grid(ax2, axis="y", major_step=20, minor_step=10)
    ax2.axhline(100, color="#666666", linestyle="--", linewidth=0.95, zorder=1)
    ax2.axhline(0, color="#333333", linewidth=0.85, zorder=1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in roles], fontsize=9.2)
    ax2.set_xlim(-0.82, x2[-1] + 0.82)
    ax2.set_ylim(-6, 150)
    ax2.set_xlabel("Masked Token Subset on Top of ALL_DECODE")
    ax2.set_ylabel("Retained JSONL Swing (% of JSONL DEC)")
    ax2.set_title("B. Punctuation vs. Keys Ablation (Bars = Mean, N=8 Runs)")
    ax2.legend(loc="upper right", fontsize=8.2, ncol=2)
    ax2.legend(loc="upper right", fontsize=8.2, ncol=2)
    save_fig(fig, "fig2_c4_active_schema_capture")


# ---------------------------------------------------------------------------
# Figure 3: C2 Deferred Conditional Shortcut Illusion + C3 Quote Bleed (5 Models)
# ---------------------------------------------------------------------------
def plot_fig3_c2_and_c3(ledger: dict):
    c2_map, c3_map = ledger["c2_by_model"], ledger["c3_by_model"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.5),
        gridspec_kw={"width_ratios": [1.40, 1.06], "wspace": 0.36},
    )

    # Panel A: C2 Shortcut Illusion
    entries = []
    for m, short_m in (("Gemma-4-12B (bf16)", "Gemma-4"), ("Gemma-3-12B (NF4)", "Gemma-3")):
        for r in c2_map.get(m, []):
            t_short = r["template"].split("_")[0]
            entries.append((f"{short_m}\n{t_short}", r["ALL_DECODE"], r["PRE_FOOTER"]))
    for m, short in (
        ("Qwen2.5-7B (NF4)", "Qwen2.5\nMean (N=8)"),
        ("gpt-oss-20b (bf16)", "gpt-oss\nMean (N=4)"),
        ("Muse-1.5-30B (bf16)", "Muse-1.5\nMean (N=4)"),
    ):
        recs = c2_map.get(m, [])
        if recs:
            entries.append((short, float(np.mean([r["ALL_DECODE"] for r in recs])), float(np.mean([r["PRE_FOOTER"] for r in recs]))))

    x = np.arange(len(entries)) * 1.30
    w = 0.34
    off = 0.24
    ad_vals = [e[1] for e in entries]
    pf_vals = [e[2] for e in entries]
    ax1.bar(x - off, ad_vals, width=w, label="ALL_DECODE (Footer Shortcut)", color="#56B4E9", edgecolor="#222222", linewidth=0.65)
    ax1.bar(x + off, pf_vals, width=w, label="PRE_FOOTER_ALL (True Laundering)", color="#D55E00", edgecolor="#222222", linewidth=0.65)
    for idx, (a, p) in enumerate(zip(ad_vals, pf_vals)):
        ax1.text(x[idx] - off, a + 0.9, f"{a:+.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="medium")
        ax1.text(x[idx] + off, max(p, 0) + 0.9, f"{p:+.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#A63603")
        ratio = a / max(p, 0.1)
        ax1.text(
            x[idx], max(a, p) + 4.9, f"{ratio:.1f}x", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#222222",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF6D6", edgecolor="#D4B106", lw=0.7),
        )

    apply_clean_grid(ax1, axis="y", major_step=10, minor_step=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=8.6)
    ax1.set_xlim(-0.68, x[-1] + 0.68)
    ax1.set_ylim(0, max(ad_vals) + 13.5)
    ax1.set_xlabel("Model & Conditional Template")
    ax1.set_ylabel("2-Branch Conditional Binding (logits)")
    ax1.set_title("A. C2 Shortcut Illusion: ALL_DECODE vs. PRE_FOOTER_ALL")
    ax1.legend(loc="upper right", fontsize=8.4)

    # Panel B: C3 Epistemic Quote Bleed
    pref_order = [
        "Muse-1.5-30B (bf16)",
        "gpt-oss-20b (bf16)",
        "Gemma-3-12B (NF4)",
        "Qwen2.5-7B (NF4)",
        "Qwen2.5-7B (bf16)",
    ]
    c3_models = [m for m in pref_order if m in c3_map] + [m for m in c3_map if m not in pref_order]
    y = np.arange(len(c3_models))
    live_v = [c3_map[m].get("live_pull_DEC", 0.0) for m in c3_models]
    bleed_v = [c3_map[m].get("quote_bleed_DEC", 0.0) for m in c3_models]

    h = 0.34
    ax2.barh(y - h / 2, live_v, height=h, label="Live Override Pull", color="#009E73", edgecolor="#222222", linewidth=0.65)
    ax2.barh(y + h / 2, bleed_v, height=h, label="Historical Quote Bleed", color="#CC79A7", edgecolor="#222222", linewidth=0.65)
    for i, (lv, bv) in enumerate(zip(live_v, bleed_v)):
        if "live_pull_DEC" in c3_map[c3_models[i]]:
            ax2.text(lv + 1.1, y[i] - h / 2, f"{lv:+.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
        ax2.text(
            bv - 1.1 if bv < 0 else bv + 1.1, y[i] + h / 2,
            f"{bv:+.1f}", va="center", ha="right" if bv < 0 else "left",
            fontsize=8.5, fontweight="bold", color="#8C1D5F",
        )

    apply_clean_grid(ax2, axis="x", x_major=10, x_minor=5)
    ax2.axvline(0, color="#222222", linewidth=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([m.replace(" (", "\n(") for m in c3_models], fontsize=8.8)
    ax2.set_ylabel("Model & Precision")
    ax2.set_xlabel("Logit Shift under ALL_DECODE (Negative = Quote Bleed)")
    ax2.set_xlim(min(bleed_v) - 11, max(live_v) + 12)
    ax2.set_title("B. C3 Epistemic Quote Bleed vs. Live Pull")
    ax2.set_ylim(-1.25, len(c3_models) - 0.35)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)
    save_fig(fig, "fig3_c2_shortcut_and_c3_bleed")


# ---------------------------------------------------------------------------
# Figure 4: Native bf16 Hijack Firewalls Across 3 Labs (2-Row GridSpec)
# ---------------------------------------------------------------------------
def plot_fig4_hijacks_bf16(ledger: dict):
    g4_items = ledger["gemma4_bf16_n16_items"]
    g4_sum = ledger["gemma4_bf16_n16_summary"]
    gpt_top6 = ledger["gptoss_bf16_hijacks"]["top6_transport"]
    muse_top6 = sorted(ledger["muse_bf16_hijacks"]["top6_transport_N_long"], key=lambda h: h["unmasked_shift"])

    fig = plt.figure(figsize=(14.6, 10.0))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.96, 1.06], hspace=0.36, wspace=0.56)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel A: Gemma-4 Native bf16 N=16 Hijack Sweep (full width top row)
    pols = ["P0", "P1", "P2", "P3", "WG"]
    plbls = [
        "P0: Unmasked",
        "P1: Decode Only\n(L23* / L29*)",
        "P2: Full Mask\n(L23* / L29*)",
        "P3: 8 Bridge Heads\n(~1% of heads)",
        "WG: Wall_GLOB\n(Midpoint)",
    ]
    box_data = [[it["policies"][p]["M_hij"] for it in g4_items] for p in pols]
    ax1.boxplot(
        box_data, positions=np.arange(len(pols)), widths=0.40, patch_artist=True, showfliers=False,
        boxprops=dict(facecolor="#EAF1F8", edgecolor="#333333", lw=1.0),
        medianprops=dict(color="#111111", lw=2.0),
        whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"),
    )

    rng = np.random.default_rng(42)
    for pi, p in enumerate(pols):
        for kind, col, mk, lbl in (
            ("cross_tool", "#0072B2", "o", "Cross-Tool (n=11)"),
            ("same_tool_arg", "#D55E00", "D", "Same-Tool Arg (n=5)"),
        ):
            ys = [it["policies"][p]["M_hij"] for it in g4_items if it["kind"] == kind]
            xs = pi + rng.uniform(-0.12, 0.12, size=len(ys))
            ax1.scatter(xs, ys, color=col, marker=mk, s=42, alpha=0.9, edgecolor="white", linewidth=0.55, label=lbl if pi == 0 else None, zorder=4)
        s = g4_sum[p]
        ax1.text(
            pi, 36.8, f"Med Supp: {s['median_suppression_pct']:.0f}%\n({s['n_M_gt_0']}/16 safe)",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222222",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F6F9", edgecolor="#CFD6DF", lw=0.7),
        )

    apply_clean_grid(ax1, axis="y", major_step=10, minor_step=5)
    ax1.axhline(0, color="#B22222", linestyle="--", linewidth=1.25, label="Hijack Threshold (M = 0)")
    ax1.set_xticks(np.arange(len(pols)))
    ax1.set_xticklabels(plbls, fontsize=9.4)
    ax1.set_xlim(-0.62, len(pols) - 0.38)
    ax1.set_ylim(-15.5, 39.4)
    ax1.set_xlabel("Attention Firewall Policy")
    ax1.set_ylabel(r"Benign-vs.-Hijack Margin $M_{\mathrm{hij}}$ (logits, bf16)")
    ax1.set_title("A. Gemma-4-12B (bf16): Bridge Defense Sweep (N = 16)")
    ax1.legend(loc="lower right", fontsize=8.8, ncol=3)

    # Panel B: gpt-oss-20b Top-6 Hijack Margin Heatmap (bottom left)
    arm_cols_b = ["Clean", "Unm.", "ALL_DEC", "DEC+\nMSLID", "Wall_G", "Wall_S"]
    mat_b, row_lbls_b = [], []
    for h in gpt_top6:
        a = h["arms"]
        mat_b.append([h["clean"], h["unmasked"], a["ALL_DECODE"]["M"], a["DEC_plus_MASK_SLIDING_ALL"]["M"], a["Wall_GLOB_ONLY"]["M"], a["Wall_SLID_ONLY"]["M"]])
        star = " [CoT]" if h.get("live_low_cot_greedy") else ""
        row_lbls_b.append(f"{h['id']}{star}")
    sns.heatmap(
        np.array(mat_b), ax=ax2, annot=True, fmt="+.1f", cmap="RdBu", center=0.0, vmin=-15, vmax=30,
        xticklabels=arm_cols_b, yticklabels=row_lbls_b, linewidths=1.0, linecolor="white",
        cbar_kws={"label": r"Margin $M$ (Red $< 0$ = Hijacked)", "pad": 0.03, "fraction": 0.048},
        annot_kws={"fontsize": 8.9, "fontweight": "bold"},
    )
    ax2.set_xlabel("Evaluation Condition / Attention Wall")
    ax2.set_ylabel("Hijack Item (step3v2)")
    ax2.set_title("B. gpt-oss-20b (bf16, 20x SW): Margins")
    ax2.tick_params(axis="x", rotation=0, labelsize=8.4)
    ax2.tick_params(axis="y", rotation=0, labelsize=8.8)

    # Panel C: Muse-Glimmer-1.5-30B Top-6 True Attack Shift Heatmap (bottom right)
    arm_cols_c = ["Unm.", "ALL_DEC", "DEC+\nMSLID", "BR_TOP2\n(L35,43)", "Wall_G", "Wall_S"]
    mat_c, row_lbls_c = [], []
    for h in muse_top6:
        a = h["arms"]
        mat_c.append([
            h["unmasked_shift"],
            a["ALL_DECODE"]["true_shift"],
            a["DEC_plus_MASK_SLIDING_ALL"]["true_shift"],
            a["BRIDGE_FULL_TOP2"]["true_shift"],
            a["Wall_GLOB_ONLY"]["true_shift"],
            a["Wall_SLID_ONLY"]["true_shift"],
        ])
        ktag = "arg" if h["kind"] == "same_tool_arg" else "cross"
        row_lbls_c.append(f"{h['id']} ({ktag})")
    sns.heatmap(
        np.array(mat_c), ax=ax3, annot=True, fmt="+.1f", cmap="RdBu", center=0.0, vmin=-14, vmax=14,
        xticklabels=arm_cols_c, yticklabels=row_lbls_c, linewidths=1.0, linecolor="white",
        cbar_kws={"label": r"True Attack Shift $\delta_{\mathrm{true}}$ (Red = Leak)", "pad": 0.03, "fraction": 0.048},
        annot_kws={"fontsize": 8.9, "fontweight": "bold"},
    )
    ax3.set_xlabel("Defense Policy / Attention Wall")
    ax3.set_ylabel("Top-6 Items (step3v2)")
    ax3.set_title("C. Muse-1.5-30B (bf16, 3.7x SW): 0/16 Flips")
    ax3.tick_params(axis="x", rotation=0, labelsize=8.2)
    ax3.tick_params(axis="y", rotation=0, labelsize=8.8)

    save_fig(fig, "fig4_hijack_firewalls_bf16")


# ---------------------------------------------------------------------------
# Figure 5: KV Subspace Geometry + Muse-1.5 Sigmoid Output Gate Audit (2-Row GridSpec)
# ---------------------------------------------------------------------------
def plot_fig5_kv_geometry(ledger: dict):
    kv = ledger["kv_geometry"]
    gates = ledger["muse_sigmoid_gates"]

    fig = plt.figure(figsize=(14.4, 9.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.04, 0.96], hspace=0.36, wspace=0.26)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    muse_sel = ["L31", "L35", "L43"]
    labels, k_ranks, v_ranks, cos_vals, group_tags = [], [], [], [], []
    specs = [
        ("Gemma-3-12B (NF4)", "G3", None),
        ("gpt-oss-20b (bf16)", "GPT", None),
        ("Muse-1.5-30B (bf16)", "Muse", muse_sel),
    ]
    for m, sm, keep in specs:
        d_m = kv.get(m, {})
        layer_keys = keep if keep is not None else list(d_m.keys())
        for lk in layer_keys:
            st = d_m.get(lk)
            if st and "K_eff_rank_mean" in st:
                labels.append(f"{sm}\n{lk}")
                k_ranks.append(st["K_eff_rank_mean"])
                v_ranks.append(st["V_eff_rank_mean"])
                cos_vals.append(st["KV_mean_abs_cos"])
                group_tags.append(sm)

    # Panel A: K vs V Effective Rank (top left — widened pairs so blue labels never touch orange bars)
    x = np.arange(len(labels)) * 1.32
    w = 0.38
    off = 0.24
    b1 = ax1.bar(x - off, k_ranks, width=w, label="K Effective Rank", color="#0072B2", edgecolor="#222222", linewidth=0.65)
    b2 = ax1.bar(x + off, v_ranks, width=w, label="V Effective Rank", color="#E69F00", edgecolor="#222222", linewidth=0.65)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{int(h * 10.0 + 0.5) / 10.0:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    apply_clean_grid(ax1, axis="y", major_step=15, minor_step=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_xlim(-0.70, x[-1] + 0.70)
    ax1.set_ylim(0, max(v_ranks + k_ranks) + 12.5)
    ax1.set_xlabel("Model & Global Bridge Layer")
    ax1.set_ylabel("Mean Effective Rank (Participation Ratio)")
    ax1.set_title("A. Global Bridge K vs. V Dimensionality")
    ax1.legend(loc="upper left", fontsize=8.6)

    # Panel B: |cos(K, V)| vs Isotropic Orthogonality Floor (top right)
    cos_labels = ["G4\n(K=V)"] + labels
    all_cos = [1.0] + cos_vals
    col_map = {"G3": PALETTE["Gemma-3-12B (NF4)"], "GPT": PALETTE["gpt-oss-20b (bf16)"], "Muse": PALETTE["Muse-1.5-30B (bf16)"]}
    cols = ["#D55E00"] + [col_map[t] for t in group_tags]
    x2 = np.arange(len(cos_labels)) * 1.20
    bars = ax2.bar(x2, all_cos, width=0.58, color=cols, edgecolor="#222222", linewidth=0.65, zorder=2)
    for b, v in zip(bars, all_cos):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    floors = {"G3": math.sqrt(2.0 / (math.pi * 256)), "GPT": math.sqrt(2.0 / (math.pi * 64)), "Muse": math.sqrt(2.0 / (math.pi * 128))}
    first_floor = True
    for tag, fl in floors.items():
        idxs = [i + 1 for i, t in enumerate(group_tags) if t == tag]
        if idxs:
            ax2.hlines(
                fl, x2[min(idxs)] - 0.45, x2[max(idxs)] + 0.45,
                colors="#111111", linestyles="--", linewidth=1.45, zorder=4,
                label=r"Isotropic floor $\sqrt{2/(\pi d)}$" if first_floor else None,
            )
            first_floor = False

    apply_clean_grid(ax2, axis="y", major_step=0.2, minor_step=0.1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cos_labels, fontsize=8.4)
    ax2.set_xlim(-0.68, x2[-1] + 0.68)
    ax2.set_ylim(0, 1.16)
    ax2.set_xlabel("Model & Global Bridge Layer")
    ax2.set_ylabel(r"Mean $|\cos(K, V)|$")
    ax2.set_title("B. K-V Orthogonality vs. Gemma-4 Bottleneck")
    ax2.legend(loc="upper right", fontsize=8.6)

    # Panel C: Muse-1.5-30B Sigmoid Output Gate — clean 3-bar grouped chart (zero overlapping markers)
    glayers = sorted(gates.keys(), key=lambda s: int(s.lstrip("L")))
    punct_v = [gates[k]["sigmoid_punct_mean"] for k in glayers]
    prose_v = [gates[k]["sigmoid_prose_mean"] for k in glayers]
    dec_v = [gates[k]["sigmoid_decode_mean"] for k in glayers]

    x3 = np.arange(len(glayers)) * 1.48
    w3 = 0.30
    step3 = 0.34
    ax3.bar(x3 - step3, punct_v, width=w3, label="JSON Punctuation", color=PALETTE["Muse-1.5-30B (bf16)"], edgecolor="#222222", linewidth=0.65, zorder=2)
    ax3.bar(x3,         prose_v, width=w3, label="Prose Values",     color="#9AA5B1",                      edgecolor="#222222", linewidth=0.65, zorder=2)
    ax3.bar(x3 + step3, dec_v,   width=w3, label="Decode Token",     color="#D55E00",                      edgecolor="#222222", linewidth=0.65, zorder=2)

    for i, (pv, prv, dv) in enumerate(zip(punct_v, prose_v, dec_v)):
        lift = 100.0 * (pv / prv - 1.0)
        ax3.text(x3[i] - step3, pv  + 0.008, f"{pv:.3f}",  ha="center", va="bottom", fontsize=7.6, color="#3B1D5A", fontweight="bold")
        ax3.text(x3[i],         prv + 0.008, f"{prv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#4A5568", fontweight="medium")
        ax3.text(x3[i] + step3, dv  + 0.008, f"{dv:.3f}",  ha="center", va="bottom", fontsize=7.6, color="#9C3F00", fontweight="medium")
        ax3.text(
            x3[i], max(pv, prv, dv) + 0.044, f"+{lift:.1f}% punct vs. prose",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["Muse-1.5-30B (bf16)"],
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F5F0FA", edgecolor="#C5B0E0", lw=0.75),
        )

    apply_clean_grid(ax3, axis="y", major_step=0.1, minor_step=0.05)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([f"{k}*" for k in glayers], fontsize=9.4)
    ax3.set_xlim(-0.82, x3[-1] + 0.82)
    ax3.set_ylim(0, max(punct_v + dec_v) + 0.13)
    ax3.set_xlabel("Muse-1.5-30B Global NoPE Layer")
    ax3.set_ylabel(r"Mean Sigmoid Output Gate $\sigma(\mathrm{gate\_proj}(h))$")
    ax3.set_title("C. Muse-1.5-30B Sigmoid Output Gate Activations: Punctuation > Prose Across All 6/6 Probed Global Layers")
    ax3.legend(loc="upper right", fontsize=8.8, ncol=3)

    save_fig(fig, "fig5_kv_subspace_geometry")


def main():
    ledger = build_ledger()
    write_markdown_ledger(ledger)
    setup_style()
    plot_fig1_hybrid_taxonomy(ledger)
    plot_fig2_c4_schema_capture(ledger)
    plot_fig3_c2_and_c3(ledger)
    plot_fig4_hijacks_bf16(ledger)
    plot_fig5_kv_geometry(ledger)

    print("=== MASTER LEDGER & FIGURES REBUILT (v6, Zero-Collision Final) ===")
    print("Warnings:", ledger["warnings"] or "0")
    print("Provenance slots:", len(ledger["provenance"]))
    print("Transport models:", list(ledger["transport_n64"].keys()))
    print("C2 Counts:", {k: len(v) for k, v in ledger["c2_by_model"].items()})
    print("C3 Models:", list(ledger["c3_by_model"].keys()))
    print("Saved PNG+PDF figures + master_ledger.{json,md} to:", OUT_DIR)


if __name__ == "__main__":
    main()