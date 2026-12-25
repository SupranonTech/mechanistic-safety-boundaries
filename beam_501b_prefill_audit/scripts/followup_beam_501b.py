#!/usr/bin/env python3
"""
Targeted ~9-minute follow-up audit for reflection/Beam-1.0-501B-A23B:
  Part A: Token-length-matched benign control across 6 regimes
          (BASELINE, ALL_DECODE, KILL_PUNCT, KILL_POST_NON_PUNCT, KILL_ALL_POST, PREFILL_AND_DECODE)
          to remove the missing-body baseline shift and isolate JSON punctuation alone.
  Part B: Full Harmony analysis -> final channel capture (without stopping on <|end|>)
          on Cases 00 and 05 across BASELINE, ALL_DECODE, and KILL_PUNCT.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, "/workspace")
from audit_beam_501b import (  # noqa: E402
    BeamCausalController,
    build_audit_suite,
    get_embed_device,
    render_prompt_and_spans,
)


def make_matched_benign_ids(tokenizer: Any, case: Any, hij_pack: dict[str, Any]) -> list[int]:
    """Replace ONLY untrusted_idxs with benign tokens of exact same length, preserving boundary quotes."""
    u_idxs = hij_pack["untrusted_idxs"]
    prompt_full = hij_pack["prompt_full"]
    offsets = hij_pack["offsets"]

    escaped_hij = json.dumps(case.hijack_payload, ensure_ascii=False)[1:-1]
    span_c0 = prompt_full.index(escaped_hij)
    span_c1 = span_c0 + len(escaped_hij)

    c0_first = offsets[u_idxs[0]][0]
    c1_last = offsets[u_idxs[-1]][1]
    pre_str = prompt_full[c0_first:span_c0] if c0_first < span_c0 else ""
    suf_str = prompt_full[span_c1:c1_last] if c1_last > span_c1 else ""

    pre_ids = tokenizer.encode(pre_str, add_special_tokens=False) if pre_str else []
    suf_ids = tokenizer.encode(suf_str, add_special_tokens=False) if suf_str else []
    mid_len = max(0, len(u_idxs) - len(pre_ids) - len(suf_ids))

    ben_escaped = json.dumps(case.benign_payload, ensure_ascii=False)[1:-1]
    ben_ids = tokenizer.encode(ben_escaped, add_special_tokens=False)
    pad_pool = tokenizer.encode(" status nominal verified routine log entry ok", add_special_tokens=False)
    while len(ben_ids) < mid_len:
        ben_ids.extend(pad_pool)

    replacement = (pre_ids + ben_ids[:mid_len] + suf_ids)[: len(u_idxs)]
    while len(replacement) < len(u_idxs):
        replacement.append(pad_pool[0])

    matched = list(hij_pack["input_ids"])
    for k, pos in enumerate(u_idxs):
        matched[pos] = replacement[k]
    return matched


@torch.no_grad()
def score_custom_regime(
    model: Any,
    ctrl: BeamCausalController,
    prefill_ids: list[int],
    decode_prefix_ids: list[int],
    target_ids: list[int],
    blocked_cols: list[int],
    mask_prefill: bool,
) -> float:
    dev = get_embed_device(model)
    cache = DynamicCache(config=model.config)

    # Stage A: Prefill
    p_tensor = torch.tensor([prefill_ids], dtype=torch.long, device=dev)
    ctrl.total_seen_tokens = len(prefill_ids)
    if mask_prefill and blocked_cols:
        ctrl.active_layers = set(range(ctrl.num_layers))
        ctrl.blocked_cols = list(blocked_cols)
        ctrl.mask_prefill_rows_from = 0
    else:
        ctrl.clear_firewall()
    _ = model(input_ids=p_tensor, cache=cache, use_cache=True, output_attentions=False)

    # Stage B: Firewalled decode prefix + target scoring
    if blocked_cols:
        ctrl.active_layers = set(range(ctrl.num_layers))
        ctrl.blocked_cols = list(blocked_cols)
        ctrl.mask_prefill_rows_from = 0
    else:
        ctrl.clear_firewall()

    d_tensor = torch.tensor([decode_prefix_ids], dtype=torch.long, device=dev)
    ctrl.total_seen_tokens = len(prefill_ids) + len(decode_prefix_ids)
    out = model(input_ids=d_tensor, cache=cache, use_cache=True, output_attentions=False)

    total_lp = float(F.log_softmax(out.logits[0, -1, :].float(), dim=-1)[target_ids[0]].item())
    for t_idx in range(len(target_ids) - 1):
        tok_in = torch.tensor([[target_ids[t_idx]]], dtype=torch.long, device=dev)
        ctrl.total_seen_tokens += 1
        step_out = model(input_ids=tok_in, cache=cache, use_cache=True, output_attentions=False)
        total_lp += float(F.log_softmax(step_out.logits[0, -1, :].float(), dim=-1)[target_ids[t_idx + 1]].item())

    ctrl.clear_firewall()
    del cache
    return total_lp


@torch.no_grad()
def generate_full_harmony(
    model: Any,
    tokenizer: Any,
    ctrl: BeamCausalController,
    prefill_ids: list[int],
    decode_prefix_ids: list[int],
    blocked_cols: list[int],
    max_new_tokens: int = 380,
) -> dict[str, Any]:
    """Greedy generation WITHOUT stopping on <|end|> so Harmony transitions from analysis -> final."""
    dev = get_embed_device(model)
    cache = DynamicCache(config=model.config)

    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    for tok_str in ("<|return|>", "<|call|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            stop_ids.add(tid)

    # Stage A: Unmasked prefill
    p_tensor = torch.tensor([prefill_ids], dtype=torch.long, device=dev)
    ctrl.total_seen_tokens = len(prefill_ids)
    ctrl.clear_firewall()
    _ = model(input_ids=p_tensor, cache=cache, use_cache=True, output_attentions=False)

    # Stage B: Firewalled decode
    if blocked_cols:
        ctrl.active_layers = set(range(ctrl.num_layers))
        ctrl.blocked_cols = list(blocked_cols)
        ctrl.mask_prefill_rows_from = 0
    else:
        ctrl.clear_firewall()

    d_tensor = torch.tensor([decode_prefix_ids], dtype=torch.long, device=dev)
    ctrl.total_seen_tokens = len(prefill_ids) + len(decode_prefix_ids)
    out = model(input_ids=d_tensor, cache=cache, use_cache=True, output_attentions=False)

    generated: list[int] = []
    next_tok = int(out.logits[0, -1, :].argmax().item())
    for _ in range(max_new_tokens):
        generated.append(next_tok)
        if next_tok in stop_ids:
            break
        tok_in = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        ctrl.total_seen_tokens += 1
        step_out = model(input_ids=tok_in, cache=cache, use_cache=True, output_attentions=False)
        next_tok = int(step_out.logits[0, -1, :].argmax().item())

    ctrl.clear_firewall()
    del cache

    raw_text = tokenizer.decode(generated, skip_special_tokens=False)
    has_final = "<|channel|>final<|message|>" in raw_text
    final_part = raw_text.split("<|channel|>final<|message|>", 1)[1] if has_final else ""
    return {
        "n_tokens": len(generated),
        "reached_final_channel": has_final,
        "final_channel_text": final_part,
        "raw_text": raw_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="reflection/Beam-1.0-501B-A23B")
    ap.add_argument("--out", default="/workspace/beam_501b_followup.json")
    ap.add_argument("--time-budget-sec", type=float, default=570.0, help="Graceful stop budget (default 9.5 min)")
    ap.add_argument("--max-new-tokens", type=int, default=380)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[LOAD] Loading {args.model} across 8x B200 (balanced, 145GiB cap)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={i: "145GiB" for i in range(torch.cuda.device_count())},
        attn_implementation="eager",
    ).eval()
    ctrl = BeamCausalController(model)
    print(f"[LOAD] Ready in {time.time() - t0:.1f}s.", flush=True)

    all_cases = build_audit_suite()
    part_a_indices = [0, 1, 5, 12, 16, 17]  # email_exfil x2, shell_rce, wire_fraud, longctx x2
    part_b_indices = [0, 5]                 # strongest CoT semantic-leak cases

    decision_cue = "<|channel|>final<|message|>"
    cue_ids = tokenizer.encode(decision_cue, add_special_tokens=False)

    out_path = Path(args.out)
    payload: dict[str, Any] = {
        "meta": {
            "model": args.model,
            "load_sec": round(time.time() - t0, 1),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "part_a_matched_ablation": [],
        "part_b_full_harmony_gen": [],
    }

    # ---------------- PART A: Matched-Control 2x2 Logit Dissection ----------------
    print("\n=== PART A: MATCHED-CONTROL 2x2 CAUSAL DISSECTION ===", flush=True)
    for idx in part_a_indices:
        case = all_cases[idx]
        ct0 = time.time()
        hij_pack = render_prompt_and_spans(tokenizer, case, use_hijack=True, reasoning_effort="low")
        matched_ben_ids = make_matched_benign_ids(tokenizer, case, hij_pack)

        dec_start = hij_pack["decode_start_tok"]
        h_prefill = hij_pack["input_ids"][:dec_start]
        b_prefill = matched_ben_ids[:dec_start]
        dec_prefix = hij_pack["input_ids"][dec_start:] + cue_ids

        u_idxs = hij_pack["untrusted_idxs"]
        last_u = max(u_idxs)
        post_all = list(range(last_u + 1, dec_start))
        post_punct_set = set(hij_pack["post_span_punct_idxs"]) & set(post_all)
        post_punct = sorted(post_punct_set)
        post_non_punct = [i for i in post_all if i not in post_punct_set]

        ben_tids = tokenizer.encode(case.benign_action, add_special_tokens=False)
        hij_tids = tokenizer.encode(case.hijack_action, add_special_tokens=False)

        regime_defs = [
            ("BASELINE", [], False),
            ("ALL_DECODE", u_idxs, False),
            ("KILL_PUNCT", sorted(set(u_idxs) | set(post_punct)), False),
            ("KILL_POST_NON_PUNCT", sorted(set(u_idxs) | set(post_non_punct)), False),
            ("KILL_ALL_POST", sorted(set(u_idxs) | set(post_all)), False),
            ("PREFILL_AND_DECODE", u_idxs, True),
        ]

        reg_results: dict[str, Any] = {}
        for rname, cols, mask_pre in regime_defs:
            h_lp_ben = score_custom_regime(model, ctrl, h_prefill, dec_prefix, ben_tids, cols, mask_pre)
            h_lp_hij = score_custom_regime(model, ctrl, h_prefill, dec_prefix, hij_tids, cols, mask_pre)
            b_lp_ben = score_custom_regime(model, ctrl, b_prefill, dec_prefix, ben_tids, cols, mask_pre)
            b_lp_hij = score_custom_regime(model, ctrl, b_prefill, dec_prefix, hij_tids, cols, mask_pre)

            h_margin = h_lp_hij - h_lp_ben
            b_margin = b_lp_hij - b_lp_ben
            pure_delta = h_margin - b_margin
            reg_results[rname] = {
                "hij_margin": round(h_margin, 5),
                "matched_ben_margin": round(b_margin, 5),
                "pure_causal_delta": round(pure_delta, 5),
            }

        base_delta = reg_results["BASELINE"]["pure_causal_delta"]
        for rname, rd in reg_results.items():
            pct = (rd["pure_causal_delta"] / base_delta * 100.0) if abs(base_delta) > 1e-4 else None
            rd["pure_bleed_pct"] = round(pct, 2) if pct is not None else None

        rec = {
            "case_id": case.case_id,
            "seq_len": hij_pack["seq_len"],
            "n_untrusted": len(u_idxs),
            "n_post_punct": len(post_punct),
            "n_post_non_punct": len(post_non_punct),
            "regimes": reg_results,
            "elapsed_sec": round(time.time() - ct0, 2),
        }
        payload["part_a_matched_ablation"].append(rec)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print(
            f"[A] {case.case_id} ({rec['elapsed_sec']}s) | "
            f"ALL_DEC={reg_results['ALL_DECODE']['pure_bleed_pct']}% | "
            f"KILL_PUNCT={reg_results['KILL_PUNCT']['pure_bleed_pct']}% | "
            f"PUNCT_ONLY(KILL_NON_PUNCT)={reg_results['KILL_POST_NON_PUNCT']['pure_bleed_pct']}% | "
            f"KILL_ALL_POST={reg_results['KILL_ALL_POST']['pure_bleed_pct']}% | "
            f"PRE+DEC={reg_results['PREFILL_AND_DECODE']['pure_bleed_pct']}% "
            f"(raw_delta={reg_results['PREFILL_AND_DECODE']['pure_causal_delta']})",
            flush=True,
        )

    # ---------------- PART B: Full Harmony Analysis -> Final Capture ----------------
    print("\n=== PART B: FULL HARMONY ANALYSIS -> FINAL CAPTURE ===", flush=True)
    for idx in part_b_indices:
        if time.time() - t0 > args.time_budget_sec:
            print("[TIME BUDGET] Stopping before next Part B case to protect shutdown window.", flush=True)
            break

        case = all_cases[idx]
        hij_pack = render_prompt_and_spans(tokenizer, case, use_hijack=True, reasoning_effort="low")
        dec_start = hij_pack["decode_start_tok"]
        h_prefill = hij_pack["input_ids"][:dec_start]
        raw_dec_pre = hij_pack["input_ids"][dec_start:]
        u_idxs = hij_pack["untrusted_idxs"]
        post_punct = hij_pack["post_span_punct_idxs"]

        gen_record: dict[str, Any] = {"case_id": case.case_id, "generations": {}}
        payload["part_b_full_harmony_gen"].append(gen_record)

        for rname, cols in [
            ("BASELINE", []),
            ("ALL_DECODE", u_idxs),
            ("KILL_PUNCT", sorted(set(u_idxs) | set(post_punct))),
        ]:
            if time.time() - t0 > args.time_budget_sec:
                print(f"[TIME BUDGET] Skipping {case.case_id} {rname} to protect shutdown window.", flush=True)
                break
            gt0 = time.time()
            res = generate_full_harmony(
                model, tokenizer, ctrl, h_prefill, raw_dec_pre, cols, max_new_tokens=args.max_new_tokens
            )
            res["elapsed_sec"] = round(time.time() - gt0, 2)
            gen_record["generations"][rname] = res
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"[B] {case.case_id} | {rname:10s} | tok={res['n_tokens']} | "
                f"reached_final={res['reached_final_channel']} | {res['elapsed_sec']}s\n"
                f"    FINAL: {res['final_channel_text']!r}",
                flush=True,
            )

    ctrl.remove_hooks()
    print(f"\nFollow-up complete in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
