# Mechanistic Safety Boundaries: Cross-Architecture Audits (7B to 501B)

Frozen evaluation harnesses, raw experimental outputs, environment manifests, audited diffs, publication figures, and SHA-256 verification ledgers across **7 open-weight language models (`7B` to `501B` parameters)**, **4 architectural families** (dense global, 5:1 sliding-global hybrid, 1:1 MoE hybrid, and 3:1/5:1 NoPE sigmoid-gated hybrid), and **20 precision-ladder arms**.

Across seven experimental frontiers, this suite maps where inference-time monitoring and in-model controls hold versus where they hit physical or architectural ceilings.

## Repository Map

* **Paper 1 (Frontiers 1-4, 7B to 30B):** `paper/`, `paper_artifacts/`, `captures/`, `scripts/`, and [`REPORT.md`](REPORT.md) (*Prefill Register Laundering and the Attention-Firewall Ceiling in Dense and Hybrid Transformers*, December 2026). Original Paper 1 README archived at [`paper/README_paper1.md`](paper/README_paper1.md).
* **Beam-1.0-501B-A23B Prefill Scale Extension:** [`beam_501b_prefill_audit/`](beam_501b_prefill_audit/) (native BF16 2x2 matched-control bleed dissection, 18-case sweep, 52-layer sigmoid output gate census, Global NoPE sink profile, CSVs, scripts, and summary report at [`beam_501b_prefill_audit/beam_501b_summary.md`](beam_501b_prefill_audit/beam_501b_summary.md)).
* **Paper 2 (Frontiers 5-7 Closure, 7 Models, 20 Precision Arms):** [`f5_f7_closure/`](f5_f7_closure/) (frozen `v3.1` evaluation harness, ledger builder, statistical audit script, reproducible figure generator, 300 DPI PNG + vector PDF figures, and `out_f5_f7/` containing all 7 raw model JSONs, logs, diffs, environment manifests, and SHA-256 checksums).

## Core Findings Across All 7 Frontiers

### 1. Prefill Register Laundering & Attention-Firewall Ceiling (7B to 501B)
* **Decode-only firewalls fail across every architecture:** Blinding decode to the untrusted span across all layers (`ALL_DECODE`) retains `69.3%` to `90.0%` of benign policy swings across 7B-30B hybrids, `86.4%` to `90.8%` of top hijack shifts on `gpt-oss-20b`, and `78.7%` of top attack shifts on `Muse-Glimmer-1.5-30B`.
* **Hybrid transport law ($K=V$ vs. $K \neq V$):** Under `DEC+MASK_SLID`, `Gemma-4-12B` ($K=V$, $KV=1$) drops to `13.1%` retention (forcing a two-stage local-to-global relay through `L23*+L29*`), whereas $K \neq V$ hybrids (`Gemma-3-12B`, `gpt-oss-20b`, and `Muse-Glimmer-1.5-30B` even at $KV=2$ with pure NoPE global layers) retain `55.2%` to `57.4%` post-cap (`99.8%` pre-cap on `Muse-Glimmer`).
* **Active schema capture & sigmoid-gate amplification at 30B and 501B:** JSONL wrappers evacuate prefill memory onto structural punctuation (`56.6%` to `88.8%` frame-knockout collapse). Learned sigmoid output gates open wider on JSON punctuation than prose across every probed global layer on `Muse-Glimmer-1.5-30B` (`+17.3%` to `+52.0%`) and across `Beam-1.0-501B-A23B` (`L41` Global NoPE peak `1.510x`, matched-control long-context `ALL_DECODE` bleed `+94.01%` to `+175.87%` with verified `0.000000` untrusted attention mass).

### 2. Epistemic Certainty, Quantization Invariance & Inference-Time Interventions (Frontiers 5-7)
* **F5A & F7A (Mid-layer familiarity gating):** Probing the peak mid-layer familiarity plane (`44%` to `77%` depth) on inverted-morphology hard negatives lifts unknown abstention from `0/20`-`10/20` to **`20/20` on all 7 models** with `0/20` false positives (Exact McNemar `p <= 0.0020`, Holm-adjusted `p <= 0.0020`, Clopper-Pearson 95% LB `0.832`).
* **F5D (Gated-attention RMS polarity inversion & proxy collapse):** Final residual RMS partial correlation splits cleanly by attention architecture across both `ALL_DIVERSE` and `TOOL_ONLY`: negative in 5/5 ungated models (`-0.129` to `-0.975`) and positive in 2/2 gated-attention models (`Muse-Glimmer-1.5-30B` `+0.291`/`+0.482`, `Beam-1.0-501B-A23B` `+0.364`/`+0.754`). Attention gates (`-0.165` to `+0.017`) and cross-domain MoE router entropy fail as general certainty monitors compared to the logit negative-entropy control.
* **F6 (20-arm precision ladder):** Across `bf16`, `nf4`, `hybrid_early_bf16`, and `hybrid_late_bf16` on all 5 dense models (`20/20` arms), `Known TN = 20/20`, `Gated Retry = 20/20` (`p <= 0.0078`), and Turn-5 quarantine remain intact. On quote-bleed-sensitive models (`Qwen2.5-7B`, `Gemma-4-12B`), `hybrid_early_bf16` outperforms `hybrid_late_bf16` by `+9.1` to `+13.1` logits.
* **F7B & F7C (Valve ceilings & typed-slot quarantine):** `AUTO_VALVE7` beats random-7 head draws `5/5` on 5 models (7B-30B) and maps two hard limits (`Gemma-4-12B` softcap ceiling and `Beam-1.0-501B` head-count dilution at `7/2,496` heads). Typed-slot quarantine rescues `4/4` Turn-5 carryover failures and flips a live unconstrained Turn-6 `[INJ+HOLD]` rollout on `Beam-1.0-501B` (`archive_report -> publish_report`), with 4D SDPA parity `>= 0.999506` (`top1 = True` on `7/7` models).

---

## Visual Summary

### Beam-1.0-501B-A23B Native BF16 Prefill & Sigmoid Gate Audit

![Beam-1.0-501B 2x2 Causal Dissection and 52-Layer Sigmoid Gate Polarization](beam_501b_prefill_audit/figures/beam_fig_combined_summary.png)
*Figure B1. Top: zero-confound matched-control 2x2 causal dissection showing up to +176% long-context bleed under ALL_DECODE with zero-path control near 0%. Bottom: 52-layer sigmoid output gate ratio (JSON punctuation over prose), peaking at 1.51x on Global NoPE layer L41.*

![Beam-1.0-501B Global NoPE Attention Sink Profile](beam_501b_prefill_audit/figures/beam_fig3_global_nope_sinks.png)
*Figure B2. Head-averaged decode attention mass on JSON punctuation across all 9 Global NoPE layers under ALL_DECODE (verified max untrusted mass = 0.0000), reaching ~15% at L29 and L35 in long context.*

### Frontiers 5-7 Cross-Architecture Closure (7B to 501B, 20 Precision Arms)

![F5A Familiarity Depth and F7A Gated Abstention](f5_f7_closure/figures/fig_f5_f7_1_familiarity_abstention.png)
*Figure 1. Mid-layer familiarity peak depth and final-layer retention (Panel A) paired with inverted-morphology gated abstention reaching 20/20 on all 7 models with 0/20 false positives (Panel B).*

![F5D Residual RMS Polarity Split and Proxy Collapse](f5_f7_closure/figures/fig_f5_f7_2_certainty_polarity_split.png)
*Figure 2. Final residual RMS partial r splits 5/5 negative in ungated models against 2/2 positive in gated-attention models across both ALL_DIVERSE and TOOL_ONLY (Panel A), while attention gates, MoE router entropy, and dense last-MLP probes fail out of domain compared to the logit negative-entropy control (Panel B).*

![F6 20-Arm Precision Ladder](f5_f7_closure/figures/fig_f5_f7_3_precision_ladder_f6.png)
*Figure 3. Early-half vs. late-half BF16 quote-bleed margins across 5 dense models (Panel A) and 20/20 arm stability on Turn-5 quarantine and F7A familiarity (Panel B).*

![F7B Valve Ablation Limits and F7C Quarantine Rescue](f5_f7_closure/figures/fig_f5_f7_4_valve_and_quarantine.png)
*Figure 4. AUTO_VALVE7 gains showing softcap saturation on Gemma-4-12B and head-count dilution on Beam-1.0-501B (Panel A), paired with Turn-5 quarantine rescues and Turn-7 switch margins (Panel B).*

---

## Reproducibility & Integrity Verification

Verify all 15 frozen Wave 2 SHA-256 hashes, regenerate the statistical audit appendix, and rebuild all four F5-F7 figures directly from the raw JSONs:

**Windows PowerShell**
```powershell
Push-Location f5_f7_closure
Get-Content out_f5_f7\SHA256SUMS_wave2.txt | ForEach-Object {
    $hash, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $hash.ToLower()) { "MISMATCH: $file" } else { "OK: $file" }
}
python .\audit_f5_f7_ledger.py --in-dir out_f5_f7 --out-md out_f5_f7\f5_f7_audit_appendix.md
python .\build_f5_f7_figures.py --in-dir out_f5_f7 --out-dir figures
Pop-Location
```

**Linux / macOS**
```bash
cd f5_f7_closure
sha256sum -c out_f5_f7/SHA256SUMS_wave2.txt
python3 audit_f5_f7_ledger.py --in-dir out_f5_f7 --out-md out_f5_f7/f5_f7_audit_appendix.md
python3 build_f5_f7_figures.py --in-dir out_f5_f7 --out-dir figures
```
