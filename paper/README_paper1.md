# Prefill Register Laundering and the Attention-Firewall Ceiling in Dense and Hybrid Transformers

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/Prefill_Register_Laundering_and_the_Attention_Firewall_Ceiling.pdf)
[![Engineering Report](https://img.shields.io/badge/Engineering%20Report-5--Min%20Read-2e7d32.svg)](REPORT.md)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25520223-blue.svg)](https://doi.org/10.5281/zenodo.25520223)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

Official code, archived JSON captures, consolidated provenance ledger, and figure-reproduction pipeline for:

> **Prefill Register Laundering and the Attention-Firewall Ceiling in Dense and Hybrid Transformers**  
> Hunter Anderer (`hunter.anderer@supranon.com`) — December 2026

## Summary of Findings

We perform a two-phase causal audit across **six open-weight language models (7B–30B)** from **four laboratories** (Meta, Google, Alibaba, and OpenAI) covering dense global attention, 5:1 sliding-global hybrids, a 1:1 sliding-global MoE, and a 3:1 NoPE-global sigmoid-gated hybrid.

1. **Prefill Register Laundering Bypasses Decode-Only Firewalls:** Across every tested architecture, blinding all layers at decode (`ALL_DECODE`) retains **69.3%–90.0%** of benign long-range policy swings, **86.4%–90.8%** of top hijack shifts on `openai/gpt-oss-20b`, and **78.7%** of top attack shifts on `meta-models/Muse-Glimmer-1.5-30B` even when safety post-training prevents hard sign flips (`0/16` flips; `4/4` live `low`-CoT refusals).
2. **The Hybrid Transport Law (`K = V` vs. `K ≠ V`):** Blocking local sliding-window prefill (`DEC+MASK_SLID`) collapses `Gemma-4-12B` (`K=V`, `KV=1`) to **13.1%** retention, forcing a two-stage relay through a mid-stack bridge (`L23* + L29*`). Every `K ≠ V` hybrid sustains direct global encoding - **55.2%** (`Gemma-3-12B`), **55.9%** (`gpt-oss-20b`), and **57.4% post-cap / 99.8% pre-cap** (`Muse-Glimmer-1.5-30B` at `3.72× SW`, `KV=2`, pure NoPE global) with mid/deep global `|cos(K, V)|` sitting at the isotropic orthogonality floor `√(2 / πd)`.
3. **Active Schema Capture (`C4`) & Sigmoid Output Gate Amplification:** Wrapping prose in repetitive JSONL framing actively evacuates prefill working memory onto syntactic delimiters across `K ≠ V` architectures (**56.6%–88.8%** frame-knockout collapse). On `Muse-Glimmer-1.5-30B`, learned sigmoid attention output gates (`σ(gate_proj(h))`) open **+17.3% to +52.0% wider** on JSON punctuation than on prose across all 6/6 probed global layers, driving an **85.9%** mean frame-knockout drop.
4. **The Attention-Firewall Ceiling:** On `Gemma-4-12B`, benign and hijack bridging share the exact same `L29*` heads (`r = 0.72–0.96`). On `Muse-Glimmer-1.5-30B`, sparse top-2 bridge masking (`L35*, L43*`) leaves **99.5%** of the mean attack shift intact and actively **worsens 4/6** top items. Full KV isolation induces turn-boundary syntax collapse (`<channel>thought` loops).
5. **Methodological Controls & Falsifications:** Sealing the post-document footer (`PRE_FOOTER_ALL` vs. `ALL_DECODE`) exposes a **2.9×–42.5×** shortcut confound in deferred two-branch conditional (`C2`) benchmarks, while matched-mask baselines falsify an initial single-token `\n\n` boundary-smuggling hypothesis (`≤ 0.82` logits true leak).

## Key Visuals

![Hybrid Long-Range Transport Taxonomy](paper_artifacts/fig1_hybrid_transport_taxonomy.png)

![Native bf16 Hijack Defense Sweeps Across Three Labs](paper_artifacts/fig4_hijack_firewalls_bf16.png)

### Audited Models

| Model | Lab | Layers | Cadence | `SW` | `K = V` | `KV / d` (Global) | Precision Audited | `ALL_DECODE` Ret. | `C4` Frame Drop | `step3v2` Flips (`M < 0`) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `Llama-3.1-8B-Instruct` | Meta | 32 | Dense | — | No | 8 / 128 | NF4 (Phase 1 pilot) | Pilot (`M = -5.88`) | Delimiter KO | Pilot |
| `Gemma-4-12B-it` | Google | 48 | 5:1 Hybrid | 1024 | Yes | 1 / 512 | Native `bf16` (H100) + NF4 | 88.8% | 20.2% (±25.8%) | 11 / 16 |
| `Gemma-3-12B-it` | Google | 48 | 5:1 Hybrid | 1024 | No | 8 / 256 | NF4 + `bf16` parity | 75.2% | 88.8% (±0.8%) | — |
| `Qwen2.5-7B-Instruct` | Alibaba | 28 | Dense | — | No | 4 / 128 | NF4 + `bf16` parity | Schema-gated | 76.0% (±36.2%) | Cross/Arg split |
| `openai/gpt-oss-20b` | OpenAI | 24 | 1:1 MoE | 128 | No | 8 / 64 | Native `bf16` (H100) | 69.3% | 56.6% (±19.3%) | 10 / 16 (3/3 CoT) |
| `Muse-Glimmer-1.5-30B` | Meta | 52 | 3:1 NoPE+σ | 2048 | No | 2 / 128 | Native `bf16` (B300) | 90.0% (98.8% pre) | 85.9% (±19.7%) | 0 / 16 (4/4 CoT safe) |

## Quick Verification: Rebuild Ledger & All 5 Figures (< 10s, CPU)

```bash
pip install -r requirements.txt
python scripts/build_master_ledger_and_figures.py
```

This regenerates `paper_artifacts/master_ledger.json`, `paper_artifacts/master_ledger.md`, and all five publication figures (`fig1`–`fig5` in PNG and vector PDF) directly from `captures/*.json` with zero manual transcription.

## Citation

```bibtex
@misc{anderer2026prefill,
  title  = {Prefill Register Laundering and the Attention-Firewall Ceiling in Dense and Hybrid Transformers},
  author = {Hunter Anderer},
  year   = {2026},
  month  = {December},
  doi    = {10.5281/zenodo.25520223},
  url    = {https://github.com/SupranonTech/prefill-register-laundering}
}
```
