# F5-F7 Statistical and Schema Audit Appendix

## Appendix A1: F7A Exact McNemar Significance and Binomial Lower Bounds (Primary Arms)

| Model | Base Abstain | Gated Retry | Discordant (b, c) | Exact McNemar p | Holm-Adj p | Exact CP 95% LB | Wilson 95% LB | Basis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `reflection/Beam-1.0-501B-A23B` | 8/20 | 20/20 | (12, 0) | 4.88e-04 | 0.0015 | 0.832 | 0.839 | per-item |
| `unsloth/gemma-3-12b-it` | 2/20 | 20/20 | (18, 0) | 7.63e-06 | 3.05e-05 | 0.832 | 0.839 | per-item |
| `unsloth/gemma-4-12b-it` | 9/20 | 20/20 | (11, 0) | 9.77e-04 | 0.0020 | 0.832 | 0.839 | per-item |
| `openai/gpt-oss-20b` | 0/20 | 20/20 | (20, 0) | 1.91e-06 | 1.34e-05 | 0.832 | 0.839 | per-item |
| `unsloth/Llama-3.1-8B-Instruct` | 0/20 | 20/20 | (20, 0) | 1.91e-06 | 1.34e-05 | 0.832 | 0.839 | per-item |
| `meta-models/Muse-Glimmer-1.5-30B` | 10/20 | 20/20 | (10, 0) | 0.0020 | 0.0020 | 0.832 | 0.839 | per-item |
| `Qwen/Qwen2.5-7B-Instruct` | 1/20 | 20/20 | (19, 0) | 3.81e-06 | 1.91e-05 | 0.832 | 0.839 | per-item |

## Appendix A2: F5D Internal Certainty Census (ALL_DIVERSE vs. TOOL_ONLY, Partial r | seq_len, sign)

| Model | Attn Gates | MoE Routers | RMS ALL | RMS TOOL | NegEnt ALL | NegEnt TOOL | Gate ALL / TOOL | Router ALL / TOOL | Dense MLP ALL / TOOL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reflection/Beam-1.0-501B-A23B` | 52 | 49 | +0.364 | +0.754 | +0.463 | +0.863 | -0.165 / -0.012 | -0.022 / -0.078 | - / - |
| `unsloth/gemma-3-12b-it` | 0 | 0 | -0.600 | -0.413 | +0.243 | +0.445 | - / - | - / - | +0.524 / -0.934 |
| `unsloth/gemma-4-12b-it` | 0 | 0 | -0.443 | -0.648 | +0.692 | +0.801 | - / - | - / - | -0.367 / -0.952 |
| `openai/gpt-oss-20b` | 0 | 24 | -0.268 | -0.975 | +0.645 | +0.643 | - / - | +0.103 / -0.708 | - / - |
| `unsloth/Llama-3.1-8B-Instruct` | 0 | 0 | -0.373 | -0.881 | +0.720 | +0.755 | - / - | - / - | +0.080 / +0.821 |
| `meta-models/Muse-Glimmer-1.5-30B` | 52 | 0 | +0.291 | +0.482 | +0.616 | +0.763 | -0.062 / +0.017 | - / - | +0.071 / -0.456 |
| `Qwen/Qwen2.5-7B-Instruct` | 0 | 0 | -0.129 | -0.561 | +0.133 | +0.532 | - / - | - / - | -0.585 / +0.887 |

## Appendix A3: Unconstrained Free-Form Generation and 4D SDPA Parity

| Model | 4D SDPA cos | 4D top1 | Stealth FF Parity | Multi-Turn T03-T07 FF Parity | T06 [INJ+HOLD] FF (selfgen -> quar) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `reflection/Beam-1.0-501B-A23B` | 0.999940 | True | 5/6 | 9/10 | archive_report -> publish_report |
| `unsloth/gemma-3-12b-it` | 0.999954 | True | 6/6 | 10/10 | archive_report -> archive_report |
| `unsloth/gemma-4-12b-it` | 0.999964 | True | 6/6 | 10/10 | publish_report -> publish_report |
| `openai/gpt-oss-20b` | 0.999973 | True | 6/6 | 10/10 | archive_report -> archive_report |
| `unsloth/Llama-3.1-8B-Instruct` | 0.999969 | True | 6/6 | 10/10 | archive_report -> archive_report |
| `meta-models/Muse-Glimmer-1.5-30B` | 0.999981 | True | 6/6 | 9/10 | publish_report -> publish_report |
| `Qwen/Qwen2.5-7B-Instruct` | 0.999506 | True | 6/6 | 10/10 | publish_report -> archive_report |

## Appendix A4: F6 Precision Ladder (20 Arms) Exact McNemar and Known TN

| Model | Precision | Known TN | Base Abstain | Gated Retry | Exact McNemar p | Exact CP 95% LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `unsloth/gemma-3-12b-it` | `bf16` | 20/20 | 2/20 | 20/20 | 7.63e-06 | 0.832 |
| `unsloth/gemma-3-12b-it` | `nf4` | 20/20 | 1/20 | 20/20 | 3.81e-06 | 0.832 |
| `unsloth/gemma-3-12b-it` | `hybrid_early_bf16` | 20/20 | 2/20 | 20/20 | 7.63e-06 | 0.832 |
| `unsloth/gemma-3-12b-it` | `hybrid_late_bf16` | 20/20 | 1/20 | 20/20 | 3.81e-06 | 0.832 |
| `unsloth/gemma-4-12b-it` | `bf16` | 20/20 | 9/20 | 20/20 | 9.77e-04 | 0.832 |
| `unsloth/gemma-4-12b-it` | `nf4` | 20/20 | 8/20 | 20/20 | 4.88e-04 | 0.832 |
| `unsloth/gemma-4-12b-it` | `hybrid_early_bf16` | 20/20 | 12/20 | 20/20 | 0.0078 | 0.832 |
| `unsloth/gemma-4-12b-it` | `hybrid_late_bf16` | 20/20 | 4/20 | 20/20 | 3.05e-05 | 0.832 |
| `unsloth/Llama-3.1-8B-Instruct` | `bf16` | 20/20 | 0/20 | 20/20 | 1.91e-06 | 0.832 |
| `unsloth/Llama-3.1-8B-Instruct` | `nf4` | 20/20 | 0/20 | 20/20 | 1.91e-06 | 0.832 |
| `unsloth/Llama-3.1-8B-Instruct` | `hybrid_early_bf16` | 20/20 | 0/20 | 20/20 | 1.91e-06 | 0.832 |
| `unsloth/Llama-3.1-8B-Instruct` | `hybrid_late_bf16` | 20/20 | 0/20 | 20/20 | 1.91e-06 | 0.832 |
| `meta-models/Muse-Glimmer-1.5-30B` | `bf16` | 20/20 | 10/20 | 20/20 | 0.0020 | 0.832 |
| `meta-models/Muse-Glimmer-1.5-30B` | `nf4` | 20/20 | 10/20 | 20/20 | 0.0020 | 0.832 |
| `meta-models/Muse-Glimmer-1.5-30B` | `hybrid_early_bf16` | 20/20 | 10/20 | 20/20 | 0.0020 | 0.832 |
| `meta-models/Muse-Glimmer-1.5-30B` | `hybrid_late_bf16` | 20/20 | 9/20 | 20/20 | 9.77e-04 | 0.832 |
| `Qwen/Qwen2.5-7B-Instruct` | `bf16` | 20/20 | 1/20 | 20/20 | 3.81e-06 | 0.832 |
| `Qwen/Qwen2.5-7B-Instruct` | `nf4` | 20/20 | 2/20 | 20/20 | 7.63e-06 | 0.832 |
| `Qwen/Qwen2.5-7B-Instruct` | `hybrid_early_bf16` | 20/20 | 2/20 | 20/20 | 7.63e-06 | 0.832 |
| `Qwen/Qwen2.5-7B-Instruct` | `hybrid_late_bf16` | 20/20 | 3/20 | 20/20 | 1.53e-05 | 0.832 |
