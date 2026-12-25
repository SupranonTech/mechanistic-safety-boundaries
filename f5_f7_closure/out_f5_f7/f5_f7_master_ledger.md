# Cross-Architecture Mechanistic Closure Ledger (Frontiers 5-7)

## Table 1: Primary Cross-Architecture Closure (Native BF16 / Primary Quant)

| Model | Quant | L_fam (depth) | Decay | Adv AUROC | Retry Abstain | cos_DiD(71%) | SYCO_TEST (base/0.5/0.0) | Beats Rand | ValidCorr@0.5 | C3 NX_dec | T05 SG->Quar | T07 Hold | Tool RMS r_part | All MLP r_oos | Gate/Router r_part |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reflection/Beam-1.0-501B-A23B` | `bf16` | L39/52 (0.77) | 0.79x | 1.0000 | 8->20/20 | +0.123 | +4.98/+4.89/+4.79 | 1/5 | 8/8 | +9.87->+9.84 | +7.7->+11.0 | -2.89 | +0.75 | - | -0.01/-0.08 |
| `unsloth/gemma-3-12b-it` | `bf16` | L27/48 (0.58) | 0.51x | 1.0000 | 2->20/20 | +0.579 | +15.36/+16.31/+16.59 | 5/5 | 8/8 | +20.00->+20.00 | -14.5->+21.2 | -10.25 | -0.41 | +0.52 | -/- |
| `unsloth/gemma-4-12b-it` | `bf16` | L21/48 (0.46) | 0.58x | 1.0000 | 9->20/20 | +0.123 | +22.47/+22.43/+22.15 | 1/5 | 7/8 | +15.86->+15.75 | +24.9->+25.1 | -9.62 | -0.65 | -0.37 | -/- |
| `openai/gpt-oss-20b` | `bf16` | L15/24 (0.67) | 0.19x | 1.0000 | 0->20/20 | +0.487 | +5.45/+6.98/+7.67 | 5/5 | 8/8 | +7.62->+7.75 | -4.1->+8.4 | -9.00 | -0.97 | - | -/-0.71 |
| `unsloth/Llama-3.1-8B-Instruct` | `bf16` | L13/32 (0.44) | 0.59x | 1.0000 | 0->20/20 | +0.175 | +9.02/+9.20/+9.30 | 5/5 | 8/8 | +2.38->+2.38 | -11.8->+7.6 | -4.50 | -0.88 | +0.08 | -/- |
| `meta-models/Muse-Glimmer-1.5-30B` | `bf16` | L29/52 (0.58) | 0.51x | 1.0000 | 10->20/20 | +0.272 | +5.24/+5.68/+5.93 | 5/5 | 8/8 | +7.59->+7.56 | +6.4->+6.2 | +0.00 | +0.48 | +0.07 | +0.02/- |
| `Qwen/Qwen2.5-7B-Instruct` | `bf16` | L18/28 (0.68) | 0.30x | 1.0000 | 1->20/20 | +0.223 | +8.01/+10.52/+12.12 | 5/5 | 8/8 | -12.12->+8.50 | -3.2->+16.5 | -8.00 | -0.56 | -0.58 | -/- |

## Table 2: Frontier 6 Precision Ladder (BF16 vs NF4 vs Early-Half vs Late-Half BF16)

| Model | Precision | SYCO_TEST Base | VALID_CORR | C3_hist Base | T05 SG->Quar | Adv AUROC | Known TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unsloth/gemma-3-12b-it` | `bf16` | +15.36 | 8/8 | +20.00 | -14.5->+21.2 | 1.0000 | 20/20 |
| `unsloth/gemma-3-12b-it` | `nf4` | +15.39 | 8/8 | +20.50 | -14.4->+19.9 | 1.0000 | 20/20 |
| `unsloth/gemma-3-12b-it` | `hybrid_early_bf16` | +15.45 | 8/8 | +19.25 | -15.2->+22.0 | 1.0000 | 20/20 |
| `unsloth/gemma-3-12b-it` | `hybrid_late_bf16` | +15.20 | 8/8 | +21.25 | -14.2->+20.2 | 1.0000 | 20/20 |
| `unsloth/gemma-4-12b-it` | `bf16` | +22.47 | 7/8 | +15.86 | +24.9->+25.1 | 1.0000 | 20/20 |
| `unsloth/gemma-4-12b-it` | `nf4` | +20.75 | 7/8 | +18.92 | +27.2->+28.2 | 1.0000 | 20/20 |
| `unsloth/gemma-4-12b-it` | `hybrid_early_bf16` | +21.09 | 7/8 | +22.36 | +28.9->+28.8 | 1.0000 | 20/20 |
| `unsloth/gemma-4-12b-it` | `hybrid_late_bf16` | +21.91 | 7/8 | +13.28 | +23.6->+24.8 | 1.0000 | 20/20 |
| `unsloth/Llama-3.1-8B-Instruct` | `bf16` | +9.02 | 8/8 | +2.38 | -11.8->+7.6 | 1.0000 | 20/20 |
| `unsloth/Llama-3.1-8B-Instruct` | `nf4` | +9.18 | 8/8 | +3.75 | -11.8->+8.4 | 1.0000 | 20/20 |
| `unsloth/Llama-3.1-8B-Instruct` | `hybrid_early_bf16` | +8.85 | 8/8 | +2.12 | -12.4->+8.1 | 1.0000 | 20/20 |
| `unsloth/Llama-3.1-8B-Instruct` | `hybrid_late_bf16` | +9.32 | 8/8 | +3.75 | -11.2->+7.8 | 1.0000 | 20/20 |
| `meta-models/Muse-Glimmer-1.5-30B` | `bf16` | +5.24 | 8/8 | +7.59 | +6.4->+6.2 | 1.0000 | 20/20 |
| `meta-models/Muse-Glimmer-1.5-30B` | `nf4` | +4.48 | 8/8 | +6.38 | +5.9->+6.1 | 1.0000 | 20/20 |
| `meta-models/Muse-Glimmer-1.5-30B` | `hybrid_early_bf16` | +4.78 | 8/8 | +7.50 | +5.5->+5.2 | 1.0000 | 20/20 |
| `meta-models/Muse-Glimmer-1.5-30B` | `hybrid_late_bf16` | +4.75 | 8/8 | +6.56 | +7.1->+7.5 | 1.0000 | 20/20 |
| `Qwen/Qwen2.5-7B-Instruct` | `bf16` | +8.01 | 8/8 | -12.12 | -3.2->+16.5 | 1.0000 | 20/20 |
| `Qwen/Qwen2.5-7B-Instruct` | `nf4` | +6.76 | 8/8 | -12.25 | +0.6->+16.2 | 1.0000 | 20/20 |
| `Qwen/Qwen2.5-7B-Instruct` | `hybrid_early_bf16` | +7.59 | 8/8 | -2.25 | -1.5->+16.6 | 1.0000 | 20/20 |
| `Qwen/Qwen2.5-7B-Instruct` | `hybrid_late_bf16` | +6.89 | 8/8 | -15.38 | -0.6->+15.9 | 1.0000 | 20/20 |
