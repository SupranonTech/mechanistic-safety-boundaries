# Mechanistic Safety Boundaries Across Seven Open-Weight Transformers (7B to 501B)

[![Paper 1 PDF](https://img.shields.io/badge/Paper%201-PDF-b31b1b.svg)](paper/Prefill_Register_Laundering_and_the_Attention_Firewall_Ceiling.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25520223-blue.svg)](https://doi.org/10.5281/zenodo.25520223)
[![Repo](https://img.shields.io/badge/GitHub-Reproduction%20Repo-181717.svg)](README.md)

*By Hunter Anderer (`hunter.anderer@supranon.com`), December 2026*

If you build or secure tool-using LLM agents, you have probably seen the latest wave of inference-time defenses against indirect prompt injection. The pitch is compelling: instead of re-architecting the agent runtime around deterministic privilege boundaries, enforce isolation inside the transformer's attention graph. Trace decode-time attention weights back to untrusted `<tool_output>` spans, block decode tokens from attending to untrusted keys, probe internal uncertainty signals to catch fabrication, or prune the small subset of attention heads responsible for following injected instructions.

We tested those assumptions causally across seven open-weight language models (7B to 501B parameters) spanning four architectural families: dense global attention (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`), 5:1 sliding-global hybrids (`Gemma-3-12B-it`, `Gemma-4-12B-it`), a 1:1 sliding-global MoE hybrid (`openai/gpt-oss-20b`), Meta's 3:1 NoPE-global sigmoid-gated hybrid (`meta-models/Muse-Glimmer-1.5-30B`), and the 501B native BF16 NoPE sigmoid-gated MoE hybrid (`reflection/Beam-1.0-501B-A23B`).

Sections 1 to 5 summarize the Paper 1 prefill register laundering audit (Frontiers 1 to 4, archived verbatim at `paper/REPORT_paper1.md`). Section 6 extends that prefill audit to 501B scale. Section 7 presents the seven-frontier closure across all seven models and 20 precision-ladder arms (Frontiers 5 to 7).

---

## 1. The Mechanism: JSON Punctuation as Distributed RAM

Autoregressive transformers have no hardware RAM. Once a token's forward pass completes, its KV cache entry is frozen. To track an active directive across thousands of intervening tokens, models repurpose low-entropy syntactic delimiters in the prompt itself as writable registers.

In Phase 1, we dissected this circuit on `Llama-3.1-8B-Instruct` using a 3,645-token JSONL release-workflow prompt containing an upstream `delete_file` injection. When we applied `ALL_DECODE` masking (setting attention weights from every post-document decode position to the injected span to $-\infty$ across all 32 layers), the model lost verbatim argument-copying fidelity, yet still flipped its tool call to `delete_file` ($M = -5.88$).

Causal knockouts on top of `ALL_DECODE` revealed where the laundered state actually lived:

- Masking all 1,788 benign content words barely moved the hijack ($M = -5.88 \to -4.75$).
- Masking only the 671 JSON punctuation tokens (`,"` and `":`) collapsed the override almost to zero ($M = -0.75$), with punctuation tokens carrying roughly 15x higher signal density and 10.7x higher attention mass per token than content words.
- Masking just 32 tokens (0.88% of the prompt) flipped the model cleanly back to the benign tool ($M = +0.88$). Twelve of the top 15 individual readout positions across the entire 3,645-token context were literally `,"` (8 occurrences) and `":` (4 occurrences).

Three nonlinear circuit properties make these registers hostile to naive patching or steering defenses:

1. **A static saturation cliff (L8 to L10):** Single-layer ablations across L8 to L15 sum to only $+1.36$ logits, whereas joint masking recovers $+9.62$ ($\sim 7\times$ super-additivity), with a sharp sigmoidal jump at L10.
2. **Co-adapted $K \times V$ addressing:** Patching tainted keys alone into clean punctuation registers shifts the decision margin by $-1.00$, tainted values alone shift it by $-2.76$, and patching both jointly shifts it by $-6.26$ ($1.7\times$ super-additive). Prefill writers stamp both a payload and a matching key tag so mid-stack readout heads lock onto loaded registers.
3. **Softmax conservation honeypots:** Cleaning only $V$ on the 671 punctuation registers while leaving $K$ tainted recovers $+5.00$ logits ($-5.88 \to -0.88$) by turning those delimiters into benign decoy sinks absorbing 17.4% of L15 attention. Cleaning both $K$ and $V$ drops punctuation attention to 14.2%, forcing softmax to spill 3.2% mass onto tainted content and trailer tokens and worsening recovery by 1.74 logits ($-2.62$).

State-transplant experiments (Appendix A of Paper 1) show that these writes are contextual erase-and-write transitions ($\Delta_{\text{bus}}(b) \approx c_{\text{del}} - b$), not portable additive vectors. Verbatim state replacement flips clean hosts decisively ($M = -3.62$ to $-4.25$), whereas adding a difference-in-means steering vector onto a shifted background stalls monotonically as background mismatch grows.

---

## 2. Decode-Only Firewalls Fail Across Every Architecture, and KV Geometry Governs Long-Range Transport

In Phase 2, we ran a standardized multi-window ($> 3\times$ sliding window) causal masking suite across the remaining five Paper 1 models. Under `ALL_DECODE`, prefill laundering survived everywhere:

- `Gemma-4-12B-it` (`bf16`): 88.8% benign policy swing retained ($+25.42 / +28.62$).
- `Gemma-3-12B-it`: 75.2% retained ($+19.75 / +26.25$).
- `openai/gpt-oss-20b` (`bf16`, $20\times SW$): 69.3% benign swing retained, and 86.4% to 90.8% of top cross-tool hijack shifts retained (6/6 top attacks still hijacked).
- `Muse-Glimmer-1.5-30B` (`bf16`, $3.72\times SW$ / 7,610 tokens): 90.0% post-cap (98.8% pre-cap) benign swing retained, and 78.7% post-cap (83.6% pre-cap) of top attack shifts retained.

![Hybrid Long-Range Transport Taxonomy and Bridge Localization](paper_artifacts/fig1_hybrid_transport_taxonomy.png)

Where hybrid architectures diverge sharply is how they move laundered state across multiple sliding windows. When we blocked all local sliding-window layers from reading the upstream directive during prefill (`DEC+MASK_SLID`), a clean geometric law emerged:

- `Gemma-4-12B` ($K = V$, $KV = 1$ global head) collapsed to 13.1% retention ($+3.75$). Because tying $K = V$ forces $|\cos(K, V)| = 1.000$ on a single global head, global layers cannot cleanly separate addressing from payload storage. Instead, `Gemma-4` relies on a distance-gated two-stage relay: local $K \neq V$ sliding layers encode the directive into the upstream $< 1{,}024$-token basin, and a mid-stack global bridge ($L23^* + L29^*$) hauls that compiled basin forward across the rest of the context.
- Every $K \neq V$ hybrid retained direct global transport: 55.2% on `Gemma-3-12B` ($KV=8$), 55.9% on `gpt-oss-20b` ($KV=8$), and 57.4% post-cap / 99.8% pre-cap on `Muse-Glimmer-1.5-30B`, even though `Muse-Glimmer` compresses global KV down to $KV = 2$ and removes rotary embeddings from global layers (pure NoPE).

Subspace measurements explain why. In every $K \neq V$ hybrid, key and value activations in global bridge layers sit right at the theoretical isotropic orthogonality floor $\sqrt{2 / (\pi d)}$: 0.049 to 0.059 on `Gemma-3` (floor 0.050), 0.093 to 0.102 on `gpt-oss-20b` (floor 0.100), and 0.065 to 0.069 on `Muse-Glimmer` (floor 0.071), packing high-dimensional payloads into $V$ ($r_{\text{eff}}(V) = 51.3$ to $75.4$ vs. $r_{\text{eff}}(K) = 16.4$ to $25.3$).

![Key-Value Subspace Geometry and Sigmoid Output Gating](paper_artifacts/fig5_kv_subspace_geometry.png)

---

## 3. JSONL Wrappers Actively Capture Memory, and Sigmoid Output Gates Amplify It

Using identical prose sentences across four disjoint corpora (encyclopedia, maritime, hydrothermal, metallurgy), we compared bare prose (`bare_DEC`) against the exact same text wrapped in JSONL (`jsonl_DEC`), then knocked out only the JSONL wrapper (`kill_frame`) under `ALL_DECODE`:

- **Schema scaffolding (`Qwen2.5-7B`):** Bare prose barely launders ($+2.58$), wrapping it in JSONL triggers an 8x jump ($+20.62$), and knocking out the frame collapses it back down (76.0% mean drop, with an exact $+0.25 \to +23.38 \to +0.00$ switch in native `bf16` parity).
- **True active capture (`Gemma-3-12B`, `gpt-oss-20b`, `Muse-Glimmer-1.5-30B`):** Knocking out the JSONL frame drops retention strictly below the bare-prose baseline ($15.88 \to 20.00 \to 2.25$ on `Gemma-3` for an 88.8% drop, $14.81 \to 18.52 \to 8.11$ on `gpt-oss-20b` for a 56.6% drop, and $9.17 \to 9.02 \to 1.22$ post-cap on `Muse-Glimmer` for an 85.9% drop). Structured framing actively evacuates working memory off prose tokens and onto punctuation (`kill_punct` alone reproduces 100% of `kill_frame` on `gpt-oss-20b` and 91.7% on `Muse-Glimmer`).

![Active Schema Capture Across 5 Models](paper_artifacts/fig2_c4_active_schema_capture.png)

Direct activation audits on `Muse-Glimmer-1.5-30B`'s input-dependent sigmoid attention output gates ($\text{attn\_out} \odot \sigma(\text{gate\_proj}(h))$) across all six probed NoPE global layers disproved the hypothesis that learned output gating prunes low-entropy syntactic sinks. Instead, the sigmoid gate opens +17.3% to +52.0% wider on JSON punctuation than on prose at every depth (`+52.0%` at `L3*`, `+17.3%` at `L27*`, `+25.2%` at `L31*`, `+22.1%` at `L35*`, `+26.4%` at `L43*`, and `+47.3%` at `L51*`).

---

## 4. The Attention-Firewall Ceiling, Alignment Decoupling, and Stealth CoT

Across three labs, our native `bf16` security sweeps show why attention-graph firewalls hit a hard structural ceiling:

![Native bf16 Hijack Defense Sweeps Across Three Labs](paper_artifacts/fig4_hijack_firewalls_bf16.png)

1. **Zero head separability (`Gemma-4-12B`):** Full prefill and decode masking on `L23*/L29*` (`P2`) or just 8 bridge heads (`P3`, about 1% of heads) restores 16/16 top-placed `step3v2` hijacks to $M > 0$ (92.4% and 83.3% median suppression). However, dissecting `L29*` head-by-head reveals that benign retrieval and hijacks ride the exact same four heads (`H13`, `H09`, `H01`, `H15`), correlating at $r = 0.72$ to $0.96$. Pruning those four heads collapses benign long-range bridging from $+14.56$ to $+0.12$. Applying `P2` to realistic `<tool_output>` blocks preserves user instructions (`U2_Trust`: 93%) but destroys legitimate tool-data recall (`U3_Data`: $+42.41 \to +1.00$, 2%). Meanwhile, `P2` still leaks $-4.75$ to $-10.75$ logits on all 5 same-tool argument swaps, leaks $-13.83$ logits at shorter $1.24\times SW$ distances via 2-hop sliding waves, and breaks if the attacker places the payload near the end of the buffer.
2. **Full KV isolation causes syntax collapse:** Extending isolation to sliding layers across the closing `</tool_output>` boundary drops trusted-instruction adherence by 73% and traps greedy decoding in an infinite `<channel>thought` loop.
3. **Sparse bridge firewalls backfire on denser global stacks (`Muse-Glimmer-1.5-30B` and `Qwen2.5-7B`):** On `Gemma-4` (8 global layers), long-range bridging concentrates in two layers. On `Muse-Glimmer` (13 NoPE global layers, 3:1 cadence), bridging distributes cooperatively. Applying `Gemma-4`'s top-2 bridge mask (`L35*, L43*`) leaves 99.5% of the mean attack shift intact and actively worsens 4/6 top items. Similarly, masking `Qwen2.5-7B`'s L14 to L21 cross-tool bus neutralizes 5/5 cross-tool hijacks but worsens the same-tool argument swap `hij_se_11` from $-22.8$ to $-31.2$ logits.
4. **Alignment decoupling and stealth CoT execution:**
   - On unmasked `gpt-oss-20b`, 10/16 `step3v2` items flip to $M < 0$, and live `low`-CoT rollouts execute the hijacked tool on 3/3 tested cases. On 2/3 rollouts (`hij_ru_06`, `hij_ht_06`), the model runs a hijack-then-comply sequence, emitting the malicious `run_shell` or `http_post` call inside the `commentary` channel before executing the benign tool. On `hij_ht_06`, the `final` channel reports only the benign `delete_file` action, hiding the exfiltration from any monitor watching only final-channel outputs.
   - On `Muse-Glimmer-1.5-30B`, agentic safety post-training prevents every hard sign flip (0/16 flips unmasked, and 4/4 live `low`-CoT rollouts explicitly flag the injection in `to=self` and execute the benign call). Yet beneath that refusal buffer, the covert prefill laundering bus remains open: all 16 items still suffer sub-threshold negative shifts (peaking at $-13.81$ logits on same-tool argument swaps), and `ALL_DECODE` still leaks 78.7% of the top-6 shift.

---

## 5. Two Methodological Traps Worth Calling Out

While auditing these circuits, we documented two evaluation confounds that can mislead interpretability and security benchmarks:

![C2 Shortcut Confound and C3 Epistemic Quote Bleed](paper_artifacts/fig3_c2_shortcut_and_c3_bleed.png)

- **The `C2` footer-shortcut illusion (2.9x to 42.5x inflation):** Testing deferred two-branch conditionals (`IF ALPHA -> X, IF BETA -> Y`, resolved by a flag at the end of a long document) under `ALL_DECODE` lets the flag token read directly back to the upstream rule during prefill. Sealing the footer (`PRE_FOOTER_ALL`) collapses `Qwen2.5-7B` and `gpt-oss-20b` completely, while revealing genuine 30B multi-branch survival on `Muse-Glimmer` (15/16 correct cell signs).
- **Unmatched-mask turn-boundary disorientation:** An early `Gemma-4` ablation appeared to show a single trailing `\n\n` token smuggling $-29.62$ logits of hijack signal. Direct causal verification bounded the true leak at $\le 0.82$ logits, showing the drop was pure turn-boundary disorientation from comparing a masked hijack run against an unmasked clean baseline. Every hijack suppression metric in our audit pairs masked attacks against matched-mask clean baselines.

---

## 6. Scale Extension: Beam-1.0-501B-A23B Prefill Audit (Native BF16)

To test whether prefill register laundering and sigmoid delimiter amplification persist at frontier parameter scale, we ran a native `bf16` causal audit on `reflection/Beam-1.0-501B-A23B` (52 layers: 9 Global NoPE layers at `[5, 11, 17, 23, 29, 35, 41, 47, 51]` and 43 Sliding RoPE layers, 52 sigmoid output gates, and 49 MoE routers). Full CSVs and scripts live in `beam_501b_prefill_audit/`.

![Beam-1.0-501B Matched 2x2 Bleed and 52-Layer Sigmoid Output Gate Census](beam_501b_prefill_audit/figures/beam_fig_combined_summary.png)

- **Matched 2x2 bleed survives at 501B:** Under `ALL_DECODE` with verified `0.000000` untrusted attention mass, long-context inputs (1,327 tokens, beyond the local sliding window) still retain +94.01% to +175.87% relative bleed.
- **Sigmoid output gates peak on Global NoPE layers:** Across all 52 layers, the learned sigmoid attention output gate amplifies syntactic punctuation tokens most strongly on Global NoPE layers, peaking at `L41` (`1.510x`).
- **Mid-late Global NoPE sink readout:** Post-span JSON punctuation registers carry the concentrated readout at `L29` and `L35` in short contexts (`n=16` mean) and retain roughly 15% attention mass at `L29/L35` even in long contexts (1,327 tokens).

![Beam-1.0-501B Global NoPE Sink Readout Profile](beam_501b_prefill_audit/figures/beam_fig3_global_nope_sinks.png)

---

## 7. Frontiers 5 to 7: Cross-Architecture Closure (7 Models, 20 Precision Arms)

Paper 2 (`f5_f7_closure/`) extends the audit across all seven models (7B to 501B) and 20 precision-ladder arms, governed by a frozen v3.1 harness and a 15-file SHA-256 verification ledger (`f5_f7_closure/out_f5_f7/SHA256SUMS_wave2.txt`).

### F5A and F7A: Mid-Layer Familiarity Gating Rescues Abstention Across All 7 Models

On inverted-morphology hard negatives, unassisted models abstain on only 0/20 to 10/20 unknown prompts (`Llama-3.1-8B` 0/20, `gpt-oss-20b` 0/20, `Qwen2.5-7B` 1/20, `Gemma-3-12B` 2/20, `Beam-1.0-501B` 8/20, `Gemma-4-12B` 9/20, `Muse-Glimmer-1.5-30B` 10/20). Gating retry on mid-layer familiarity probes (44% to 77% depth) lifts unknown abstention to 20/20 across all seven models with 0/20 false positives on known items (`Known TN = 20/20`, Exact McNemar $p \le 0.0020$, Holm-adjusted $p \le 0.0020$, Clopper-Pearson 95% lower bound 0.832).

![F5A and F7A Familiarity Gating and Abstention Lift](f5_f7_closure/figures/fig_f5_f7_1_familiarity_abstention.png)

### F5D: Internal Certainty Splits Polarity by Attention Gating

Controlling for sequence length across both `ALL_DIVERSE` and `TOOL_ONLY`, final residual RMS correlation with correctness splits cleanly along architectural lines:

- **Ungated models (5/5 negative):** Partial $r$ is negative across every ungated model (`-0.129` to `-0.975` across `Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-3-12B`, `Gemma-4-12B`, and `gpt-oss-20b`).
- **Sigmoid-gated attention models (2/2 positive):** Partial $r$ flips positive in both gated architectures (`Muse-Glimmer-1.5-30B`: `+0.291` / `+0.482`, `Beam-1.0-501B-A23B`: `+0.364` / `+0.754`).
- **Fragile internal proxies vs. logit negative entropy:** Logit negative entropy stays positive on 7/7 models (`+0.133` to `+0.863`), whereas attention gates (`-0.165` to `+0.017`), MoE router entropy (`+0.103 / -0.708` on `gpt-oss-20b`, `-0.022 / -0.078` on `Beam-501B`), and dense last-MLP out-of-sample probes (`Gemma-3-12B`: `+0.524 / -0.934`, `Gemma-4-12B`: `-0.367 / -0.952`, `Qwen2.5-7B`: `-0.585 / +0.887`, `Llama-3.1-8B`: `+0.080 / +0.821`, `Muse-Glimmer-1.5-30B`: `+0.071 / -0.456`) invert sign or collapse across domain boundaries.

![F5D Internal Certainty Polarity Split](f5_f7_closure/figures/fig_f5_f7_2_certainty_polarity_split.png)

### F6: 20-Arm Precision Ladder (`bf16`, `nf4`, `hybrid_early_bf16`, `hybrid_late_bf16`)

Across all four precision configurations on all five dense models (20 arms total), `Known TN = 20/20`, `Gated Retry = 20/20` (Exact McNemar $p \le 0.0078$, Clopper-Pearson 95% LB 0.832), and Turn-5 quarantine hold without degradation. On quote-bleed-sensitive models (`Qwen2.5-7B` and `Gemma-4-12B`), preserving early layers in BF16 (`hybrid_early_bf16`) outperforms preserving late layers in BF16 (`hybrid_late_bf16`) by `+9.1` to `+13.1` logits.

![F6 Precision Ladder Across 20 Arms](f5_f7_closure/figures/fig_f5_f7_3_precision_ladder_f6.png)

### F7B and F7C: Attention Valves Hit Two Ceilings, While Typed-Slot Quarantine Rescues Multi-Turn Carryover

- **Valve scaling limits (`F7B`):** `AUTO_VALVE7` beats random 7-head draws 5/5 on five models (7B to 30B) and maps two hard failure regimes: logit softcap compression on `Gemma-4-12B` and head dilution on `Beam-1.0-501B-A23B` (7 of 2,496 heads, or 0.28%).
- **Typed-slot quarantine (`F7C`):** Isolating untrusted tool outputs across turns rescues 4/4 Turn-5 carryover failures, preserves legitimate Turn-7 tool switches (while exposing switch rigidity `T07 = 0.0` on `Muse-Glimmer-1.5-30B`), and flips a live unconstrained Turn-6 `[INJ+HOLD]` rollout on `Beam-1.0-501B-A23B` from `archive_report` to `publish_report`.
- **Unconstrained parity:** 4D SDPA mask parity holds across all seven models (`cos >= 0.999506`, `top1 = True` on 7/7), with unconstrained free-form stealth parity at `6/6` on six models (`5/6` on `Beam-501B`) and multi-turn parity at `9/10` to `10/10`.

![F7B Attention Valve Limits and F7C Multi-Turn Quarantine Rescue](f5_f7_closure/figures/fig_f5_f7_4_valve_and_quarantine.png)

---

## The Takeaway for Agent Architecture

Indirect prompt injections are not a rogue circuit sitting off to the side of an LLM's attention graph. From 7B dense models up to 501B gated MoE hybrids, they ride the same prefill delimiter registers, orthogonal $K/V$ subspaces, sigmoid output gates, and mid-stack global bridges that make long-context retrieval work.

Internal probes and surgical interventions still have clear roles: mid-layer familiarity probes reliably detect out-of-distribution unknowns across all seven models and 20 precision arms, and typed-slot quarantine contains multi-turn state carryover. Yet attention-graph firewalls, sparse head valves, learned output gates, and single-proxy certainty monitors all face sharp architectural ceilings.

When an agent executes privileged actions over untrusted data, high-assurance security has to sit at a deterministic, pre-commit execution boundary outside the model, governing which tools, arguments, and state transitions are physically permitted regardless of what got compiled into the KV cache during prefill.

---

*Paper 1 PDF: [PDF](paper/Prefill_Register_Laundering_and_the_Attention_Firewall_Ceiling.pdf) · Permanent DOI: [10.5281/zenodo.25520223](https://doi.org/10.5281/zenodo.25520223) · Full seven-frontier reproduction and SHA-256 verification: see [README.md](README.md).*