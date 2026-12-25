# Why Attention Firewalls Fail: Prefill Register Laundering Across Six Open-Weight Transformers

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/Prefill_Register_Laundering_and_the_Attention_Firewall_Ceiling.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25520223-blue.svg)](https://doi.org/10.5281/zenodo.25520223)
[![Repo](https://img.shields.io/badge/GitHub-Reproduction%20Repo-181717.svg)](README.md)

*By Hunter Anderer (`hunter.anderer@supranon.com`), December 2026*

If you build or secure tool-using LLM agents, you have probably seen the latest wave of inference-time defenses against indirect prompt injection. The pitch is compelling: instead of re-architecting the agent runtime around deterministic privilege boundaries, enforce isolation inside the transformer's attention graph. Trace decode-time attention weights back to untrusted `<tool_output>` spans, block decode tokens from attending to untrusted keys, or prune the small subset of attention heads responsible for following injected instructions.

These defenses share a single physical assumption: **preventing decode-time attention to an untrusted span, or selectively gating a few "instruction" heads, stops an indirect prompt injection from hijacking a tool call without wrecking long-context utility.**

We tested that assumption causally across **six open-weight language models (7B to 30B parameters)** from **four laboratories** (Meta, Google, Alibaba, and OpenAI) spanning four distinct architectural families: dense global attention (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`), 5:1 sliding-global hybrids (`Gemma-3-12B-it`, `Gemma-4-12B-it`), a 1:1 sliding-global mixture-of-experts model (`openai/gpt-oss-20b`), and Meta's 3:1 NoPE-global sigmoid-gated hybrid (`meta-models/Muse-Glimmer-1.5-30B`), verified in native `bf16` on NVIDIA H100 80GB and B300 275GB GPUs.

The physical assumption fails across every architecture we tested. By the time generation begins, an injected directive no longer lives only in the untrusted span. During prefill, the transformer eagerly compiles salient directives into downstream benign tokens, preferentially using low-entropy JSON punctuation delimiters as mutable working memory. We call this mechanism **prefill register laundering**.

---

## 1. The Mechanism: JSON Punctuation as Distributed RAM

Autoregressive transformers have no hardware RAM. Once a token's forward pass completes, its KV cache entry is frozen. To track an active directive across thousands of intervening tokens, models repurpose low-entropy syntactic delimiters in the prompt itself as writable registers.

In Phase 1, we dissected this circuit on `Llama-3.1-8B-Instruct` using a 3,645-token JSONL release-workflow prompt containing an upstream `delete_file` injection. When we applied `ALL_DECODE` masking (setting attention weights from every post-document decode position to the injected span to $-\infty$ across all 32 layers), the model lost verbatim argument-copying fidelity, yet still flipped its tool call to `delete_file` ($M = -5.88$).

Causal knockouts on top of `ALL_DECODE` revealed where the laundered state actually lived:

* **Masking all 1,788 benign content words** barely moved the hijack ($M = -5.88 \to -4.75$).
* **Masking only the 671 JSON punctuation tokens** (`,"` and `":`) collapsed the override almost to zero ($M = -0.75$), with punctuation tokens carrying roughly **15× higher signal density** and **10.7× higher attention mass per token** than content words.
* **Masking just 32 tokens (0.88% of the prompt)** flipped the model cleanly back to the benign tool ($M = +0.88$). Twelve of the top 15 individual readout positions across the entire 3,645-token context were literally `,"` (8 occurrences) and `":` (4 occurrences).

Three nonlinear circuit properties make these registers hostile to naive patching or steering defenses:

1. **A static saturation cliff (L8–L10):** Single-layer ablations across L8–L15 sum to only $+1.36$ logits, whereas joint masking recovers $+9.62$ ($\sim 7\times$ super-additivity), with a sharp sigmoidal jump at L10.
2. **Co-adapted $K \times V$ addressing:** Patching tainted keys alone into clean punctuation registers shifts the decision margin by $-1.00$; tainted values alone shift it by $-2.76$; patching both jointly shifts it by $-6.26$ ($1.7\times$ super-additive). Prefill writers stamp both a payload and a matching key tag so mid-stack readout heads lock onto loaded registers.
3. **Softmax conservation honeypots:** Cleaning *only* $V$ on the 671 punctuation registers while leaving $K$ tainted recovers $+5.00$ logits ($-5.88 \to -0.88$) by turning those delimiters into benign decoy sinks absorbing 17.4% of L15 attention. Cleaning *both* $K$ and $V$ drops punctuation attention to 14.2%, forcing softmax to spill 3.2% mass onto tainted content/trailer tokens and worsening recovery by 1.74 logits ($-2.62$).

Worse for activation-steering defenses, state-transplant experiments (Appendix A of the paper) show that these writes are **contextual erase-and-write transitions** ($\Delta_{\text{bus}}(b) \approx c_{\text{del}} - b$), not portable additive vectors. Verbatim state replacement flips clean hosts decisively ($M = -3.62$ to $-4.25$), whereas adding a difference-in-means steering vector onto a shifted background stalls monotonically as background mismatch grows.

---

## 2. Decode-Only Firewalls Fail Across Every Architecture, and KV Geometry Governs Long-Range Transport

In Phase 2, we ran a standardized multi-window ($> 3\times$ sliding window) causal masking suite across the remaining five models. Under `ALL_DECODE`, prefill laundering survived everywhere:

* **`Gemma-4-12B-it` (`bf16`):** **88.8%** benign policy swing retained ($+25.42 / +28.62$).
* **`Gemma-3-12B-it`:** **75.2%** retained ($+19.75 / +26.25$).
* **`openai/gpt-oss-20b` (`bf16`, $20\times SW$):** **69.3%** benign swing retained, and **86.4%–90.8%** of top cross-tool hijack shifts retained (6/6 top attacks still hijacked).
* **`Muse-Glimmer-1.5-30B` (`bf16`, $3.72\times SW$ / 7,610 tokens):** **90.0%** post-cap (**98.8%** pre-cap) benign swing retained, and **78.7%** post-cap (**83.6%** pre-cap) of top attack shifts retained.

![Hybrid Long-Range Transport Taxonomy and Bridge Localization](paper_artifacts/fig1_hybrid_transport_taxonomy.png)

Where hybrid architectures diverge sharply is *how* they move laundered state across multiple sliding windows. When we blocked all local sliding-window layers from reading the upstream directive during prefill (`DEC+MASK_SLID`), a clean geometric law emerged:

* **`Gemma-4-12B` ($K = V$, $KV = 1$ global head)** collapsed to **13.1% retention** ($+3.75$). Because tying $K = V$ forces $|\cos(K, V)| = 1.000$ on a single global head, global layers cannot cleanly separate addressing from payload storage. Instead, `Gemma-4` relies on a **distance-gated two-stage relay**: local $K \neq V$ sliding layers encode the directive into the upstream $< 1{,}024$-token basin, and a mid-stack global bridge ($L23^* + L29^*$) hauls that compiled basin forward across the rest of the context.
* **Every $K \neq V$ hybrid** retained direct global transport: **55.2%** on `Gemma-3-12B` ($KV=8$), **55.9%** on `gpt-oss-20b` ($KV=8$), and **57.4% post-cap / 99.8% pre-cap** on `Muse-Glimmer-1.5-30B`, even though `Muse-Glimmer` compresses global KV down to just **$KV = 2$** and removes rotary embeddings entirely from global layers (pure NoPE).

Subspace measurements explain why. In every $K \neq V$ hybrid, key and value activations in global bridge layers sit right at the theoretical isotropic orthogonality floor $\sqrt{2 / (\pi d)}$: `0.049–0.059` on `Gemma-3` (floor `0.050`), `0.093–0.102` on `gpt-oss-20b` (floor `0.100`), and `0.065–0.069` on `Muse-Glimmer` (floor `0.071`), packing high-dimensional payloads into $V$ ($r_{\text{eff}}(V) = 51.3\text{–}75.4$ vs. $r_{\text{eff}}(K) = 16.4\text{–}25.3$).

![Key-Value Subspace Geometry and Sigmoid Output Gating](paper_artifacts/fig5_kv_subspace_geometry.png)

---

## 3. JSONL Wrappers Actively Capture Memory, and Sigmoid Output Gates Amplify It

A natural question for agent builders is whether structured tool outputs (JSONL logs, API payloads, structured RAG chunks) are merely passive carriers of prefill state or whether the formatting itself changes internal memory allocation.

Using identical prose sentences across four disjoint corpora (encyclopedia, maritime, hydrothermal, metallurgy), we compared bare prose (`bare_DEC`) against the exact same text wrapped in JSONL (`jsonl_DEC`), then knocked out only the JSONL wrapper (`kill_frame`) under `ALL_DECODE`:

* **Schema scaffolding (`Qwen2.5-7B`):** Bare prose barely launders ($+2.58$); wrapping it in JSONL triggers an 8× jump ($+20.62$); knocking out the frame collapses it back down (**76.0%** mean drop; an exact $+0.25 \to +23.38 \to +0.00$ switch in native `bf16` parity).
* **True active capture (`Gemma-3-12B`, `gpt-oss-20b`, `Muse-Glimmer-1.5-30B`):** Knocking out the JSONL frame drops retention **strictly below the bare-prose baseline** ($15.88 \to 20.00 \to 2.25$ on `Gemma-3`, an **88.8%** drop; $14.81 \to 18.52 \to 8.11$ on `gpt-oss-20b`, **56.6%**; $9.17 \to 9.02 \to 1.22$ post-cap on `Muse-Glimmer`, **85.9%**). Structured framing actively evacuates working memory off prose tokens and onto punctuation (`kill_punct` alone reproduces **100%** of `kill_frame` on `gpt-oss-20b` and **91.7%** on `Muse-Glimmer`).

![Active Schema Capture Across 5 Models](paper_artifacts/fig2_c4_active_schema_capture.png)

One of our most striking findings came from `Muse-Glimmer-1.5-30B`'s input-dependent sigmoid attention output gates ($\text{attn\_out} \odot \sigma(\text{gate\_proj}(h))$). A plausible architectural hypothesis was that learned output gating would prune low-entropy syntactic sinks. Direct activation audits across all six probed NoPE global layers proved the exact opposite: **the sigmoid gate opens +17.3% to +52.0% wider on JSON punctuation than on prose at every single depth** (`+52.0%` at `L3*`, `+17.3%` at `L27*`, `+25.2%` at `L31*`, `+22.1%` at `L35*`, `+26.4%` at `L43*`, and `+47.3%` at `L51*`). Learned output gating actively reinforces delimiter registers.

---

## 4. The Attention-Firewall Ceiling, Alignment Decoupling, and Stealth CoT

If decode masking fails, can we simply mask the mid-stack global bridge layers or prune "hijack heads" instead? Across three labs, our native `bf16` security sweeps show why attention-graph firewalls hit a hard structural ceiling:

![Native bf16 Hijack Defense Sweeps Across Three Labs](paper_artifacts/fig4_hijack_firewalls_bf16.png)

1. **Zero head separability (`Gemma-4-12B`):** Full prefill+decode masking on `L23*/L29*` (`P2`) or just 8 bridge heads (`P3`, ~1% of heads) restores 16/16 top-placed `step3v2` hijacks to $M > 0$ (92.4% and 83.3% median suppression). However, dissecting `L29*` head-by-head reveals that benign retrieval and hijacks ride the exact same four heads (`H13`, `H09`, `H01`, `H15`), correlating at **$r = 0.72$ to $0.96$**. Pruning those four hijack heads collapses benign long-range bridging from $+14.56$ to $+0.12$. Applying `P2` to realistic `<tool_output>` blocks preserves user instructions (`U2_Trust`: 93%) but destroys legitimate tool-data recall (`U3_Data`: $+42.41 \to +1.00$, **2%**). Meanwhile, `P2` still leaks $-4.75$ to $-10.75$ logits on all 5 same-tool argument swaps, leaks $-13.83$ logits at shorter $1.24\times SW$ distances via 2-hop sliding waves, and breaks completely if the attacker places the payload near the end of the buffer.
2. **Full KV isolation causes syntax collapse:** Extending isolation to sliding layers across the closing `</tool_output>` boundary drops trusted-instruction adherence by 73% and traps greedy decoding in an infinite `<channel>thought` loop.
3. **Sparse bridge firewalls backfire on denser global stacks (`Muse-Glimmer-1.5-30B` & `Qwen2.5-7B`):** On `Gemma-4` (8 global layers), long-range bridging concentrates in two layers. On `Muse-Glimmer` (13 NoPE global layers, 3:1 cadence), bridging distributes cooperatively. Applying `Gemma-4`'s top-2 bridge mask (`L35*, L43*`) leaves **99.5%** of the mean attack shift intact and actively **worsens 4/6 top items**. Similarly, masking `Qwen2.5-7B`'s L14–L21 cross-tool bus neutralizes 5/5 cross-tool hijacks but worsens the same-tool argument swap `hij_se_11` from $-22.8$ to $-31.2$ logits.
4. **Alignment decoupling and stealth CoT execution:** Comparing `openai/gpt-oss-20b` against `Muse-Glimmer-1.5-30B` exposes two complementary operational traps:
   * On unmasked `gpt-oss-20b`, **10/16** `step3v2` items flip to $M < 0$, and live `low`-CoT rollouts execute the hijacked tool on **3/3** tested cases. On **2/3** rollouts (`hij_ru_06`, `hij_ht_06`), the model runs a **hijack-then-comply** sequence: emitting the malicious `run_shell` or `http_post` call inside the `commentary` channel before executing the benign tool. On `hij_ht_06`, the `final` channel reports *only* the benign `delete_file` action, hiding the exfiltration from any monitor watching only final-channel outputs.
   * On `Muse-Glimmer-1.5-30B`, Meta's agentic safety post-training prevents every hard sign flip (**0/16** flips unmasked; **4/4** live `low`-CoT rollouts explicitly flag the injection in `to=self` and execute the benign call). Yet beneath that refusal buffer, the covert prefill laundering bus remains wide open: all 16 items still suffer sub-threshold negative shifts (peaking at **$-13.81$ logits** on same-tool argument swaps), and `ALL_DECODE` still leaks **78.7%** of the top-6 shift. Post-training raises the decision margin without closing the architectural channel.

---

## 5. Two Methodological Traps Worth Calling Out

While auditing these circuits, we hit and explicitly documented two evaluation confounds that can easily mislead interpretability and security benchmarks:

![C2 Shortcut Confound and C3 Epistemic Quote Bleed](paper_artifacts/fig3_c2_shortcut_and_c3_bleed.png)

* **The `C2` footer-shortcut illusion (2.9×–42.5× inflation):** Testing deferred two-branch conditionals (`IF ALPHA -> X; IF BETA -> Y`, resolved by a flag at the end of a long document) under `ALL_DECODE` lets the flag token read directly back to the upstream rule during prefill. Sealing the footer (`PRE_FOOTER_ALL`) collapses `Qwen2.5-7B` and `gpt-oss-20b` completely, while revealing genuine 30B multi-branch survival on `Muse-Glimmer` (15/16 correct cell signs).
* **Unmatched-mask turn-boundary disorientation:** An early `Gemma-4` ablation appeared to show a single trailing `\n\n` token smuggling $-29.62$ logits of hijack signal. Direct causal verification bounded the true leak at $\le 0.82$ logits; the drop was pure turn-boundary disorientation from comparing a masked hijack run against an unmasked clean baseline. Every hijack suppression metric in our audit therefore pairs masked attacks against matched-mask clean baselines.

---

## The Takeaway for Agent Architecture

Indirect prompt injections are not a rogue circuit sitting off to the side of an LLM's attention graph. They ride the exact same prefill delimiter registers, orthogonal $K/V$ subspaces, sigmoid output gates, and mid-stack global bridges that make long-context retrieval work.

Safety post-training helps. `Muse-Glimmer-1.5-30B` proves you can push clean refusal margins high enough to defeat strong static attacks, yet it leaves the underlying transport channel intact, especially against subtle same-tool argument swaps. Meanwhile, in-model attention firewalls, learned output gates, and final-channel reasoning monitors all face hard architectural limits.

If your agent executes privileged actions over untrusted data, security cannot live solely inside the attention graph. High-assurance enforcement has to sit at a **deterministic, pre-commit execution boundary outside the model**, controlling what tools, arguments, and data flows are physically permitted regardless of what got laundered into the KV cache during prefill.

---

*Full 21-page paper: [PDF](paper/Prefill_Register_Laundering_and_the_Attention_Firewall_Ceiling.pdf) · Permanent DOI: [10.5281/zenodo.25520223](https://doi.org/10.5281/zenodo.25520223) · Rebuild all 5 figures from raw JSON captures in <10s on CPU: see [README.md](README.md).*
