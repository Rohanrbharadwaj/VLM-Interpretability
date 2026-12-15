# Results and observations — Mechanistically localising attribute and relation hallucination in vision-language models

One report per folder of `notebooks/`. Each report states the questions we tried to answer, the answers, the key tables and figures, what is **not** established, a reconciliation of the claims in the end-evaluation deck against the notebooks, and the source files. Math is in LaTeX; diagrams are Mermaid (they render on GitHub).

**Models:** LLaVA-1.5-7B, Qwen2.5-VL-7B, InternVL3-8B. **Data:** POPE (object), AMBER (attribute, relation), Reefknot (relation). **Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj; supervisor Prof. Tushar Sandhan.

## Reading order

| Stage | Folder / report | Headline |
|---|---|---|
| Setup | [00_caching](00_caching/00_caching_and_data_prep_report.md) | One question bank (17,492 questions, image-level splits) and one cache schema for three models; LLaVA wrong on 10.6% of object, 26.6% of attribute, 34.5% of relation questions. |
| 1 · Lenses | [01_logit_tuned_lens](01_logit_tuned_lens/01_logit_tuned_lens_report.md) | Tuned lens on LLaVA agrees with the model's output on 35.6% of positions at the first layer and 83% at layer 31 (logit lens: 0.2% and 57%). Supporting evidence only. |
| 1 · Probing | [02_probing](02_probing/02_probing_report.md) | A false yes is linearly readable (AUROC 0.87–0.94), but most of what the probe reads is the question; "readable is not used". |
| 2 · DLA | [03_dla](03_dla/03_dla_report.md) | One late MLP writes the answer (LLaVA L18; Qwen and InternVL3 L23); a later MLP pushes back; false yes follow true yes. |
| 2 · ATP | [04_atp](04_atp/04_atp_report.md) | Gradient screen of all components; attribute errors leave a distributed mid-layer signature, relation errors do not; false yes split into image-driven and prior-driven. |
| 3 · Patching | [05_activation_patching](05_activation_patching/05_activation_patching_report.md) | Exact patching: 11 surviving components per model; drivers, opposers, a late brake, a router; relation has no signature. |
| 4A · Circuit tests | [06_circuit_testing](06_circuit_testing/06_circuit_testing_report.md) | The circuit is faithful but not specific: scaling it moves right and wrong answers together. |
| 4B/4C · Modes and shared pathway | [07_cross_model_comparison](07_cross_model_comparison/07_cross_model_comparison_report.md) | LLaVA's false yes are mostly confabulations, Qwen's mostly misinterpretations; the mode label mostly tracks the strength of the wrong Yes. |
| Track · JEPA | [08_jepa_encoder_swap](08_jepa_encoder_swap/08_jepa_encoder_swap_report.md) | Same object mechanism as LLaVA with less evidence; most of the extra hallucination is lower decodable information. |
| Track · Neuroscience analogue | [09_neuroscience_prior_vs_evidence](09_neuroscience_prior_vs_evidence/09_neuroscience_prior_vs_evidence_report.md) | A prompt-stated prior shifts the Yes/No margin additively, as in mice; the in-context prior and the learned prior are separate levers. |

## Shared definitions

- $\Delta = \operatorname{logit}(\text{Yes}) - \operatorname{logit}(\text{No})$ at the last prompt token, **signed so that positive means the correct answer**.
- **False yes**: the model says Yes when the label is No. **True yes / true no**: correct answers used as controls.
- **Corruption**: Gaussian noise added to the visual embeddings at layer 0 (standard deviation $k\cdot\sigma$, with $k$ set per model).
- **Total effect (TE)** of the image: $\Delta_{\text{clean}} - \Delta_{\text{corrupt}}$; "driven" false yes have TE < −1 logit.

## Known open items

- InternVL3 appears in reports 00, 03 and 04 but not in patching, circuit tests or the mode analysis (its ATP set was not attached).
- The label audit in `07` produces image pages only; no audit result is recorded.
- `outputs/` (large result files) is a separate decision and is not described here.

## How the stages depend on each other

Probing motivates the rest: the probes read errors well, but a text-only baseline reads almost as well, so a readable signal is not proof of use and we need methods that change the model. DLA maps the end of the model (which layer writes the answer) but cannot see earlier. ATP is a cheap search that scores thousands of components with one gradient pass and hands a shortlist to exact patching. Exact and path patching confirm cause and order of flow. Circuit tests ask whether the circuit is enough and a switch (no to both: it is spread out and a dial). Modes and the three-type comparison ask what kind of error each false yes is and whether object, attribute and relation errors share machinery. The two companion tracks test the evidence side (JEPA encoder swap) and the prior side (prior-versus-evidence on gratings and POPE) of the same margin.

## Project-level conclusions and limits

**Answer to the central question.** Attribute and relation hallucinations share the answer-writing gate with object hallucination but there is no separate hallucination pathway. Hallucination in these models is better described as weak evidence meeting a lean towards Yes than as a dedicated faulty module. The JEPA track shows the same circuit with a smaller margin because the encoder gives less usable information; the prior track shows an additive, costly offset on gratings that is a weak lever on POPE.

**Four limits.**
1. LLaVA-1.5 is the only independent model family; Qwen2.5-VL and InternVL3 share a language-model lineage.
2. Objects were not run through our own pipeline; the object column is published (arXiv 2605.13156, a different model version and method).
3. The relation mechanism is untested (cross-token attention is invisible to a last-position decomposition).
4. Small samples: few Qwen attribute false yes (93 pairs, 20 held out in path patching); the companion tracks use one seed or one model.

| Claim | Evidence | Limit |
|---|---|---|
| A linear probe separates false yes from true yes | AUROC 0.94 / 0.89 / 0.91 (02) | Text-only gets 0.88 / 0.83 / 0.77; readable is not used |
| MLPs in the middle layers write the answer | DLA exact to 0.0175 logits (03) | Bookkeeping, not causation |
| Attribute false yes have a causal signature in LLaVA | L16/L17/L18 MLPs drive, L16 H15 and L28 MLP oppose (05) | 0.1–0.3 logit effects |
| The circuit is a dial | Core removes ≈ 0.2; 16–32 more components reach 0.9 (06) | No Qwen edit beat a constant shift |
| JEPA hallucinates more from less evidence | AUROC 0.937 vs 0.818 (08) | Encoder and recipe confounded; one seed |
| In-prompt prior: costly offset on gratings, weak on POPE | γ = +0.277; +0.09 vs +0.66 (09) | One 4-bit model |
