# 08 · I-JEPA encoder swap: does object hallucination come from the encoder or the language model?

**Track:** companion track of the UGP *Mechanistically localising attribute and relation hallucination in vision-language models*
**Models:** LLaVA-1.5-7B (CLIP ViT-L/14-336, jointly fine-tuned, fp16) · JEPA-Vicuna (frozen I-JEPA ViT-H/16 → our MLP projector → frozen 4-bit Vicuna-7B-v1.5) · CLIP projector-only control (LLaVA-1.5 stage-1 projector + frozen 4-bit Vicuna)
**Data:** the same 1000 balanced POPE object questions (265 COCO images) for every arm
**Notebooks:** `notebooks/08_jepa_encoder_swap/` · **Raw outputs:** `outputs/jepa_encoder_swap/` (`scores.csv`, `dla_small.npz`, figures)
**Scope:** object existence only. Attribute and relation hallucination, the main target of the UGP, are **not** covered by this track.

Notation: $\Delta=\text{logit(Yes)}-\text{logit(No)}$ at the last prompt token; the *truthful margin* is $\overline{s\,\Delta}$ with $s=+1$ when the object is present and $-1$ when absent; "gap" is the mean of $\Delta$ over present minus the mean over absent (twice the truthful margin for balanced data). All intervals are 95% image-cluster bootstraps unless stated.

---

## 0. Summary

1. **Same mechanism, less evidence.** JEPA-Vicuna uses the same object circuit as LLaVA-1.5: image information moves into the text-token K/V in layers 8–19, evidence MLPs at layers 16–23 write the Yes/No margin, MLPs at L21/24/27 oppose it and L28–31 scale it. The route, the most necessary layer window (16–19) and the amount of downstream compensation are the same. What differs is how much evidence there is: truthful margin 2.62 (LLaVA) vs 0.33 (JEPA), AUROC 0.937 vs 0.818.
2. **JEPA hallucinates more at equal sensitivity, not at the default threshold.** At threshold 0 the false-yes rates look alike (0.158 vs 0.184) only because JEPA says "yes" less often (hit rate 0.63 vs 0.89). With hit rate held at 0.89 the false-yes rate is 0.15 vs 0.48 (difference +0.33 [0.21, 0.42]).
3. **Most of the gap is information, not use.** 69% of the output-AUROC gap (0.082 of 0.119) is lower linearly decodable information in the last-position residual stream; 31% is poorer use of it.
4. **A CLIP control moves most of the gap onto the encoder side but cannot separate the encoder from its alignment data.** With CLIP in the same projector-only setup, the CLIP→JEPA step carries 53–75% of the gap (by metric) and the joint-fine-tuning recipe 25–47%. CLIP, not JEPA, is the more prior-driven arm: JEPA's extra hallucination is a weaker evidence signal, not a stronger language prior.
5. **Pre-registered verdict: "DIFFERENT" (1 of 4 mechanism criteria met).** Three criteria (M1, M2, M4) were specified in AUROC terms, which cannot see a margin that shrinks but keeps its ordering. In margin units (post hoc) they pass. Both readings are reported in §5.

---

## 1. Questions asked and what we found

| # | Question | Answer | Where |
|---|---|---|---|
| Q1 | Does an encoder that never saw text change *how* the VLM answers POPE object questions? | No. Same evidence layers, same route, same compensation; less evidence | §4.3–4.6 |
| Q2 | Where is the evidence turned into the answer? | Last-position MLPs in layers 16–23 (L18, L20 largest), opposed by L21/24/27, scaled by L28–31 | §4.3, §4.4 |
| Q3 | Is that localisation causal and specific? | Yes as a group (evidence MLPs retain 0.41 / 0.31 of the margin when ablated; random same-size sets 1.02 / 0.94), not for any single MLP | §4.4 |
| Q4 | How does image information reach the last token? | Through the K/V of the *text* positions in layers 8–19; image-token K/V play no direct role | §4.6 |
| Q5 | Is the hallucination excess an encoder, recipe or language-prior effect? | Mostly missing information on the encoder side (69/31 information/use); CLIP→JEPA step 53–75% of the gap; not a stronger prior | §4.7, §4.8 |
| Q6 | Are attribute and relation hallucination different? | **Not tested in this track** | §7 |

---

## 2. Setup

```mermaid
flowchart LR
    IMG["POPE image"] --> ENC{"Encoder"}
    ENC -->|"LLaVA-1.5: CLIP ViT-L/14-336 (fine-tuned)"| PL["Projector (jointly trained)"]
    ENC -->|"CLIP control: CLIP ViT-L/14-336"| PC["LLaVA stage-1 projector (frozen)"]
    ENC -->|"JEPA-Vicuna: I-JEPA ViT-H/16 (frozen)"| PJ["MLP 1280-4096-4096 (trained here, 5,000 captions)"]
    PL --> LM1["Vicuna-7B, fine-tuned, fp16"]
    PC --> LM2["Vicuna-7B, frozen, 4-bit"]
    PJ --> LM2
    TXT["Question tokens"] --> LM1
    TXT --> LM2
    LM1 --> OUT["Yes - No logit at last token"]
    LM2 --> OUT
```

| | LLaVA-1.5 | CLIP projector-only | JEPA-Vicuna |
|---|---|---|---|
| Encoder | CLIP ViT-L/14-336 | CLIP ViT-L/14-336 | I-JEPA ViT-H/16 (frozen) |
| Projector | trained jointly with LM (558K captions + instruction data) | LLaVA stage-1 projector (558K captions) | MLP 1280→4096→4096, trained by us on 5,000 COCO captions |
| Language model | Vicuna-7B, fine-tuned, fp16 | Vicuna-7B-v1.5, frozen, 4-bit | Vicuna-7B-v1.5, frozen, 4-bit |
| Layout | standard | [BOS][image][text] | [image][BOS][text] |
| Noise corruption strength | $k=1.0$ (calibrated separately) | $k=0.5$ | $k=0.5$ |

**Corruption (prior-only control).** The image is replaced by noise; the truthful margin of the clean run is what the corruption removes. Corrupted yes-rates: LLaVA 0.034, CLIP 0.993, JEPA 0.634.

**Experiment sequence (one notebook family per step).**

| Step | What | Notebook |
|---|---|---|
| 0 | Projector training (first run, then a clean retrain after a tokenizer bug) and checkpoint analysis | `projector_manifest_creation`, `jepa_projector_train_fix`, `jepa_projector_test` |
| 1 | Yes/No test and DLA cache for JEPA-Vicuna | `jepa_dla_caching` |
| 2 | Object DLA, JEPA vs LLaVA | `object_dla_jepa_vs_llava` |
| 3–5 | Corrupted-image DLA, ablations, attribution patching | `attribution_patching_analysis` |
| 6–7 | Mean-ablation and patching sweeps; plots | `graphs_steps_3_7` |
| 8 | Encoder-swap comparison, then redundancy follow-up | `jepa_llava_object_comparison`, `encoder_swap_final_results_followup` |
| 9 | CLIP projector-only control | `clip_control_comparison_v1`, `clip_control_comparison_v2` |

### 2.1 Training the projector (step 0)

- The first projector run was trained with `AutoTokenizer`, which on transformers 5.0.0 silently returns a broken Llama tokenizer for Vicuna (spaces become `<unk>`, words lose their `▁` prefix). `jepa_projector_train_fix` retrains the same model with `LlamaTokenizer` and a hard assert, masks pad and BOS tokens out of the loss, appends EOS to every caption, clips gradients once per optimizer step, uses warm-up with cosine decay, skips non-finite batches and rolls weights back if they go NaN. About 937 optimizer steps (3 epochs).
- The earlier checkpoints were unstable: in `jepa_projector_test` later checkpoints (s6600: 3, s6800: 7 of 500 POPE images) gave non-finite activations, first appearing in layer 31 of the 4-bit Vicuna; a NaN-recovery run stopped after 30 consecutive failures with the last good state at step 7059. The usable checkpoint is the clean retrain (`best.pt`, validation loss 1.8704).
- The projector's gates were: integrity, stability (non-finite loss/logits over all POPE images), grounding (real vs shuffled vs no image), caption quality, mini-POPE AUC and overlap checks. Caption-only training gives no instruction tuning, so AUC near 0.5 on Yes/No was expected for the projector alone.

---

## 3. Behaviour on POPE (same questions, same code)

| | LLaVA-1.5 | CLIP projector-only | JEPA-Vicuna |
|---|---|---|---|
| AUROC | 0.937 [0.922, 0.952] | 0.907 [0.890, 0.923] | 0.818 [0.791, 0.845] |
| $d'$ | 2.42 | 1.90 | 1.31 |
| accuracy (threshold 0) | 0.865 | 0.670 | 0.723 |
| hit rate / yes-rate | 0.888 / 0.523 | 0.976 / 0.806 | 0.630 / 0.407 |
| false-yes at threshold 0 | 0.158 | 0.64 | 0.184 |
| false-yes at hit rate 0.89 | 0.166 [0.102, 0.270] | 0.258 [0.189, 0.321] | 0.494 [0.417, 0.558] |
| truthful margin $\overline{s\Delta}$ | 2.62 | 0.40 | 0.33 |
| probe ceiling (best layer) | 0.969 (L28) | 0.943 | 0.887 (L26) |
| information present but unused (ceiling − output) | 0.032 [0.019, 0.044] | 0.036 | 0.068 [0.046, 0.088] |

*Notes.* The truthful margin here is the mean of $s\Delta$ (checked from `scores.csv`: 2.617 and 0.333); the "5.23 vs 0.67" quoted in earlier drafts is the present-minus-absent gap, which is twice that. At hit rate 0.89 the first analysis gives false-yes 0.15 (LLaVA) vs 0.48 (JEPA, difference +0.33 [0.21, 0.42]); the CLIP-control run reports 0.166 vs 0.494 from a separate bootstrap, so small differences are resampling noise.

![Matched behaviour](figures/fig1_matched_behaviour.png)

**Reading (Fig 1).**
- At threshold 0 the two models appear to hallucinate alike (0.158 vs 0.184). That is an artefact of JEPA answering "yes" less often.
- With hit rate held equal JEPA hallucinates far more: 0.24 vs 0.02 at 0.70, 0.34 vs 0.06 at 0.80, 0.48 vs 0.15 at 0.89.
- Errors are partly shared. With each model at its best threshold, $P(\text{JEPA wrong}\mid\text{LLaVA wrong})=0.50$ against 0.24 when LLaVA is right ($\phi=+0.20$ [0.13, 0.25]; 62 shared errors out of 124 and 269). Most JEPA errors are on questions LLaVA gets right, so they are not just hard questions.

---

## 4. Mechanism

### 4.1 What the first ablations show, and what was retracted (steps 4)

Zero-ablating single components at the last position (1000 questions, 69 configurations) moves the answer threshold but barely changes how well present and absent objects are separated.

| Config | Accuracy | Yes-rate | Mean $\Delta$ | AUROC |
|---|---|---|---|---|
| L28.mlp ×0 | 0.500 | 1.000 | +1.911 | 0.809 |
| L31.mlp ×0 | 0.584 | 0.088 | −1.606 | 0.815 |
| L20.mlp ×0 | 0.666 | 0.206 | −0.520 | 0.816 |
| L18.mlp ×0 | 0.709 | 0.637 | +0.198 | 0.811 |
| L26H3 ×0 | 0.719 | 0.361 | −0.183 | 0.821 |

- Zeroing L28.mlp makes the model answer "yes" to everything and AUROC is still 0.809: these components set the threshold, they do not carry the evidence.
- DLA overstates single-component effects: L26H3 is predicted −1.55 and measured −0.06; L20.mlp predicted −3.1, measured −0.39 (about 87% compensated); L28.mlp predicted +3.7, measured +2.04 (about 45% compensated); L27.mlp changes sign.
- **Retracted claim.** An earlier reading that "image evidence is spread across many components" (grounding top-5/top-10 zero-ablations dropping AUROC to 0.765 / 0.722) is withdrawn: matched random sets of the same size drop AUROC as much (0.755–0.802 and 0.607–0.798). The bias shifts are pathway-specific; the discrimination drops are not.

### 4.2 Which components carry the truth (step 5d, attribution patching data)

600 noise-mode questions, 1056 components (32×32 heads + 32 MLPs), last position. Direct effects satisfy $\sum_c \text{direct}_c = E=\Delta_\text{clean}-\Delta_\text{corr}$.

| Group | AUROC for present vs absent | Corr. with $\Delta_\text{clean}$ |
|---|---|---|
| Evidence MLPs {16,17,18,20,23} | **0.780** | +0.851 |
| Opposing MLPs {21,24,27} | 0.284 (responds in the opposite direction) | −0.587 |
| Late MLPs {28,30,31} | 0.460 | −0.171 |
| All MLPs | 0.676 | +0.528 |
| All heads | 0.526 | +0.127 |

- Reference AUROCs: clean $\Delta$ 0.799, total image effect $E$ 0.728, corrupted $\Delta$ 0.524 (the question-only prior carries almost no truth).
- **L18.mlp is the swing component**: 44% of $\mathrm{Var}(E)$ (CI [0.41, 0.47]), then L23.mlp 17%, L16.mlp 6%, L17.mlp 5%.
- The evidence-MLP sum discriminates better than the total effect $E$ (+0.052 [+0.014, +0.089]): the rest of the network dilutes it.
- Evidence and opposing MLP sums are strongly anti-correlated within class (−0.76 absent, −0.68 present in 5d; −0.97/−0.92 in the encoder-swap run), a cancellation that may partly reflect shared scale or confidence.

### 4.3 Direct effects are shared across the two models

- MLP-level truth parts correlate $\rho=+0.79$ between LLaVA and JEPA. The top-20 components overlap in 15 (0.4 expected by chance), and the class-independent constants share sign: L20 +2.5 / +3.1, L28 −2.6 / −3.7.
- The same MLPs carry the truth in both: L18, L20, L23 positive; L21, L24, L27, L28 negative.
- JEPA's truth parts are much smaller (L18: 0.20 vs 1.56 logits, 7.8×; L20: 0.09 vs 0.61, 6.7×).
- Over all 1057 components $\rho$ is only +0.29, because 1024 noisy head components dominate (JEPA split-half reliability 0.78). Heads cannot be compared reliably across the two models.

### 4.4 Necessity: measure the margin, not AUROC (steps 6 and 6x)

Each configuration replaces the last-position output of the listed components by its mean over a reference set: the question-specific variation is removed, the average offset is kept (400 questions, paired bootstrap, 10 matched random sets per size).

**JEPA-only findings (step 6).**
1. Question-specific evidence at the last token is carried by MLPs, not heads: any single head or group of heads changes AUROC by at most 0.011; second-half heads *raise* AUROC (+0.024 [+0.006, +0.042]).
2. No single MLP is necessary. Largest single drops: L28.mlp −0.015, L16.mlp −0.012; L18.mlp, with 44% of $\mathrm{Var}(E)$, costs only −0.008.
3. The evidence MLPs matter as a group: {16,17,18,20,23} −0.057 [−0.076, −0.039] vs random 5-MLP sets −0.006 ± 0.009 (worst −0.021). Window 16–19: −0.054, 16–23: −0.071, both below every size-matched random set.
4. Strong non-additivity: evidence MLPs −0.057, the other 11 second-half MLPs −0.016, but all 16 together −0.202. Interaction −0.128 [−0.165, −0.093]. This fits compensation, but part may be generic nonlinear damage.
5. Opposing MLPs {21, 24, 27} do not carry evidence: removing them is neutral or slightly positive (+0.005; L27.mlp alone +0.004 [+0.001, +0.006]).
6. Removing the late MLPs (28–31) widens the logit distribution (sd 0.516 → 0.71) while $d'$ drops only modestly: they act as gain control, not as evidence.

**Comparison with LLaVA in margin units.** AUROC is blind to a shrinking margin: for LLaVA, removing the evidence MLPs changes AUROC by only −0.002 and all second-half MLPs by 0.000, even though the margin falls by more than half. The fraction of the truthful margin retained after ablation:

| Ablated set | LLaVA | JEPA |
|---|---|---|
| evidence MLPs | 0.41 | 0.31 |
| random same-size sets | 1.02 ± 0.07 | 0.94 ± 0.08 |
| all second-half MLPs | 0.42 | 0.19 |
| all second-half heads | 0.48 | 0.50 |
| opposing MLPs / answer-reactive MLPs | 1.03 / 1.20 | 0.97 / 1.08 |
| most necessary 4-layer MLP window | layers 16–19 (0.45) | layers 16–19 (0.38) |

![Necessity in margin units](figures/fig2_necessity_margin.png)

The profiles over all 129 common configurations correlate at $\rho=+0.80$ (+0.86 without random controls). Evidence MLPs vs random sets: $z=-8.4$ (LLaVA), $-7.7$ (JEPA).

**Redundancy follow-up (MLPs and heads together).** Heads and MLPs partly overlap but are not fully redundant:

| Model | MLPs alone | Heads alone | Together | Additive expectation | Beyond the sum |
|---|---|---|---|---|---|
| LLaVA | 0.42 | 0.48 | 0.13 [0.09, 0.17] | −0.10 | −0.23 (overlap) |
| JEPA | 0.19 | 0.50 | 0.07 [0.05, 0.10] | −0.31 | −0.39 (overlap) |

- Ablating both removes about 87% (LLaVA) and 93% (JEPA) of the margin. AUROC after second-half MLPs+heads: LLaVA −0.002 (the ranking survives), JEPA −0.115.
- Including heads, the most necessary window is layers 16–19 in both (8-layer window: 16–23). The Spearman correlation of retained margin between the models is +0.98 across 8 four-layer windows and across all 22 named configurations.
- Sanity check: ablating every MLP and head at the last position gives margin 0.02 / −0.01 and AUROC 0.500.
- Reading: same layers, partly different components. The non-additive compensation seen with MLP-only ablation is largely overlap between the MLP and head pathways within a block.

### 4.5 Direct logit attribution overstates necessity by about 2×, equally in both models

![First-order compensation test](figures/fig3_compensation.png)

Predicted effect of replacing the evidence MLPs by their mean vs the measured effect: slope 0.51 (LLaVA) and 0.45 (JEPA). Downstream layers rebuild about half of the effect; opposing MLPs are almost fully compensated (0.10, −0.08). This is a first-order estimate with the evaluation-set mean as reference.

### 4.6 Route: the image reaches the answer through text-token K/V in layers 8–19 (step 7)

Patching the corrupted run's activations into the clean run (300 balanced questions; clean AUROC 0.818, corrupted 0.516; full-corruption signed shift −0.311 [−0.397, −0.225]). "frac" is the share of the corruption effect that the patch reproduces.

| Layers | Last-pos. heads+MLPs (JEPA) | Text-token K/V (JEPA) | Image-token K/V (JEPA) | Text-token K/V (LLaVA) |
|---|---|---|---|---|
| 0–7 | 0.07 [−0.25, 0.31] | −0.05 [−0.28, 0.13] | −0.18 [−0.47, 0.03] | ≈ 0 |
| **8–15** | **0.70** [0.40, 0.97] | **0.53** [0.40, 0.67] | −0.16 [−0.21, −0.12] | **0.52** [0.51, 0.54] |
| **16–19** | **0.71** [0.60, 0.87] | **0.33** [0.25, 0.42] | 0.05 [0.03, 0.07] | ≈ 0.37 (text − image +0.35) |
| 20–23 | 0.22 [0.04, 0.49] | 0.03 [−0.00, 0.08] | 0.03 | ≈ 0 |
| 24–27 | 0.27 [0.04, 0.62] | 0.04 [−0.02, 0.12] | −0.01 | ≈ 0 |
| 28–31 | −1.11 [−2.65, −0.05] | −0.00 | 0.02 | ≈ 0 |

![Route of the image information](figures/fig4_patching_route.png)

- **The last token does not read the image tokens directly.** Image-token K/V reproduce nothing in any window in either model (LLaVA ≈ 0, JEPA −0.16 to +0.05).
- **It reads the image information from the text-token positions in layers 8–19.** Text minus image: LLaVA +0.53 [0.51, 0.54] and JEPA +0.68 [0.55, 0.88] in layers 8–15; +0.35 / +0.29 in layers 16–19.
- Both last-position heads and MLPs carry the effect redundantly (JEPA, layers 8–15: heads 0.66, MLPs 0.56, together 0.70; 16–19: 0.49, 0.55, 0.71).
- After layer ~19 the image information is already inside the last-position residual stream. Patches in 20–27 reproduce at most about a quarter of the effect and are anti-correlated with the total effect per question (r −0.30, −0.32), consistent with downstream compensation.
- **Layers 28–31 are a gain/bias stage.** Patching their outputs from the corrupted run sends the yes-rate to 0.98 and doubles the logit spread; the "−1.0" value is a bias artefact, not an effect size.
- Corruption removes evidence *and* adds a yes-bias, and both enter in layers 8–15: patching last-position heads/MLPs there sends the yes-rate to 0.90–0.96, while patching only the text-token K/V reproduces the corrupted behaviour closely (yes-rate 0.64 vs 0.66, gap 0.33).
- Per-question agreement with the full corruption effect is highest in layers 16–19 (r 0.75 last-position, 0.76 text K/V).
- The old and new clean passes agree exactly on the 300 questions (max |difference| 0.0).

```mermaid
flowchart LR
    IMG["Image tokens"] -->|"layers 8-19: image info moves into text positions"| TXT["Text-token K/V (BOS, instruction, question)"]
    TXT -->|"read by last-position heads and MLPs"| EV["Evidence MLPs L16-23 (L18, L20 largest)"]
    EV --> OPP["Opposing MLPs L21, L24, L27 (almost fully compensated)"]
    EV --> LATE["L28-31 MLPs: gain and threshold (L28 sets yes-bias)"]
    LATE --> OUT["Yes - No logit"]
    OPP --> OUT
    IMG -. "no direct role for the last token" .-> OUT
```

### 4.7 Information versus use (probes)

![AUROC budget](figures/fig5_auroc_budget.png)

Probes on the last-position residual stream reach their ceiling by layer ~10 (LLaVA) and ~14 (JEPA). AUROC budget (perfect = 1):

| | output | present but unused | not linearly decodable |
|---|---|---|---|
| LLaVA | 0.937 | 0.032 | 0.031 |
| JEPA | 0.818 | 0.068 | 0.113 |

- Of the 0.119 output gap, 0.082 (69%) is lower decodable information and 0.036–0.037 (31%) is poorer use.
- 49% of LLaVA's and 62% of JEPA's shortfall from perfect is information that a linear readout of the same state cannot recover.
- The probe gets 59% of the errors right in both models, so roughly 60% of errors in each are readout or use problems of information that is present. This is descriptive, not a mechanism.

### 4.8 Control A: a CLIP projector-only arm (steps 9)

![CLIP control](figures/fig6_clip_control.png)

Recipe = LLaVA − CLIP; encoder = CLIP − JEPA.

| Metric | Total gap | Recipe | Encoder | Recipe share |
|---|---|---|---|---|
| output AUROC | +0.119 | +0.030 | +0.089 | 0.25 [0.13, 0.38] |
| probe ceiling | +0.082 | +0.026 | +0.057 | 0.31 [0.19, 0.42] |
| $d'$ | | | | 0.47 [0.34, 0.59] |
| false-yes @ hit 0.89 | −0.328 | −0.092 | −0.236 | 0.28 [−0.14, 0.48] |
| truthful margin | | | | 0.97 [0.96, 0.99] |
| information share of the AUROC drop | 0.69 | recipe step 0.86 | encoder step 0.64 | |

1. On rank-based, threshold-free measures about three quarters of the LLaVA–JEPA gap is the CLIP→JEPA step (encoder plus its alignment data) and about a quarter the joint-fine-tuning recipe.
2. The truthful margin share (0.97) is a scale effect: LLaVA's LM was fine-tuned and projector-only arms have compressed logits.
3. CLIP projector-only is heavily yes-biased (yes-rate 0.81, hit rate 0.98, false-yes at threshold 0 of 0.64, corrupted yes-rate 0.99).
4. **Prior domination.** CLIP is more prior-driven than JEPA: clean-vs-corrupted $R^2$ 0.26 vs 0.025, higher false-yes in every prior tercile (CLIP .515/.610/.781; JEPA .139/.180/.234). But at matched sensitivity JEPA hallucinates more (0.494 vs 0.258). Caption alignment shifts the operating point towards "yes", not the evidence quality, so JEPA's hallucination is a weaker evidence signal rather than prior domination.

---

## 5. The pre-registered criteria, as run and as corrected

| Criterion | As run | Corrected reading |
|---|---|---|
| M1 same most necessary window / window profile | FAIL (AUROC: LLaVA 28–31 vs JEPA 16–19, $\rho=-0.38$) | PASS in margin units (both 16–19; 8-window $\rho=+0.76$) |
| M2 evidence MLPs beat random sets in LLaVA | FAIL ($z=-0.8$) | PASS in margin units ($z=-8.4$) |
| M3 text-token K/V route in both | not run in the first notebook (patching file not attached) | PASS (§4.6) |
| M4 truth parts correlate ≥ 0.6, constants same sign | FAIL ($\rho=0.33$ corrected) | PASS for MLPs ($\rho=0.79$, constants agree); heads unresolvable |
| M5 evidence/opposing anti-correlated in both | PASS | PASS |
| I1 JEPA ceiling lower | PASS | PASS |
| I2 both leave information unused (lower CI bound > 0.02) | FAIL (LLaVA bound 0.019) | borderline; JEPA clearly yes, LLaVA 0.032 |
| I3 probe recovers more of JEPA's errors | FAIL | no difference (0.59 vs 0.59) |
| I4 LLaVA better output AUROC | PASS | PASS |

The automatic verdict, "1 of 4 criteria, DIFFERENT mechanism", is the pre-registered result and is reported as such. M1, M2 and M4 were specified in rank (AUROC) terms, which cannot see a margin that shrinks but keeps its ordering. The margin-based column is a **post hoc** correction motivated by that, not a pre-specified test. Under the earlier rule (i) shifted evidence layers and (ii) a direct image-token role are **not** met, while (iii) (JEPA's evidence-MLP AUROC drop lies outside LLaVA's random range) is met in AUROC form and not in margin form. Which form is binding is a judgement call; the margin form is the better-posed measurement, but both are reported.

---

## Additional questions answered and observations

**Matched-sensitivity numbers.** At hit rate 0.89 the false-yes rates are 0.15 vs 0.48 (+0.33 [0.21, 0.42]) in the main analysis and 0.166 vs 0.494 in the CLIP-control bootstrap; the end-evaluation material quotes 0.17 vs 0.49 (+0.33 [0.21, 0.41]). These are resamples of the same data.

**Is the comparison fair?** Not fully. LLaVA-1.5 is jointly fine-tuned, the CLIP control uses the 558K-caption stage-1 projector and JEPA-Vicuna a projector trained on 5,000 captions. The matched control (own CLIP projector on 5,000 captions) was not run, so encoder (53–75%) and recipe (25–47%) cannot be fully separated.

**Where does the gap come from?** 69% is information (probe ceiling 0.887 vs 0.969) and 31% use; unused information is 0.032 for LLaVA vs 0.068 for JEPA.

**Why is the pre-registered verdict "different" although the route is the same?** Criteria M1, M2 and M4 were AUROC-based and cannot see a margin that shrinks while keeping its ordering; in margin units (post hoc) they pass (§5).

**Noise-image check (verified in `step7_results.md`).** With the image replaced by noise, JEPA-Vicuna's AUROC falls from 0.818 to 0.516 and its yes-rate rises from 0.437 to 0.660: hallucination here is a yes-leaning prior winning when evidence is weak. (The CLIP-control run reports a corrupted yes-rate of 0.634 for JEPA from a separate run.)

**Which arm is prior-driven?** If JEPA had a strong prior it would say Yes to noise and its clean answers would follow its blind ones; it does neither. Clean-vs-corrupted $R^2$ is 0.071 (LLaVA), 0.262 (CLIP projector-only) and 0.025 (JEPA), and corrupted yes-rates are 0.03 / 0.99 / 0.63, so CLIP leans on its prior much more than JEPA. LLaVA's noise level was calibrated separately (k = 1.0 vs 0.5), so the comparison that counts is CLIP against JEPA.

**How do the false-yes curves compare?** JEPA's false-yes curve against hit rate lies above the others at every hit rate; the curves are not the same shape shifted.

**How was the route measured?** By patching keys and values in blocks of layers and counting how much of the corruption effect is reproduced: text-token K/V in layers 8–15 reproduce 0.52 (LLaVA) and 0.53 (JEPA), image-token K/V ≈ 0.

**Why this encoder swap.** CLIP is trained on image–caption pairs, so its features already speak a language text models understand. I-JEPA is trained only to predict missing parts of images and never sees text. In JEPA-Vicuna only the projector between encoder and language model is trained and everything else is frozen, so the question is whether the mechanism or only the amount of evidence changes.

**Three candidate causes for JEPA's extra hallucination.** A weaker encoder, a weaker training recipe, or a stronger language prior; the data favour the encoder side (information) and not a stronger prior.

**Compensation.** Later MLPs recover roughly half of an ablated evidence effect (slopes 0.51 for LLaVA, 0.45 for JEPA). This is also why single-component ablations look small in the main pipeline.

**Link to the main project.** Image information being copied into the question tokens by attention (K/V of text tokens, layers 8–19) is consistent with a router head that reads the question text (L11 H26) in LLaVA; this is a connection of readings, not a tested equivalence. This track concerns object questions only, not attribute or relation.

**Prior-domination reanalysis (`prior_domination_reanalysis.md`, no new GPU run, 1,000 balanced POPE questions).** Corrupted-image (prior-only) AUROC 0.624 (LLaVA) vs 0.553 (JEPA); corrupted-Δ mean/sd −1.50/0.89 vs +0.18/0.55; clean-Δ mean/sd +1.05/3.39 vs −0.13/0.61; Spearman of clean with corrupted Δ 0.25 / 0.09 (absent objects) and 0.09 / 0.17 (present). False yes on absent objects by corrupted-Δ tercile (low/mid/high): LLaVA 0.114 / 0.159 / 0.200, JEPA 0.139 / 0.180 / 0.234, so both hallucinate more when the prior-only signal favours Yes and JEPA is slightly higher at every level. This does not support "a text-free encoder is less prior-dominated" and cannot test the caption-alignment hypothesis, because encoder and recipe differ at once. The corrupted conditions are not equivalent across models (LLaVA's corrupted state answers "no" almost always, JEPA's "yes" 63% of the time; corruption strength was set per model), so the corrupted-AUROC difference should not be over-read.

---

## 6. Conclusions

1. **Hallucination here is partly encoder-side, in the quantitative sense.** The JEPA stack delivers less decodable object information and hallucinates much more at equal sensitivity, but the mechanism is the same circuit as LLaVA's. There is no sign of a JEPA-specific failure mode, and a pure "language-model binding failure" story is not supported either: in both models about half or more of the missing AUROC is information that is not linearly decodable at all.
2. **JEPA-Vicuna is under-evidenced, not prior-dominated.**
3. **Findings likely to generalise.**
   - Judge necessity by margin, not AUROC: rank metrics saturate for confident models and hide effects (all second-half MLPs removed, AUROC unchanged, margin −58%).
   - Direct logit attribution overestimates necessity by about 2×, because later layers rebuild part of the signal; compensation was the same in two very different VLMs.
   - The yes/no evidence circuit in Vicuna-derived VLMs is shared across vision encoders (CLIP with a fine-tuned LM vs a frozen-LM I-JEPA).
   - Compare hallucination rates at matched sensitivity; fixed thresholds mislead for biased models.

---

## 7. What is not established

- **Which part of the upstream stack is responsible.** The CLIP control bundles the encoder with its alignment data (558K captions for the stage-1 projector vs 5,000 for ours); the matched control (own CLIP projector on 5,000 captions) was not run. One projector per arm and one seed.
- **Attribute and relation hallucination**, the target of the UGP, are not covered here. The task's attribute/relation extension (`HALLUC_TYPE`) is future work.
- **Heads.** Per-head DLA and patching comparisons are noisy for JEPA; head-level equivalence is untested.
- **The 69/31 split** depends on the probe (supervised, linear, best layer) and on AUROC as the scale.
- **Noise corruption.** LLaVA's calibrated $k=1.0$ is not at chance (AUROC 0.62 on the full set) and drives it to "no"; the two noise strengths were calibrated separately; corrupted activations are off-distribution, so patching transfers a bias as well as missing evidence.
- **Statistics.** Single question set and single run; about 30 single and group tests in step 6 and about 36 patch types in step 7 without correction for multiple comparisons; borderline results (L18 alone, L16H0, evidence heads) should not be cited as effects. Windows in the patching sweep are coarse (4–8 layers) and "text-token K/V" lumps BOS, instruction and question tokens together.
- Last-position ablation removes a component's output only at the final token; after removing all second-half MLPs AUROC is still 0.61, so evidence also reaches the last token through earlier layers and attention.

---

## 8. Corrections made along the way

- "False-yes rates are similar, so JEPA's deficit is mostly misses" was a threshold-0 artefact; at equal sensitivity JEPA hallucinates much more.
- The earlier JEPA-only verdict "leaning LM-side" is revised: with the LLaVA reference the information ceiling is the larger part of the gap.
- "LLaVA evidence MLPs are not necessary" (AUROC) is wrong in margin terms.
- Step 4's "evidence spread across many components" is retracted (matched random sets drop AUROC as much).
- "Truthful margin 5.23 vs 0.67" in an earlier draft is the present-minus-absent gap; the mean truthful margin is 2.62 vs 0.33.

---

## 9. Source files

| Content | File |
|---|---|
| Full encoder-swap write-up | `encoder_swap_final_results.md` |
| Auto-generated comparison report and criteria | `followup_compare_report.md` |
| Redundancy follow-up | `redundancy_followup_results.md` |
| CLIP projector-only control | `clip_control_results.md` |
| Step 4 / 5d / 6 / 7 details | `step4d_results.md`, `step5d_per_question.md`, `step6_findings_conclusions.md`, `step7_results.md` |
| Per-question scores and DLA cache | `outputs/jepa_encoder_swap/scores.csv`, `dla_small.npz` |
| Figures | `figures/fig1`–`fig6` (fig1–5 from the final notebook, fig6 drawn from the CLIP control table) |
