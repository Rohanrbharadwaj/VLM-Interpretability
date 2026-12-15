# 04 · Stage 2B — Attribution patching (ATP): a cheap gradient screen for causal components

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 2B of 4).
**Models:** LLaVA-1.5-7B (32 L × 32 H), Qwen2.5-VL-7B (28 × 28), InternVL3-8B (28 × 28). **Data:** AMBER (attribute, relation), Reefknot (relation), POPE (object, LLaVA only).
**Notebooks:** `notebooks/04_atp/{llava,qwen,intern}/{select,collect,validate,analysis}.ipynb` (12 notebooks).
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Method · 3 Data, noise level and calibration per model · 4 Validation against exact patching · 5 Results: LLaVA · 6 Qwen2.5-VL · 7 InternVL3 · 8 Cross-model view · 9 ATP versus DLA · 10 Driven versus prior false yes · 11 Shortlists handed to exact patching · 12 Conclusions · 13 Not established · 14 Reconciliation with the decks · 15 Source files

---

## 0. Summary

- **Where DLA stopped, ATP continues.** DLA (report 03) only sees direct writes to the output. ATP asks a causal question: if this component's activation were replaced by its value on a visually corrupted copy of the same input, how much would the Yes−No logit move? It uses one forward and one backward pass per question for all ~800–1,050 components at once, so it can screen every component of a layer-by-head grid on thousands of questions.
- **The screen is usable but not exact.** On 8–10 calibration questions compared with exact patching, ATP reaches a pooled Spearman of 0.84 (LLaVA), 0.81 (Qwen) and 0.75 (InternVL3) excluding text-position MLPs, with top-20 recall of 0.69, 0.71 and 0.69 and sign agreement 0.92–0.94. The pre-registered bars (Spearman ≥ 0.8, top-20 recall ≥ 0.7, near-miss heads ≤ 2) are **met only by Qwen**; LLaVA misses top-20 recall by 0.005 and InternVL3 misses the Spearman bar. In absolute size ATP is **calibrated for LLaVA (slope 0.82), overstates Qwen by about 2.3× (slope 0.43), and overstates InternVL3 by about 1.5× (slope 0.65)**. It is therefore used only to rank and shortlist, never to report effect sizes.
- **Attribute errors have a large, distributed ATP signature in LLaVA; relation errors have none.** After matching false yes to true yes on the model's own confidence, LLaVA has **50 material components for attribute** (MLPs of L4, 6, 7, 9, 13–16 plus heads such as L16 H15 and L10 H1) and **1 for Reefknot relation** (4 on the unmatched evidence contrast). Qwen has 10 vs 0, InternVL3 5 vs 0.
- **The attribute components are mostly pushing in both directions at once.** In LLaVA, L6/L7/L16/L15/L4 MLPs help the false yes while L9/L13/L14 MLPs and heads L16 H15, L10 H1 oppose it: the matched gap is only −0.12 logits while the largest single components are ±0.15–0.25.
- **ATP and DLA select almost disjoint components** (Spearman of signed effects 0.01–0.07 in LLaVA, Qwen and InternVL3). The components ATP flags have essentially no direct DLA effect (their DLA value is ≈ 0): they act through later layers. That is the reason a second, indirect method was needed.
- **False yes are two populations.** The image can push a model towards the wrong Yes (total effect TE < −1, "driven") or the model can say Yes largely from its prior ("prior"). In LLaVA 29% of false yes are driven (971 vs 2,387 prior), in Qwen 81% (904 / 215) and in InternVL3 79% (772 / 203). This split is developed in report 07.
- ATP produced **three shortlists (LLaVA 60, Qwen 35, InternVL3 56 components)**. The LLaVA and Qwen shortlists went to exact patching (reports 05, 06); InternVL3 patching was not run.

![ATP validation summary](figures/fig01_atp_validation_summary.png)

*Fig 1. Calibration of ATP against exact patching on 10 (LLaVA) or 8 (Qwen, InternVL3) questions: rank agreement, top-20 recall and absolute calibration (slope of exact on ATP). Dashed lines are the pre-set bars. Numbers from the three `validate` notebooks, noising direction, true gradient.*

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Can a gradient approximation replace exhaustive patching to find causally relevant components? | As a **ranking screen**, yes (Spearman 0.75–0.84, sign agreement 0.92–0.94). Not for effect sizes: slope 0.82 / 0.43 / 0.65. | §4 |
| Q2 | Noising or denoising? | **Noising** (clean activation into a noised run); much more stable (seed rank-correlation 0.90 vs 0.64 in LLaVA) and better calibrated (slope 0.82 vs 0.47). | §2, §4 |
| Q3 | Should the gradient be taken through a frozen normalisation? | No: the frozen-norm variant was worse in LLaVA (Spearman 0.79 vs 0.84 noising, 0.69 vs 0.82 denoising). | §4 |
| Q4 | What noise strength gives a usable "blind" model? | LLaVA 1.5× (accuracy 0.97 → 0.47), Qwen 3.0× (1.00 → 0.64), InternVL3 3.0× (1.00 → 0.58). | §3 |
| Q5 | Which components matter for attribute hallucination? | LLaVA: 50 material components in L4–L16 (MLPs and some heads). Qwen 10 (L15, L18, L20, L21 MLPs; L20 H2). InternVL3 5 (not stable). | §5–§7 |
| Q6 | Which components matter for relation hallucination? | **None in any model** (1 / 0 / 0 material after matching). | §5–§8 |
| Q7 | Does ATP find the same components as DLA? | **No** (Spearman 0.01–0.07; flagged components have ≈ 0 direct DLA effect). | §9 |
| Q8 | Are false yes driven by the image or by the prior? | Both; share driven is 29% (LLaVA) vs 79–81% (Qwen, InternVL3). | §10 |
| Q9 | What goes on to exact patching? | Shortlists of 60 (LLaVA), 35 (Qwen), 56 (InternVL3) components. | §11 |

---

## 2. Method

```mermaid
flowchart LR
    Q["Question + image"] --> C["Clean run<br/>(save activations, backprop Δ to every component)"]
    Q --> N["Corrupt run<br/>Gaussian noise on the visual embeddings<br/>at layer 0, σ = k · std(embeddings)"]
    C --> E["Effect of component i = (a_i corrupt − a_i clean) · ∂Δ/∂a_i<br/>at the clean run, in logits"]
    N --> E
    E --> G["Three position groups: visual, text, tail (last 4–5 tokens)"]
    G --> S["Contrasts on the evidence-matched false yes vs true yes<br/>(8 confidence bins), permutation null, held-out sign, ≥ 0.05 logits"]
    S --> L["Shortlist → exact activation / path patching"]
```

**Metric.** $\Delta = s\,[\text{logit(Yes)} - \text{logit(No)}]$ at the last token with $s=+1$ if the truth is Yes, $-1$ otherwise, so $\Delta>0$ means "favours the true answer". **Total effect** $TE=\Delta_{\text{clean}}-\Delta_{\text{corrupt}}$.

**First-order effect (noising direction).** For component $a_i$ (a head output before $o\_proj$, an MLP output or the residual entering a layer), at each position group $g$:

$$\hat{e}_{i,g}=\sum_{t\in g}\big(a_i^{\text{corrupt}}[t]-a_i^{\text{clean}}[t]\big)\cdot\frac{\partial \Delta}{\partial a_i[t]}\Big|_{\text{clean}} .$$

The sign is chosen so that the number is the change in **support for Yes** when that component's clean value is replaced by its noised value. Gradients are scaled by 32 to avoid fp16 underflow (a fallback of 1 exists; scale 1 vs 32 vs 256 changes the effects by < 0.4% of the largest effect).

**Noising versus denoising.** Both directions were computed in validation. Noising (corrupt the clean run's component, using the gradient at the clean run) was chosen for collection.

**Components and groups.** LLaVA: 32 × 32 heads + 32 MLPs = 1,056 components ×3 position groups; Qwen and InternVL3: 28 × 28 + 28 = 812 components ×3 groups. Position groups are *visual* tokens, *text* tokens and the *tail* (last 4 tokens LLaVA, 5 for Qwen and InternVL3).

**Contrasts and statistics** are the same as in DLA, so numbers are comparable: false yes vs true yes ("evidence"), the same matched within 8 bins of the clean Yes−No gap inside each source ("evidence_matched"), and matched contrasts restricted to driven ("matched_driven") or prior ("matched_prior") false yes. A component is material if its Cohen's d beats the 95th percentile of a 500-shuffle max-statistic null on train, its sign agrees on held-out data, and its effect is ≥ 0.05 logits.

**Driven and prior.** A false yes is **driven** if $TE<-1$ logit: noising the image *raises* the truthful support by more than 1 logit, i.e. the clean image was pushing the model towards the wrong Yes; otherwise **prior**.

---

## 3. Data, noise level and calibration per model

| | LLaVA-1.5-7B | Qwen2.5-VL-7B | InternVL3-8B |
|---|---|---|---|
| Questions selected | **8,403** (attribute 4,339, relation 3,570, object 494); every false yes + ~1.5 controls each | **2,927** (attribute 413, relation 2,514) | 4,292 selected; **2,430 run** (image-token cap) |
| False yes / true yes / true no | 3,358 / 3,028 / 2,017 | 1,119 / 1,085 / 723 | 975 / 859 / 596 (of 1,718 / 1,545 / 1,029 selected) |
| Failed runs | 0 | 0 | 0 |
| Wall time | 161 + 80 min (≈ 1.7 s/question) | 27 + 53 min | 143 + 241 min |
| Clean Δ vs DLA collection | max err 0.0000 | 0.0312 | 0.0156 |
| Noise multiplier | **1.5×** (largest finite level near chance with fp16 headroom) | **3.0×** | **3.0×** |
| Clean accuracy → noised accuracy (balanced check set) | 0.97 → 0.47 (n = 40) | 1.00 → 0.64 (n = 36) | 1.00 → 0.58 (n = 36) |
| Mean blind Yes−No, false yes / true yes / true no | +0.62 / +0.59 / +0.52 | −0.25 / −0.58 / −4.63 | −0.38 / −0.42 / −1.26 |
| Mean TE, false yes / true yes / true no | −0.67 / +1.52 / +1.82 | −3.14 / +4.47 / +2.22 | −2.67 / +4.01 / +2.92 |
| Share with \|TE\| > 1, false yes | 0.32 | 0.83 | 0.81 |
| Calibration set | 10 questions (+40 for accuracy check) | 8 (+36) | 8 (+36) |

Notes.
- **LLaVA selection:** attribute 7,620 / relation 6,506 / object 3,000 labelled questions in total; all false yes kept (attribute 1,207 train, Reefknot 901, AMBER relation 107, object 135 in train).
- **Choosing the noise strength.** For LLaVA, 1.0× and 1.25× left accuracy at 0.55 and 0.47; 2.0× produced non-finite runs in 3 of 40 questions. For Qwen only 3.0× satisfied the calibration bars (higher noise made the blind model strongly lean No: blind lean −5.8 at 4×, −7.6 at 6×); **no tested Qwen level reached the |blind lean| ≤ 2 criterion**, and 3.0× was used with a lean of −2.27. For InternVL3 the blind model is near-neutral at 3× (+0.09 lean).
- **InternVL3 memory cap.** Dynamic tiling creates up to 3,347 tokens per prompt; the largest size that fits a backward pass under 14 GB per GPU is 2,816 image tokens (the 3,328-token configuration fails). Questions above the cap were dropped (1,862 of 4,292; 43% of false yes) so the ATP InternVL3 sample is **2,430 questions, not the 7,003 of the DLA analysis**, and it is biased towards images that need fewer tiles. This is the main caveat for InternVL3 ATP.
- **Qwen:** all false yes were selected (113 attribute and 1,002 Reefknot over all splits); the attribute analysis rests on **89 false yes (train)**.

---

## 4. Validation against exact patching

For each calibration question, every component (and each head in a top pool and a near-miss pool, plus MLPs per position group) was also patched exactly in both directions, and ATP was compared with the exact change in Δ.

| Metric (noising, true gradient) | LLaVA (1.5×) | Qwen (3.0×) | InternVL3 (3.0×) | Bar |
|---|---|---|---|---|
| (question, component) pairs | 1,984 (10 questions) | 8 questions | 8 questions | |
| Pooled Spearman | 0.802 | 0.805 | 0.762 | |
| **Pooled Spearman, no text-position MLPs** | **0.841** | **0.814** | **0.748** | ≥ 0.8 |
| Spearman, heads | 0.903 | 0.988 | 0.965 | |
| Spearman, MLPs | 0.713 | 0.712 | 0.631 | |
| Spearman, visual-position MLPs | 0.772 | 0.505 | 0.435 | |
| Top-10 recall | 0.62 | 0.61 | 0.65 | |
| **Top-20 recall** | **0.695** | **0.706** | **0.688** | ≥ 0.7 |
| Sign agreement (all) | 0.938 | 0.924 | 0.918 | |
| Sign agreement, large MLPs | – | 0.868 | 0.833 | |
| Near-miss heads (notebook metric) | 0.30 | 0.25 | 0.375 | ≤ 2 |
| Per-question Spearman | 0.831 | 0.822 | 0.783 | |
| **Slope of exact on ATP** | **0.817** | **0.426** | **0.651** | 1 = calibrated |
| Seed stability (rank corr. across noise seeds) | 0.904 | 0.852 | 0.922 | |
| Meets all bars? | **No** (top-20 recall 0.695) | **Yes** | **No** (Spearman 0.748; top-20 0.688) | |

**Findings.**

1. **Heads are ranked very well, MLPs less well, visual-position MLPs worst.** Head Spearman is 0.90–0.99; MLP Spearman 0.63–0.71; for MLPs acting on the *visual* positions, 0.77 (LLaVA), 0.51 (Qwen), 0.44 (InternVL3). Linear approximation is weakest for components that sit directly in the path of a large perturbation.
2. **ATP overstates the size of Qwen's effects by ≈ 2.3× and InternVL3's by ≈ 1.5×** (slope 0.43, 0.65); LLaVA is close to unbiased. Because the slope is below 1 everywhere, any absolute logit in this report should be read as a *screen score*, not as an exact effect (exact effects are in reports 05 and 06).
3. **Noising beats denoising in LLaVA** (slope 0.82 vs 0.47; seed rank-correlation 0.90 vs 0.64; top-20 recall 0.695 vs 0.65).
4. **The frozen-norm gradient is not better**: LLaVA pooled Spearman (no text) 0.789 noising / 0.690 denoising vs 0.841 / 0.824 with the true gradient.
5. **Anchors.** The last-layer MLP check (where the first-order approximation should be near-exact) shows ATP, DLA and exact patching agreeing closely on most questions (for example Qwen amber_4470: ATP −0.666, DLA −0.646, exact −0.641), with larger gaps on some (amber_6824: ATP −0.459, DLA −0.029, exact −0.297). The residual-stream identity (sum of the first-order effects at a layer ≈ −TE) holds late in the network (ratio 0.8–1.07 at L21 and 0.88–0.94 at L27 for Qwen and InternVL3) and fails in early layers (ratio −0.57 to +0.25 up to L14): the first-order picture is poor for early layers.
6. **LLaVA validation of the noise sweep** on 6 questions with \|TE\| > 1 gives the same picture (Spearman 0.847 without text, slope 0.851), so the result is not driven by questions with a small total effect.

**Choice.** Noising with the true gradient was used for all three models. ATP is treated as a screen, with the shortlist verified by exact patching (reports 05 and 06).

---

## 5. Results: LLaVA-1.5-7B

### 5.1 What the total-effect distributions look like

![LLaVA TE distribution](figures/llava_te_distribution.png)

*Fig 2. Left: total effect TE per class. True yes and true no have positive TE (the image helps); false yes splits into a "driven" population (TE < −1, n = 971) and a "prior" population (TE ≥ −1, n = 2,387). Middle: clean Yes−No gap. Right: blind-run gap, essentially identical for every class (the blind model is a common reference).*

### 5.2 Contrasts and material components

| Unit | Contrast | False yes / control (train) | Logit gap | Material | Held-out sign agreement |
|---|---|---|---|---|---|
| Attribute | flip (false yes − true no) | 1,207 / 735 | +1.958 | 77 | 1.00 |
| Attribute | evidence | 1,207 / 1,091 | −1.461 | 64 | 1.00 |
| Attribute | **evidence, matched** | 1,207 / 1,091 | −0.118 | **50** | 1.00 |
| Attribute | matched, driven | 558 / 1,091 | +0.005 | 58 | 0.98 |
| Attribute | matched, prior | 644 / 439 | −0.136 | 32 | 1.00 |
| Object | flip | 135 / 84 | +3.406 | 82 | 1.00 |
| Object | evidence | 135 / 126 | −7.096 | 105 | 0.98 |
| Reefknot | flip | 901 / 399 | +3.074 | 74 | 1.00 |
| Reefknot | evidence | 901 / 671 | −0.550 | 4 | 1.00 |
| Reefknot | **evidence, matched** | 901 / 671 | −0.190 | **1** | 1.00 |
| Reefknot | matched, driven | 92 / 294 | +0.104 | 0 | – |
| Reefknot | matched, prior | 809 / 671 | −0.308 | 1 | 1.00 |
| AMBER relation | flip / evidence | 107 / 192, 107 / 224 | +0.678 / −0.244 | 30 / 21 | 0.97 / 1.00 |

Object and AMBER relation have too few false yes for the matched contrasts (skipped). On the position-group version of the matched attribute contrast 44 components are material: **24 at text positions, 12 at the tail, 8 at visual positions** (driven subset: 29 / 16 / 7); Reefknot has none in any group.

### 5.3 The attribute components (evidence, matched)

| Component | Logits train | Val | Test | d | Reading |
|---|---|---|---|---|---|
| L9 MLP | −0.249 | −0.343 | −0.363 | −0.31 | opposes the false yes |
| L6 MLP | +0.242 | +0.266 | +0.225 | +0.37 | supports |
| L14 MLP | −0.223 | −0.270 | −0.251 | −0.63 | opposes |
| L13 MLP | −0.216 | −0.258 | −0.187 | −0.44 | opposes |
| L16 MLP | +0.172 | +0.164 | +0.177 | +0.64 | supports |
| L7 MLP | +0.160 | +0.185 | +0.091 | +0.23 | supports |
| L15 MLP | +0.145 | +0.108 | +0.058 | +0.49 | supports |
| L16 H15 | −0.139 | −0.162 | −0.121 | −0.68 | opposes |
| L4 MLP | +0.131 | +0.172 | +0.116 | +0.25 | supports |
| L10 H1 | −0.131 | −0.148 | −0.137 | −0.67 | opposes |
| L11 H26 | +0.119 | | | | supports ("router" candidate) |
| L12 H13 | −0.116 | | | | opposes |

(Values from `analysis`; rows after L10 H1 are from the DLA-comparison table, where only train values are printed.) The net of the top-20 components is +0.213 on a −0.118 total gap: the support and opposition cancel, which is why the matched gap is tiny while many components are individually material.

![LLaVA head effects](figures/llava_head_effects_evidence_matched.png)

*Fig 3. Per-head effect (false yes − true yes, evidence-matched) for attribute (left) and Reefknot relation (right); dots are material heads. Attribute shows a diffuse band in L6–L16 with L16 H15 (blue) and L10 H1 standing out; relation is flat.*

![LLaVA MLP effects](figures/llava_mlp_effects.png)

*Fig 4. Per-layer MLP effect for evidence-matched, matched-driven and matched-prior contrasts. The attribute curve has the L4/L6/L7 positive group, a negative dip at L9 and L13–L14, and a positive L15–L16 peak; the Reefknot line is near zero everywhere (within about ±0.05 apart from a +0.13 bump at L11 in the driven subset; read off the plot).*

### 5.4 Driven versus prior (attribute, matched)

- **Driven** (558 false yes): material components L6 MLP +0.320, L9 MLP −0.296, L14 MLP −0.264, L16 MLP +0.230, L7 MLP +0.227, L13 MLP −0.207, L10 H1 −0.153, L16 H15 −0.148 (58 material in total). The same set as the pooled matched contrast.
- **Prior** (644 false yes): smaller and partly different: L13 MLP −0.230, L15 MLP +0.164, heads L12 H13, L11 H9, L9 H19, L16 H15 (negative) and L11 H26, L15 H31 (positive); 32 material.
- So the early-middle MLP signature is shared across both classes; the driven class has stronger L6/L16 MLP effects.

### 5.5 Layer profiles

![LLaVA layer profiles (attribute)](figures/llava_layer_profiles_attribute.png)

*Fig 5. Mean per-layer ATP support for Yes, attention (top) and MLP (bottom), by position group, for driven false yes, prior false yes, true yes and true no (attribute). Relation (Reefknot) version: `figures/llava_layer_profiles_reefknot.png`.*

---

## 6. Results: Qwen2.5-VL-7B

### 6.1 Contrasts

| Unit | Contrast | False yes / control (train) | Logit gap | Material | Held-out sign agreement |
|---|---|---|---|---|---|
| Attribute | flip | 89 / 84 | +9.584 | 187 | 0.97 |
| Attribute | evidence | 89 / 126 | −1.420 | 11 | 1.00 |
| Attribute | **evidence, matched** | 89 / 126 | −1.657 | **10** | 1.00 |
| Attribute | matched, driven | 73 / 126 | +4.502 | 9 | 0.78 |
| Reefknot | flip | 697 / 278 | +14.043 | 121 | 0.98 |
| Reefknot | evidence | 697 / 538 | −2.202 | 18 | 1.00 |
| Reefknot | **evidence, matched** | 697 / 538 | +0.371 | **0** | – |
| Reefknot | matched, driven | 563 / 538 | +1.568 | 1 | 1.00 |
| Reefknot | matched, prior | 125 / 209 | −4.825 | 29 | 1.00 |

(Attribute, matched prior: too few prior false yes, 16 in train, so skipped.) By position group, the matched attribute contrast has 16 material components: 7 text, 8 tail, 1 visual.

### 6.2 The attribute components

| Component | Evidence-matched (train / val / test) | d | Material |
|---|---|---|---|
| L15 MLP | +1.070 / +0.643 / +0.039 | +0.75 | yes (**test effect near 0**) |
| L20 MLP | −0.843 / −1.108 / −0.817 | −0.70 | yes |
| L18 MLP | −0.766 / −1.201 / −1.147 | −0.61 | yes |
| L21 MLP | −0.665 / −0.262 / −0.408 | −0.84 | yes |
| L20 H2 | +0.596 / +0.748 / +0.327 | +0.90 | yes |

Heads that are material in the matched attribute contrast are concentrated at **L20 (H1, H2, H5)** with L14 H16 and L17 H11; relation shows nothing (Fig 6). The L15 MLP is the only large positive MLP: it is the component with the highest ATP effect (+1.07 train) but its held-out effect falls to +0.04, so its sign is shaky. Per the DLA report, the L23 MLP is the largest direct writer in Qwen; the ATP set (L15, L18, L20, L21) lies upstream of it.

On Reefknot the unmatched evidence contrast has 18 material components, all late MLPs (L18–L23, L27 negative) plus L20 H2, and these disappear once matched to confidence: the unmatched signal is a confidence effect.

![Qwen head effects](figures/qwen_head_effects_evidence_matched.png)

*Fig 6. Qwen per-head effect, evidence-matched. Material heads at L20 (H1, H2, H5), L17 H11, L14 H16, L13 H0; Reefknot is flat.*

![Qwen MLP effects](figures/qwen_mlp_effects.png)

*Fig 7. Qwen per-layer MLP effect for the evidence-matched, matched-driven and matched-prior contrasts. Attribute has a single positive peak at L15 and a negative group at L18–L21; Reefknot is flat except in the matched-prior contrast (see §10).*

![Qwen TE distribution](figures/qwen_te_distribution.png)

*Fig 8. Qwen total-effect distributions: the false-yes mass is far to the left (mean TE −3.14; 81% driven).*

---

## 7. Results: InternVL3-8B

### 7.1 Contrasts

| Unit | Contrast | False yes / control (train) | Logit gap | Material | Held-out sign agreement |
|---|---|---|---|---|---|
| Attribute | flip | 175 / 103 | +11.764 | 143 | 0.98 |
| Attribute | evidence | 175 / 144 | −3.190 | 41 | 0.90 |
| Attribute | **evidence, matched** | 175 / 144 | +0.914 | **5** | 0.80 |
| Attribute | matched, driven | 101 / 144 | +2.768 | 6 | 1.00 |
| Reefknot | flip | 502 / 224 | +10.398 | 152 | 0.99 |
| Reefknot | evidence | 502 / 341 | +0.623 | 25 | 1.00 |
| Reefknot | **evidence, matched** | 502 / 341 | +1.845 | **0** | – |
| Reefknot | matched, driven | 440 / 341 | +2.181 | 0 | – |
| Reefknot | matched, prior | 57 / 94 | −2.880 | 9 | 1.00 |

### 7.2 What survives

- The unmatched attribute contrast (41 material) is led by the late MLPs **L23 (−1.032), L20 (−0.816), L22 (−0.772), L21 (−0.618)** with positive L15 MLP (+0.686): the confidence signature already seen in DLA.
- After matching, only 5 material components remain and none of the top-10 matched components is material *and* stable (L13 MLP +0.482 train but −0.109 test; L23 MLP −0.293 train, −1.028 test). The InternVL3 matched attribute result is **not stable across splits** (held-out sign agreement 0.80), and the sample is the 2,430-question subset, so it should be read as "no reliable mechanism found", not as a replication of LLaVA.
- Group-level matched contrasts yield 3 material components (1 per position group); Reefknot 0.
- ATP quality is the weakest here (§4): the screen is least trustworthy for this model.

---

## 8. Cross-model view

| | LLaVA | Qwen | InternVL3 |
|---|---|---|---|
| Material, attribute, evidence matched | **50** | 10 | 5 |
| Material, Reefknot, evidence matched | **1** | **0** | **0** |
| Material, attribute, evidence (unmatched) | 64 | 11 | 41 |
| Material, Reefknot, evidence (unmatched) | 4 | 18 | 25 |
| Matched attribute gap (logits) | −0.118 | −1.657 | +0.914 |
| False yes (attribute, train) | 1,207 | 89 | 175 (in ATP subset) |
| ATP calibration (slope) | 0.82 | 0.43 | 0.65 |
| Attribute hotspots | MLP L4, 6, 7, 9, 13–16; H L16 H15, L10 H1 | MLP L15, 18, 20, 21; H L20 H2 | late MLPs (L20–L23) unmatched; unstable after matching |

1. **The relation result is robust: zero (one) material components after matching in all three models**, even though Reefknot has the largest false-yes samples (697–901 in train). Whatever the models do on Reefknot relation hallucination, it is not carried by components that differ between false yes and true yes of equal confidence.
2. **The attribute result is model-specific.** LLaVA has the largest signature, but it also has the most false yes (1,207 vs 89 and 175), so power differs by an order of magnitude and the count of 50 vs 10 vs 5 is partly a sample-size effect. The locations differ too (LLaVA early-to-mid MLPs vs Qwen's L18–L21). There is no component common to the three models.
3. **Position groups.** In LLaVA most material components act at **text positions** (24 of 44) rather than at visual positions (8) or the tail (12): consistent with false-yes differences arising from how the question text is read against the image after the image has been absorbed, not at the image tokens themselves. This is descriptive; it was not tested causally in the ATP stage.

---

## 9. ATP versus DLA

Comparison of the evidence-matched component effects (all components):

| Model | Unit | Spearman, signed | Spearman, magnitude | Top-20 overlap (chance) |
|---|---|---|---|---|
| LLaVA | attribute | 0.049 | 0.113 | 5 (0.4) |
| LLaVA | Reefknot | 0.073 | 0.105 | 2 (0.4) |
| Qwen | attribute | 0.044 | 0.108 | 9 (0.5) |
| Qwen | Reefknot | −0.005 | 0.115 | 3 (0.5) |
| InternVL3 | attribute | 0.013 | 0.149 | 6 (0.5) |
| InternVL3 | Reefknot | 0.061 | 0.094 | 3 (0.5) |

The top ATP components have DLA effects of ≈ 0.00 ± 0.03 (for example LLaVA L9 MLP: ATP −0.249, DLA +0.003; Qwen L15 MLP: ATP +1.070, DLA +0.013). Nearly all of the top-20 ATP components are labelled "indirect carriers": they act through later layers, not by writing to the output directly.

**Reading.** The two methods answer different questions and, after matching, nearly orthogonal ones: DLA tells where the answer is written (all the same late MLPs for a true and a false yes), ATP flags earlier components that make a causal difference through the network. Qwen attribute's top-20 overlap of 9 is the highest, driven by late MLPs (L20, L21, L22) that also have non-zero DLA values. This is why exact patching (reports 05, 06) was needed to arbitrate.

---

## 10. Driven versus prior false yes

| Model | Driven | Prior | Driven share |
|---|---|---|---|
| LLaVA | 971 | 2,387 | 29% |
| Qwen | 904 | 215 | 81% |
| InternVL3 (ATP subset) | 772 | 203 | 79% |

(Splits from the `analysis` summaries; for Qwen attribute 93 / 20, Reefknot 807 / 195, AMBER relation 4 / 0.) Within LLaVA attribute: 558 driven vs 649 prior (train); within LLaVA Reefknot 92 driven vs 809 prior, i.e. **LLaVA's relation false yes are overwhelmingly "prior"** while Qwen's and InternVL3's are overwhelmingly "driven".

For the matched-prior contrast, Qwen Reefknot has 29 material components (L17–L23 MLPs, L18 H4, L15 H27, L20 H2) and InternVL3 9 (L20, L22, L27 MLPs). **Caution:** driven versus prior is defined by TE, the very quantity ATP linearises, and true yes (the control) has large positive TE; contrasts split on TE therefore partly pick up the image-dependence they were selected on. These counts are a consequence of the split, not independent evidence of a mechanism, and they are not used for the shortlist beyond the evidence-matched contrasts.

---

## 11. Shortlists handed to exact patching

Shortlist = components that are material in at least one evidence-matched contrast (including position-group versions), ranked by largest absolute effect.

| Model | Material in ≥ 1 contrast | Shortlist | Top of the list |
|---|---|---|---|
| LLaVA | 71 | **60** | L6 MLP (0.32), L9 MLP (0.30), L13 MLP (0.27), L14 MLP (0.26), L16 MLP (0.24), L10 MLP, L7 MLP, L4 MLP, L11 H26 (0.16), L10 H1 (0.15), L11 MLP, L16 H15 (0.15), L15 MLP, L0 H3, L18 MLP, L12 H13 |
| Qwen | 35 | 35 (25 heads, 10 MLPs) | L15 MLP (1.24), L20 MLP (0.84), L18 MLP (0.77), L21 MLP (0.74), L20 H2 (0.61), L13 MLP, L14 H16, L27 MLP, L22 MLP, L19 MLP, L23 MLP, L20 H1 |
| InternVL3 | 56 | 56 (48 heads, 8 MLPs) | L23 MLP (1.03), L20 MLP (0.82), L22 MLP (0.77), L15 MLP, L21 MLP, L13 MLP, L20 H2, L18 H4, L15 H4, L20 H1 |

The deck's "shortlist of 60 components" is the LLaVA list. Exact patching (report 05) additionally patched **every MLP** in LLaVA, not only the shortlist.

---

## Additional questions answered and observations

**How trustworthy is ATP?** It is a ranking screen, not a measurement: Spearman with exact patching 0.84 (LLaVA), 0.81 (Qwen), 0.75 (InternVL3); Qwen is overstated ≈ 2.3× (slope 0.426), InternVL3 ≈ 1.5×.

**Why must early-layer MLP findings be confirmed by exact patching?** The residual-stream identity check fails below L14. The shortlist of 60 components handed to exact patching was fixed in advance.

**How sensitive are the results to the noise level?** See §3: for LLaVA, 1.0× and 1.25× gave accuracy 0.55 and 0.47 and 2.0× produced non-finite runs on 3 of 40 questions; for Qwen only 3.0× passed calibration and the blind lean was still −2.27.

**Why do ATP and DLA barely agree for attribute swings (Spearman ≈ 0.05)?** DLA measures direct writes, ATP total causal effect. Components with large total effect but little direct write act as indirect carriers.

**Sample caveat.** Qwen Reefknot has ≈ 1,000 false yes, but the attribute analysis rests on 89 train false yes.

**Relation: what is and is not claimed.** After matching, relation errors show no component that passes the checks in LLaVA or Qwen. This is not a claim that relation uses a different mechanism, only that no component-level signature was found; Qwen has about 1,000 Reefknot false yes, so this is not a small-sample effect there.

**Why do ATP and DLA rank components differently?** ATP components sit upstream of the gate and act through it, so they rarely write the answer themselves; DLA ranks writers, ATP ranks causes.

**Same neighbourhood as the exact-patching drivers.** The attribute signature is made of MLPs at several mid depths (positive near layers 5–7, negative near 9 and 13–14, positive again near 15–17); layers 15–17 are what exact patching later confirms as the drivers (report 05).

**Driven vs prior.** The end-evaluation material reads the driven and prior MLP curves as alike in pattern; in §5 the prior set is smaller and partly different, so only the shared mid-layer neighbourhood should be claimed.

**How the ATP check reads.** Most points lie near the diagonal against exact patching, with more scatter for large effects: the estimate ranks well but gets large effects wrong.

**What the total-effect histograms show.** Driven false yes have strongly negative TE (down to about −7), so the image itself pushed the model to the wrong answer; prior false yes cluster around zero, so the image changed nothing; true yes and true no have positive TE (the image helped). With the image destroyed all four groups collapse onto the same narrow blind-gap distribution (mean Yes−No +0.5 to +0.6, peak near +0.7): the blind model leans slightly towards Yes whatever the question.

**Why matched controls are needed.** The groups differ in clean margin (a false yes usually has a smaller margin than a true yes), so comparing them mixes error with confidence. A matched control is a true yes with the same clean margin; comparing against it removes confidence. Hallucination can therefore come from the image (driven) or from the prior (prior), and the two need different explanations.

---

## 12. Conclusions

1. **ATP is a usable first-pass causal screen**: rank agreement with exact patching 0.75–0.84, strong for heads, weaker for MLPs, and size-biased for Qwen (2.3×) and InternVL3 (1.5×).
2. **Attribute hallucination has a causal signature spread over many early-to-mid components in LLaVA (50 material, mostly MLPs L4–L16) and a smaller one in Qwen (10; L15–L21 MLPs, L20 H2).** The pieces push in opposite directions and mostly cancel in the net matched gap.
3. **Relation hallucination has none**: 1 / 0 / 0 material components after confidence matching, in all three models. That fits the DLA finding (report 03) and sets up the later question of whether relation errors are better described as prior-driven.
4. **These components are invisible to DLA**: the flagged set acts indirectly (DLA ≈ 0), so direct logit attribution alone would have missed all of them.
5. **False yes are two populations, and the mix depends on the model** (29% driven in LLaVA, 79–81% in Qwen and InternVL3).
6. **The screen produced the shortlist** that exact patching (report 05) tests.

---

## 13. What is not established

- ATP is a first-order approximation. Its **absolute** sizes are not reliable (Qwen ×2.3, InternVL3 ×1.5), and it is weak in early layers (residual-stream identity fails below L14) and for visual-position MLPs.
- The calibration set is 8–10 questions per model; the pass/fail verdicts (Qwen passes all bars, LLaVA and InternVL3 narrowly miss) rest on a handful of questions. They are not confidence-interval statements.
- Qwen attribute has 89 false yes; InternVL3 ATP is a 2,430-question image-token-capped subset; the attribute material counts (50 / 10 / 5) differ partly because of sample size and are not a clean measure of "how mechanistic" each model is.
- The "matched" contrast equalises the model's own confidence. If the confidence difference *is* the hallucination signature, matching removes it by construction.
- Noise on visual embeddings is one corruption. Other corruptions (blur, a different image, token dropping) could weight components differently. No other corruptions were run in this stage.
- The Qwen L15 MLP ranks first on ATP but its held-out effect is near zero (+0.039): treat its sign as unconfirmed here.
- Driven vs prior is defined from TE, so the matched-driven and matched-prior counts are not independent of the screen itself.
- Raw per-question effects (`atp-*-noising`) and per-component effects (`atp-*-effects/effects.json`) are Kaggle datasets and are **not** in the repository. The InternVL3 `analysis` notebook's upload log shows a 403 error, then token errors on a retry, then a dataset-creation message; check on Kaggle that the `atp-intern-effects` dataset is complete.

---

## 14. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| "About 50 material components for attribute errors in L6, 7, 9, 13–16 MLPs and L16 H15, L10 H1" (LLaVA) | end deck p5 | evidence-matched attribute: 50 material; list from the top-10 table | ✔ (L4 MLP also material) |
| "0 to 1 for relation" | end deck p5 | Reefknot evidence-matched: 1 (LLaVA), 0 (Qwen, InternVL3) | ✔ |
| ATP vs DLA Spearman ≈ 0.05 | end deck | 0.049 (LLaVA attribute); the other five cases: 0.073, 0.044, −0.005, 0.013, 0.061 | ✔ (order of magnitude: range −0.005 to 0.073 over the six comparisons) |
| Qwen ATP overstates ≈ 2.3× | end deck, progress deck | slope 0.426 → 1/0.426 = 2.35 | ✔ |
| Shortlist of 60 to exact patching | end deck | LLaVA: 60; Qwen 35; InternVL3 56 | ✔ (LLaVA only) |
| LLaVA noising slope 0.82, Spearman 0.841, top-20 recall 0.695, sign 0.94, seed stability 0.90 | progress deck | 0.817, 0.841, 0.695, 0.938, 0.904 | ✔ |
| Qwen at 3.0×: clean 1.00, noised 0.64, Spearman 0.814, top-20 recall 0.706, sign 0.92, stability 0.85, blind lean −2.27 | progress deck | all match | ✔ |
| Noising slope 0.82 vs denoising 0.47 | progress deck | 0.817 / 0.469 | ✔ |
| Driven false yes 971, prior 2,387 | end deck p9 | LLaVA TE histogram legend | ✔ (these are LLaVA counts) |
| Qwen 81% evidence-driven | progress deck | 904/1,119 = 80.8% | ✔ |
| "ATP attribute 50 vs Reefknot 1; Qwen attribute 10 vs Reefknot 0" | progress deck | 50 / 1; 10 / 0 | ✔ |
| "Bar of top-20 recall 0.7 missed by 0.005" (LLaVA) | progress deck | 0.695 | ✔ |

Two things the decks do not state and the report adds: InternVL3 ATP is a **2,430-question subset** (image-token cap), and its calibration misses the bars (Spearman 0.748).

---

## 15. Source files

| Item | Location |
|---|---|
| Question selection | `notebooks/04_atp/{llava,qwen,intern}/select.ipynb` (datasets `atp-*-selection`) |
| Collection | `…/collect.ipynb` (datasets `atp-llava-noising`, `atp-qwen-noising`, intern equivalent) |
| Validation and calibration | `…/validate.ipynb` |
| Analysis, contrasts, shortlists | `…/analysis.ipynb` (dataset `atp-*-effects`: `effects.json`, `shortlist.json`) |
| Figures | `figures/` (Figs 2–8 extracted from notebook outputs, Fig 1 drawn from the validation outputs; the other extracted figures — `*_layer_profiles_*`, `*_head_effects_matched_driven`, and the InternVL3 versions of the figures above — are saved alongside) |
