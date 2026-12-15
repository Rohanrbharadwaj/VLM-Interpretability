# 03 · Stage 2A — Direct logit attribution (DLA): where is the Yes written?

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 2A of 4).
**Models:** LLaVA-1.5-7B (32 layers × 32 heads), Qwen2.5-VL-7B (28 × 28), InternVL3-8B (28 × 28). **Data:** AMBER (attribute, relation), Reefknot (relation), POPE (object; LLaVA only).
**Notebooks:** `notebooks/03_dla/` — `llava/{collect,validate,analysis}_llava`, `qwen/{collect,validate,analysis}_qwen`, `intern/{select,validate,analysis}_intern`, `cross_model_dla_comparison`.
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Method · 3 Data and caveats per model · 4 LLaVA · 5 Qwen2.5-VL · 6 InternVL3 · 7 Cross-model comparison · 8 Attribute versus relation · 9 Is there a hallucination-specific component? · 10 Conclusions · 11 What is not established · 12 Reconciliation with the decks · 13 Source files

---

## 0. Summary

- **One late MLP writes the answer in every model.** On the contrast *false yes versus true no* (what separates a wrong Yes from a correct No), a single MLP layer writes most of the logit gap: LLaVA **L18** (85% of the attribute gap, 95% of Reefknot), InternVL3 **L23** (85% / 82%), Qwen2.5-VL **L23** (35% / 51%, inside a cascade over L19–L24).
- **The same finding sits at different depths.** LLaVA's writer is at 56% of network depth, Qwen's and InternVL3's at 82%. The Qwen and InternVL3 curves are nearly identical (Pearson 0.98–0.99) but this reflects their shared base model, not independent replication; LLaVA correlates only 0.48–0.58 with either.
- **A later MLP pushes back.** LLaVA L28 MLP subtracts about 0.43 of the gap, InternVL3 L27 MLP about 0.38–0.39, Qwen's suppressors are small (0.07–0.13).
- **MLPs dominate**: 48–60% of the gap in LLaVA (attention 40–52%), 83–88% in Qwen, 80–82% in InternVL3.
- **A hallucinated Yes goes through the same gate as a genuine Yes.** The false-yes profile across layers lies on the true-yes profile in all three models. When false yes and true yes are matched on the model's own confidence the MLP gap collapses to within about ±0.25 logits at every layer; Reefknot has **zero** material components in all three models and attribute only 7 (LLaVA), 2 (Qwen) and 3 (InternVL3), which do not agree across models.
- **Attribute and relation share the write-out machinery.** On the flip contrast 16–17 of the top 20 components are shared in every model (chance 0.4–0.5); the overlap falls to 8–11 after confidence matching, but that is a ranking of tiny, noisy effects.
- **DLA shows where the answer is written, not where the error starts.** It only sees direct writes to the output. That is the motivation for attribution patching (report 04) and exact patching (reports 05–06).

![Dominant MLP and suppressor](figures/fig01_dominant_mlp_and_suppressor.png)

*Fig 1. Left: share of the false-yes minus true-no logit gap written by the single largest MLP in each model. Right: share written by the largest negative MLP (the suppressor). Values from `cross_model_dla_comparison` (`flip_summary`).*

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Which components directly write the Yes/No decision? | One MLP layer dominates in each model (LLaVA L18, Qwen L23, InternVL3 L23) with a smaller late suppressor. Attention adds 12–52% depending on model. | §4–§7 |
| Q2 | Is the answer-writing mechanism at the same relative depth across models? | **No.** 56% (LLaVA) vs 82% (Qwen, InternVL3). The dominance of one MLP replicates; its depth does not. | §7 |
| Q3 | Does a false yes use different components from a true yes? | **No visible difference at the output.** Profiles coincide; differences vanish once confidence is matched. | §9 |
| Q4 | Is there a hallucination-specific component for attribute or relation? | Relation: **none** (0 material components, all three models). Attribute: only small residuals (7/2/3) that are inconsistent across models. | §9 |
| Q5 | Do attribute and relation errors use the same write-out machinery? | **Yes at the write-out stage** (16–17 of 20 top components shared, flip contrast). | §8 |
| Q6 | Is the DLA decomposition exact? | **Yes**: components sum to the model's own logit difference within 0.0175 logits (LLaVA), 0.016 (Qwen). | §2, §3 |
| Q7 | Does DLA say where the error *starts*? | **No.** It sees direct writes only; whatever causes the error acts upstream of the gate. | §10 |

---

## 2. Method

```mermaid
flowchart LR
    R["Residual stream at the last prompt token"] --> D["Decompose: embedding + every head (z_h W_O) + every MLP output"]
    D --> P["Project each write on u = g ⊙ (W_U[Yes] − W_U[No])<br/>divide by the final RMS"]
    P --> S["Per-component contribution in logits<br/>sum = model's Yes − No logit difference"]
    S --> C["Contrasts: flip, evidence, evidence-matched"]
    C --> E["Effect = mean logit gap, Cohen's d, permutation null,<br/>held-out sign check, material if ≥ 0.05 logits"]
    E --> SL["Shortlist → attribution patching (report 04)"]
```

**Decomposition.** At the last prompt token the final residual is the sum of the embedding, every attention-head output and every MLP output. The unembedding reads it through the final normalisation: with the RMS treated as a constant taken from the real forward pass, and the norm gain folded into the readout direction $u = g \odot (W_U[\text{Yes}] - W_U[\text{No}])$, the logit difference is

$$\Delta = \text{logit(Yes)} - \text{logit(No)} = \frac{1}{\text{RMS}}\sum_i u\cdot c_i,$$

so every component's push on the answer is measured in logits with no ablation. Components per model: $L\cdot H + L + 1$ (LLaVA 1,057; Qwen and InternVL3 813).

**Contrasts.** Each question is assigned to true yes, true no, false yes or false no from the ground truth and the model's own answer.

| Contrast | Groups compared | Asks |
|---|---|---|
| **flip** | false yes vs true no | which components separate a wrong Yes from the correct No (where is the answer *written*) |
| **evidence** | false yes vs true yes | what differs between a wrong and a right Yes (same answer, opposite truth) |
| **evidence_matched** | the same, within 8 bins of the model's own Yes−No logit | the same with confidence equalised, so a lower-margin false yes is not mistaken for a hallucination component |

**Statistics.** Effects are ranked on the train split. A component is **material** if (i) its Cohen's d exceeds the 95th percentile of a 500-shuffle **max-statistic** permutation null on train, (ii) its sign agrees on the held-out (val + test) split, and (iii) it moves the logit by ≥ 0.05. The shortlist (≤ 30 per contrast) goes on to attribution patching.

**Reading "writes X% of the gap".** The share is the contrast difference of the component's contribution divided by the total difference. In LLaVA the L18 MLP is *negative* on average for every group; it is simply much more negative for true no (about −4.5 logits) than for true yes or false yes (about −1.3 to −2), see Fig 3. So "L18 writes 85% of the flip gap" means L18 is where No-answers are pushed down hardest, not that it adds a large positive Yes.

**Exactness check (`collect`, `validate`).** In every model the components sum to the stored final-residual projection within a relative error of 0.00018 (LLaVA) and to the model's own Yes−No logit difference within **0.0175 logits** (LLaVA; 0.016 Qwen). The 48-question validation runs (12 per source for LLaVA, 16 per source for Qwen and InternVL3) match the question-aware caches exactly (cache error 0.0000, answers match 48/48) and have 0 non-finite values.

---

## 3. Data used and caveats per model

| | LLaVA-1.5-7B | Qwen2.5-VL-7B | InternVL3-8B |
|---|---|---|---|
| Questions | all 17,134 yes/no (attribute 7,628, object 3,000, relation 6,506) | all attribute (7,628) and relation (6,506) | **stratified subsample of 7,003** (attribute 3,354, relation 3,649): every false yes whose top-1 token is Yes/No, 60%/40% true-yes/true-no controls by source and split, plus 300 non-pair rows for sensitivity |
| Yes/No tokens | `▁Yes`/`▁No` (3869/1939), purity 1.0 | `Yes`/`No` for AMBER questions, `yes`/`no` for Reefknot | same as Qwen (`Yes`/`No`, `yes`/`no`) |
| Rows kept | all | only rows whose top-1 token is the Yes/No pair (attribute 88%, Reefknot 96%) | same rule (attribute 89% of the subsample) |
| False yes (train) used in the attribute flip contrast | **1,207** | **89** | **284** |
| False yes (train), Reefknot | 901 | 697 | 905 |
| Relation / AMBER | included (107 false yes) | **skipped** (too few false yes: 2 in train) | **skipped** (4) |
| Object (POPE) | included | not run | not run |
| Sensitivity run (include non-pair rows) | – | top-20 overlap 19/20 (attribute flip), false yes 89→156 | 19/20 (attribute flip), false yes 284→443 |

Caveats that matter for the numbers below:
- **Qwen attribute rests on 89 false yes**, so its shares (e.g. L23 MLP 35%) carry a wide uncertainty and the matched-evidence attribute effects are fragile (the L23 MLP effect is +0.578 on train but +0.242 on held-out).
- **InternVL3 controls are subsampled**, and the DLA sample is stratified; shares computed within the subsample are conditional on that design (the comparison notebook notes this for material counts).
- Qwen and InternVL3 sometimes start answers with a word other than Yes/No (for example "The", "False", "There"; top-1 outside the pair for 11.6% of Qwen attribute rows and 23% of the full InternVL3 AMBER-attribute cache, 10.6% within the InternVL3 subsample). Those rows are excluded from the main analysis; the sensitivity run puts them back.
- Reefknot answers mix `yes`/`Yes` (52%/48% in InternVL3), while the Reefknot DLA direction uses the lowercase pair; the stored `in_pair` flag and `logit_diff` refer to that pair.
- Relation/AMBER is analysed only in LLaVA (11 material components on flip), so AMBER-versus-Reefknot comparisons exist for LLaVA alone.

---

## 4. LLaVA-1.5-7B

### 4.1 Layer profiles

![LLaVA layer profiles](figures/llava_layer_profiles.png)

*Fig 2. Mean contribution of each layer's attention (top) and MLP (bottom) to the Yes−No logit difference, for true yes, true no and false yes (95% bands). The false-yes curve follows the true-yes curve closely; both differ from true no mainly at the L16–L20 MLPs and at the late L27–L28 suppressors.*

Observations (`llava_analysis`, train split):

1. **L18 MLP** is strongly negative for all groups but most negative for true no (≈ −4.5 for attribute, −4.1 object, −3.1 Reefknot); **L20 MLP** is strongly positive for yes answers. **L28 MLP** is strongly negative for all groups (≈ −3 for yes).
2. In attention, **L16 H0** and **L27 H7** are the largest single heads (positive for yes answers), and **L28 H7** is a small negative.
3. The false-yes curve sits on the true-yes curve at every layer (blue and orange curves overlap), slightly lower at L16, L18 and L27 for attribute and object.

### 4.2 The flip contrast (false yes − true no): where the gap is written

| Unit | False yes / true no (train) | Mean logit gap | Material | L18 MLP | L28 MLP | L20 MLP | Top-20 net |
|---|---|---|---|---|---|---|---|
| Attribute | 1,207 / 1,463 | +3.007 | 24 | **+2.559 (85%)** | −1.296 (−43%) | +0.843 | +2.479 |
| Object | 135 / 915 | +3.396 | 24 | +2.527 (74%) | −1.358 (−40%) | +0.983 | +2.975 |
| Relation, Reefknot | 901 / 784 | +2.156 | 18 | **+2.036 (95%)** | −0.898 (−42%) | +0.993 | +1.832 |
| Relation, AMBER | 107 / 377 | +1.173 | 11 | +0.881 (75%) | −0.641 (−55%) | +0.405 | +0.953 |

Held-out values agree with train to within ≈ 0.05 logits for the main components (for example L18 MLP attribute 2.559 train, 2.540 held-out; Reefknot 2.036 / 1.962). Other large contributors for attribute: L27 MLP −0.600, L27 H7 +0.418, L21 MLP −0.416, L17 MLP +0.388, L29 MLP −0.354, L23 MLP +0.343, L16 MLP +0.275. Share of the gap by component type: **MLP 48% / attention 52% for attribute, MLP 60% / attention 40% for Reefknot**; the embedding contributes about 0.

### 4.3 The evidence contrasts (false yes − true yes)

| Unit | Contrast | Mean gap | Material | Largest component (train / held-out) |
|---|---|---|---|---|
| Attribute | evidence | −1.067 | 12 | L18 MLP −0.602 / −0.613 |
| Attribute | evidence, matched | −0.040 | 7 | L20 MLP −0.227 / −0.215 |
| Object | evidence | −3.102 | 21 | L18 MLP −1.379 / −1.469 |
| Object | evidence, matched | −0.094 | **0** | L28 MLP −0.116 / −0.070 |
| Reefknot | evidence | −0.297 | 5 | L18 MLP −0.216 / −0.214 |
| Reefknot | evidence, matched | −0.009 | **0** | L20 MLP +0.034 / +0.045 |
| AMBER relation | evidence | −0.244 | 6 | L17 MLP −0.088 / −0.083 |
| AMBER relation | evidence, matched | −0.002 | 3 | L18 MLP +0.113 / +0.054 |

![LLaVA MLP effects](figures/llava_mlp_effects.png)

*Fig 3. Per-layer MLP logit gap, false yes minus true yes, for attribute, object and Reefknot. Left: unmatched; false yes has a lower margin, mostly through the L18 MLP (about −0.6 attribute, −1.4 object), L20 and L23, with a positive swing at L27 (object ≈ +0.6, attribute ≈ +0.3). Right: after confidence matching every layer is within about ±0.25 of zero (the largest wiggles are attribute at L18 and L20).*

**Reading.** Without matching, false-yes answers are lower-margin Yes answers (the model is less sure), and DLA attributes that to the same MLPs that write the answer (L18, L20, L23, L27). After binning on the model's own confidence the apparent difference is gone: the unmatched contrast mostly measures confidence, not a hallucination-specific component. (Values in the text above for the figure are read off the plot and approximate.)

### 4.4 Heads

![LLaVA head effects](figures/llava_head_effects_matched.png)

*Fig 4. Per-head logit gap (false yes − true yes, confidence-matched) for attribute, object and Reefknot; dots mark material heads. The only clearly material head is **L16 H0** for attribute (blue, ≈ −0.10 logits); object and Reefknot show nothing.*

Largest heads on the flip contrast: attribute L27 H7 +0.418 (14% of the gap), L16 H0 +0.248 (8%), L21 H14 +0.107, L30 H31 +0.101; Reefknot L27 H7 +0.239 (11%), L16 H0 +0.147, L26 H3 +0.106, L23 H10 −0.064.

---

## 5. Qwen2.5-VL-7B

![Qwen layer profiles](figures/qwen_layer_profiles.png)

*Fig 5. Same plot for Qwen2.5-VL (attribute n: true yes 2,326, true no 3,384, false yes 113 in the pair-restricted set; Reefknot 1,823 / 1,330 / 1,002). True no is pushed down hard at the L23 MLP (≈ −6 logits for attribute, ≈ −3.5 for Reefknot); false yes lies on true yes.*

### 5.1 Flip contrast

| Unit | False yes / true no (train) | Mean gap | Material | L23 MLP | L22 MLP | L21 / L20 / L19 MLP | Suppressors |
|---|---|---|---|---|---|---|---|
| Attribute | 89 / 2,365 | +16.894 | 38 | **+5.863 (35%)** | +4.522 | +1.809 / +1.318 / +1.245 | L27 MLP −1.165, L25 MLP −0.877 |
| Reefknot | 697 / 927 | +6.335 | 25 | **+3.238 (51%)** | +1.102 | +0.477 (L19), +0.735 (L20) | L24 MLP −0.794, L25 MLP −0.312 |

- The decision is written by a **cascade over L19–L24 (68–86% depth)** with L23 on top; MLPs carry **87.6% (attribute) and 83.2% (Reefknot)** of the gap, attention 12–17%.
- The largest heads are **L23 H27** (+0.457 attribute, +0.394 Reefknot), **L26 H22** (−0.375), **L26 H26** (+0.341), L20 H2 (−0.316), L23 H25 (−0.262), L25 H1 (+0.261).
- The suppressors are **small**: the largest negative MLP removes 7% (attribute) to 12.5% (Reefknot) of the gap.
- The pre-matching Qwen gap (+16.9 logits for attribute) is much larger than LLaVA's, which is why Qwen's per-component shares look smaller even when the logit values are larger.

### 5.2 Evidence contrasts

| Unit | Contrast | Mean gap | Material | Largest (train / held-out) |
|---|---|---|---|---|
| Attribute | evidence | −0.886 | 4 | L22 MLP −0.674 / −1.030 |
| Attribute | matched | −0.046 | 2 | L23 MLP +0.578 / +0.242 |
| Reefknot | evidence | −1.098 | 6 | L23 MLP −0.420 / −0.514 |
| Reefknot | matched | −0.011 | **0** | L27 MLP +0.043 / +0.079 |

![Qwen MLP effects](figures/qwen_mlp_effects.png)

*Fig 6. Qwen MLP logit gap by layer (false yes − true yes). Unmatched (left), Reefknot is flat apart from L23–L24; matched (right), Reefknot is flat everywhere and attribute shows a single L23 spike (+0.58) that does not hold up on held-out data (+0.24).*

Sensitivity: adding the rows whose top-1 token is outside the Yes/No pair (attribute false yes 89 → 156) leaves the flip ranking almost unchanged (top-20 overlap 19/20, Spearman 0.94) but lowers the evidence overlap to 15/20.

---

## 6. InternVL3-8B

![InternVL3 layer profiles](figures/intern_layer_profiles.png)

*Fig 7. InternVL3 layer profiles (attribute: true yes 1,552, true no 1,034, false yes 413 in the pair-restricted subsample; Reefknot 1,015 / 611 / 1,297). Same picture as Qwen: the L23 MLP is the biggest write; true no is pushed down there by ≈ 5 logits for attribute and ≈ 2.7 for Reefknot.*

| Unit | False yes / true no (train) | Mean gap | Material | L23 MLP | L22 MLP | L27 MLP | L24 MLP |
|---|---|---|---|---|---|---|---|
| Attribute | 284 / 717 | +7.722 | 28 | **+6.546 (85%)** | +1.896 (25%) | **−2.993 (−39%)** | −0.816 |
| Reefknot | 905 / 424 | +5.205 | 32 | **+4.272 (82%)** | +1.051 (20%) | **−1.962 (−38%)** | −0.623 |

- MLP share 81.6% (attribute) and 80.4% (Reefknot); attention 18–20%. Notable heads: **L25 H17 (+)**, **L26 H22 (−)**, **L26 H26 (+)**, **L25 H20 (−)**, L25 H1 (+), L20 H2 (−).
- Evidence contrasts: attribute −2.458 (11 material; L23 MLP −1.126), matched −0.078 (3 material; largest L24 MLP −0.400, L25 MLP −0.112, L20 MLP −0.069); Reefknot −0.939 (6 material), matched −0.009 (**0 material**).
- Sensitivity (non-pair false yes included, attribute false yes 284 → 443): flip top-20 overlap 19/20 (Spearman 0.70); matched overlap falls to 14/20.

---

## 7. Cross-model comparison (`cross_model_dla_comparison.ipynb`)

### 7.1 Flip contrast, per model

| Model | Unit | False yes (train) | Gap | MLP share | Attn share | Top MLP | Depth | Top MLP logits (held-out) | Top share | Suppressor | Share | Depth at which 50% of gap is written |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA | attribute | 1,207 | 3.007 | 0.48 | 0.52 | L18 | 0.56 | 2.559 (2.540) | **0.851** | L28 | −0.431 | 0.56 |
| LLaVA | Reefknot | 901 | 2.156 | 0.60 | 0.40 | L18 | 0.56 | 2.036 (1.962) | **0.945** | L28 | −0.417 | 0.56 |
| Qwen | attribute | 89 | 16.894 | 0.88 | 0.12 | L23 | 0.82 | 5.863 (5.739) | **0.347** | L27 | −0.069 | 0.79 |
| Qwen | Reefknot | 697 | 6.335 | 0.83 | 0.17 | L23 | 0.82 | 3.238 (3.148) | **0.511** | L24 | −0.125 | 0.79 |
| InternVL3 | attribute | 284 | 7.722 | 0.82 | 0.18 | L23 | 0.82 | 6.546 (6.468) | **0.848** | L27 | −0.388 | 0.82 |
| InternVL3 | Reefknot | 905 | 5.205 | 0.80 | 0.20 | L23 | 0.82 | 4.272 (4.130) | **0.821** | L27 | −0.377 | 0.82 |

The top MLP is material in every model and unit and holds its value on held-out data to within 0.15 logits.

![Share by depth](figures/cross_flip_share_by_depth.png)

*Fig 8. Share of the false-yes minus true-no gap written by MLP (top) and attention (bottom) at each relative depth (layer / number of layers). One dominant MLP appears in all three models, at 56% depth for LLaVA and 82% for Qwen and InternVL3.*

![Cumulative share](figures/cross_flip_cumulative.png)

*Fig 9. Cumulative share of the flip gap by relative depth; half of the gap is in place at 0.56 (LLaVA), 0.79 (Qwen) and 0.82 (InternVL3) depth. The curves overshoot 1.0 before the late suppressors bring them back (most visibly in LLaVA, up to ≈ 1.75).*

**Depth curve correlations (Pearson, cumulative-share curves on a common depth grid).**

| | Attribute | Reefknot |
|---|---|---|
| Qwen vs InternVL3 | **0.989** | **0.982** |
| LLaVA vs Qwen | 0.583 | 0.582 |
| LLaVA vs InternVL3 | 0.519 | 0.478 |

Qwen and InternVL3 share a base language model (Qwen2.5 family), so their agreement is inherited, not an independent replication. Independent replication across *different* backbones is LLaVA (Vicuna) against the other two, and there the structure (one dominant MLP, one late suppressor) is shared but the depth is not.

### 7.2 Largest heads (flip contrast)

| Model | Attribute | Reefknot |
|---|---|---|
| LLaVA | L27 H7 +0.418 (14%), L16 H0 +0.248 (8%), L21 H14 +0.107, L30 H31 +0.101, L21 H25 +0.095, L28 H7 +0.078 | L27 H7 +0.239 (11%), L16 H0 +0.147, L26 H3 +0.106, L30 H31 +0.077, L23 H10 −0.064, L17 H2 +0.050 |
| Qwen | L23 H27 +0.457, L26 H22 −0.375, L26 H26 +0.341, L20 H2 −0.316, L23 H25 −0.262, L25 H1 +0.261 | L23 H27 +0.394 (6%), L26 H26 +0.184, L26 H25 +0.180, L25 H17 +0.163, L26 H22 −0.157, L25 H1 +0.146 |
| InternVL3 | L25 H17 +0.402 (5%), L26 H22 −0.328, L26 H26 +0.261, L25 H1 +0.195, L25 H20 −0.183, L20 H2 −0.162 | L26 H22 −0.298, L25 H17 +0.237, L26 H25 +0.199, L25 H20 −0.169, L26 H26 +0.163, L20 H2 −0.153 |

Qwen and InternVL3 share heads (L26 H22 negative, L26 H26 positive, L25 H17, L25 H1, L20 H2), again as expected for a shared base. No single head writes more than 14% of the gap in any model.

### 7.3 Evidence contrasts across models

| Model | Unit | Contrast | False yes | Controls | Gap | Material | Top component | Top (train / held) |
|---|---|---|---|---|---|---|---|---|
| LLaVA | attribute | evidence | 1,207 | 2,460 | −1.067 | 12 | L18 MLP | −0.602 / −0.613 |
| LLaVA | attribute | matched | 1,207 | 2,460 | −0.040 | 7 | L20 MLP | −0.227 / −0.215 |
| LLaVA | Reefknot | evidence | 901 | 1,337 | −0.297 | 5 | L18 MLP | −0.216 / −0.214 |
| LLaVA | Reefknot | matched | 901 | 1,337 | −0.009 | 0 | L20 MLP | +0.034 / +0.045 |
| Qwen | attribute | evidence | 89 | 1,624 | −0.886 | 4 | L22 MLP | −0.674 / −1.030 |
| Qwen | attribute | matched | 88 | 1,414 | −0.046 | 2 | L23 MLP | +0.578 / +0.242 |
| Qwen | Reefknot | evidence | 697 | 1,270 | −1.098 | 6 | L23 MLP | −0.420 / −0.514 |
| Qwen | Reefknot | matched | 697 | 1,270 | −0.011 | 0 | L27 MLP | +0.043 / +0.079 |
| InternVL3 | attribute | evidence | 284 | 1,087 | −2.458 | 11 | L23 MLP | −1.126 / −1.232 |
| InternVL3 | attribute | matched | 284 | 1,087 | −0.078 | 3 | L24 MLP | −0.400 / −0.398 |
| InternVL3 | Reefknot | evidence | 905 | 707 | −0.939 | 6 | L23 MLP | −0.617 / −0.774 |
| InternVL3 | Reefknot | matched | 905 | 707 | −0.009 | 0 | L23 MLP | −0.043 / −0.049 |

---

## 8. Attribute versus relation: same write-out machinery?

Top-20 overlap of components (ranked by absolute logit contribution) between attribute and Reefknot within each model, with hypergeometric p-values (all p < 10⁻⁹; chance overlap 0.4–0.5 components of 20):

| Model | flip | evidence | evidence, matched |
|---|---|---|---|
| LLaVA | **16** (ρ = 0.53) | 14 (0.28) | 11 (0.02) |
| Qwen | **17** (0.35) | 11 (0.09) | 8 (−0.03) |
| InternVL3 | **17** (0.54) | 13 (0.33) | 9 (−0.12) |

(ρ = Spearman correlation of signed logit contributions; the correlation of absolute contributions is 0.70–0.77 on flip.) In LLaVA the overlap holds for object too (attribute–object 17/20, object–Reefknot 16/20 on flip) and for AMBER versus Reefknot relation (16/20).

**Reading.** On the flip contrast, which is dominated by the shared answer-writing MLPs, attribute and relation use essentially the same machinery. The drop on the evidence contrasts is **not** evidence of different circuits: after confidence matching the effects are tiny (|gap| ≤ 0.08 logits) and the top-20 ranking is largely noise. The sample-size check agrees: with more false yes (Qwen attribute 89 → 156, InternVL3 attribute 284 → 443) the flip overlap rises to 19/20.

---

## 9. Is there a hallucination-specific component?

| Model | Attribute: material after matching | Reefknot: material after matching |
|---|---|---|
| LLaVA | 7 (largest L20 MLP −0.227, L18 MLP +0.129, L28 MLP −0.116, L16 H0 −0.103) | **0** |
| Qwen | 2 (L23 MLP, L25 MLP) | **0** |
| InternVL3 | 3 (L24 MLP, L25 MLP, L20 MLP) | **0** |

- For relation, no component distinguishes a false yes from a true yes of equal confidence in any model.
- The attribute residuals are small (≤ 0.4 logits), sit in the late MLP stack (L18–L28 of LLaVA; L23–L25 of Qwen; L20–L25 of InternVL3) and **do not agree across models**; they are most consistent with redistribution within the late MLP stack, not a dedicated hallucination component. The single head that survives matching in LLaVA is **L16 H0** (≈ −0.10; an *ATP* head of interest L16 H15 is a different head, see report 04).
- **Conclusion:** a hallucinated Yes passes through the same Yes/No gate as a genuine Yes; whatever makes the model say yes wrongly acts upstream of the layers DLA can see.

---

## Additional questions answered and observations

**How exact is the decomposition?** Components sum to the model's own Yes−No difference within 0.0175 logits (LLaVA) and 0.016 (Qwen). DLA is bookkeeping, not causation.

**Why is the total gap near zero in the matched contrast?** The evidence-matched contrast equalises the margin by construction. The informative finding is that individual components also stay near zero (attention shares ≤ 0.14).

**What does "L18 writes 85% of the gap" mean?** L18 pushes No-answers down hardest; it does not add a large positive Yes.

**Depth.** LLaVA's writer sits at 56% of depth, Qwen's and InternVL3's at 82%; 16–17 of the top 20 components are shared by Qwen and InternVL3, which share lineage, so this is not two independent confirmations.

**Collection sizes.** About 17,000 LLaVA entries, 14,134 Qwen attribute and relation questions, 7,003 InternVL3.

**What DLA can and cannot say.** It shows which layer writes the final answer, not where an error starts: after matching on confidence nothing at the gate is special to a false yes, so the cause of a weak or strong Yes sits upstream of the gate (reports 04–05).

**Why is the total gap near zero after matching?** Matching on the quantity the components add up to makes the total gap near zero by construction; what is informative is that the individual components also stay near zero (Reefknot: 0 material components in all three models).

**Open caveat.** The gate is at 56% of depth in LLaVA and 82% in Qwen/InternVL3. With one independent family we cannot say whether the shift comes from the language model or the training recipe.

---

## 10. Conclusions

1. **Where the Yes is written is well localised and replicated**: one MLP per model, with a smaller late suppressor, in all three VLMs, for attribute and for relation.
2. **It is not a depth-universal location** (56% vs 82%); any cross-model transfer of a circuit must be by function, not by layer index.
3. **A false yes is a normal yes written with a smaller margin.** DLA cannot tell a hallucination from a correct answer of equal confidence, for relation in any model and (with minor, inconsistent residuals) for attribute.
4. **The mechanism of error is upstream.** DLA only sees direct writes; indirect effects through later layers are invisible to it. This stage hands the problem to attribution patching (report 04) and exact patching (05, 06), which ask what the answer *causally depends on*.
5. **The attribute/relation distinction is not made at the write-out stage**: both use the same machinery (16–17 of 20 components shared).

---

## 11. What is not established

- DLA sees direct effects on the final Yes/No logit only. A component with zero direct effect can still be causally essential (for example by feeding the writer MLP).
- **Treating the RMS as a constant** is exact for the decomposition but means the attribution is not valid for counterfactual changes to earlier layers.
- Qwen attribute has 89 false yes (train); InternVL3 uses a stratified subsample (7,003 of the 14,134 attribute and relation yes/no questions); relation/AMBER only exists for LLaVA; object only for LLaVA. Per-model shares should be compared with these limits in mind.
- The "evidence-matched" analysis conditions on the model's own logit gap. It removes confidence differences by design, so it cannot say whether the *confidence itself* is the signature of a hallucination.
- Shares are computed on the train split and checked on held-out data; held-out agreement is close, but only the main components were compared one by one.
- Several pre-matching profile statements (Figs 2–3, 5–7) are read off plots and flagged as approximate.
- `validate_intern.ipynb` prints a selection of 6,215 questions at the time of its own run while `select_intern.ipynb` stores 7,003; the analysis uses the 7,003 set (7,003 entries in `intern_analysis`).

---

## 12. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| L18 MLP writes 85% of the attribute gap and 95% of Reefknot's (LLaVA) | end deck p4, progress deck | 2.559/3.007 = 0.851; 2.036/2.156 = 0.945 | ✔ |
| L28 MLP suppresses about −0.43 of the gap | both | −1.296/3.007 = −0.431 | ✔ (a fraction of the gap, not logits) |
| Qwen L23 MLP 3.2–5.9 logits (35% attribute, 51% Reefknot) | progress deck | 5.863 (0.347), 3.238 (0.511) | ✔ |
| InternVL3 L23 MLP 6.55 of 7.72 (85%), 4.27 of 5.21 (82%) | both | 6.546/7.722, 4.272/5.205 | ✔ |
| L22 MLP adds 20–25%; L27 MLP subtracts 38–39% (InternVL3) | progress deck | 1.896 (24.6%), 1.051 (20.2%); −2.993 (−38.8%), −1.962 (−37.7%) | ✔ (Reefknot suppressor is 37.7%, rounds to 38) |
| Attention is 40–52% of the gap in LLaVA; MLPs 83–88% in Qwen | progress deck | 0.401–0.519; 0.832–0.876 | ✔ |
| Gate at 82% depth vs 56% | end deck | 0.82; 0.56 | ✔ |
| Qwen/InternVL3 Pearson 0.98–0.99 | progress deck | 0.989, 0.982 | ✔ |
| 16–17 of top 20 shared, in all three models; 19/20 with more false yes | progress deck | 16/17/17; 19/20 (sensitivity runs) | ✔ |
| Evidence matched: Reefknot 0 in all models; attribute 7, 2, 3 | progress deck | 0/0/0; 7/2/3 | ✔ |
| "Exact to under 0.03 logits" | end deck p4 | 0.0175 (LLaVA), 0.016 (Qwen), 0.012–0.015 (validation runs) | ✔ |
| "Matched on confidence: Reefknot has no material component in any model" | end deck | 0/0/0 | ✔ |
| LLaVA evidence-matched MLP gap within ≈ 0.25 | progress deck | largest wiggle −0.227 (L20, attribute) | ✔ |

No contradictions. The progress deck's statement that MLPs make up "83 to 88 percent" is for Qwen only.

---

## 13. Source files

| Item | Location |
|---|---|
| LLaVA collection, validation, analysis | `notebooks/03_dla/llava/{collect_llava,validate_llava,llava_analysis}.ipynb` (Kaggle `dla-llava`, `dla-llava-analysis`) |
| Qwen collection, validation, analysis | `notebooks/03_dla/qwen/{collect_qwen,validate_qwen,qwen_analysis}.ipynb` (`dla-qwen`, `dla-qwen-analysis`) |
| InternVL3 selection, validation, analysis | `notebooks/03_dla/intern/{select_intern,validate_intern,intern_analysis}.ipynb` (`dla-intern-selection`, `dla-intern`, `dla-intern-analysis`) |
| Cross-model comparison | `notebooks/03_dla/cross_model_dla_comparison.ipynb` (`dla-cross-model`) |
| Figures here | `figures/` (Figs 2–9 extracted from notebook outputs; Fig 1 drawn from `flip_summary`) |
| Raw per-component effects, shortlists | Kaggle datasets above (`effects.json`, `shortlist.json`); **not in this repository** |
