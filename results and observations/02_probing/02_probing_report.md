# 02 · Stage 1 — Linear probing: is a hallucination readable from LLaVA's hidden states?

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 1 of 4).
**Model:** `llava-hf/llava-1.5-7b-hf` (32 layers, hidden size 4096). **Data:** AMBER (attribute, relation), Reefknot (relation), POPE (object), yes/no questions only.
**Notebooks:** `notebooks/02_probing/` — `labels`, `features`, `baselines`, `probes`, `robustness`, `results`, `transfer` (the final pipeline) and `linear_probing` (the earlier, superseded attempt). Cached hidden states come from `00_caching/llava_question_aware_cache`.
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Setup · 3 Labels and data · 4 Baselines · 5 Probe results · 6 Layer curves · 7 Robustness (bootstrap, permutation) · 8 Cross-benchmark transfer · 9 The earlier attempt that failed · 10 Conclusions · 11 What is not established · 12 Reconciliation with the end-evaluation deck · 13 Source files

---

## 0. Summary

- **Hallucinated "yes" answers are linearly readable.** A logistic-regression probe on the last prompt token (p1) or the mean of the question tokens (p2) separates a *false yes* from a *true yes* with test AUROC **0.87–0.94** (attribute 0.94, object 0.91, relation 0.88–0.91 on all relation data, 0.87–0.89 on Reefknot). Every probe beats a 25-permutation null by a wide margin (null mean ≈ 0.50, 95th percentile 0.53–0.66).
- **But most of what the probe reads is the question, not the image.** A text-only TF-IDF classifier on the question gets 0.77 (object), 0.88 (attribute), 0.83–0.85 (relation). The probe's gain over text is only **+0.14 (object), +0.06 (attribute), +0.05 to +0.06 (relation)**. A classifier on the frozen vision encoder alone is at chance (0.50–0.52). The question tokens alone already give about 0.87 at layer 0, before the model has computed anything.
- **The probe beats the model's own confidence for attribute and relation, but not for object.** Yes/No logit-gap AUROC is 0.71 (attribute) and 0.56–0.59 (relation), far below the probe. For object it is 0.89, the same as the probe (CIs overlap).
- **The signal is there from layer 1 and plateaus at layers 10–25.** Validation-selected layers are 10–25 (one exception, AMBER-relation p2 at layer 5), but the curves are flat after about layer 12–15; layer 0 of p1 is exactly 0.5 as it should be (the last-token embedding is identical across questions).
- **Probes do not transfer across benchmarks.** AMBER→Reefknot and Reefknot→AMBER relation probes fall to 0.48–0.56 AUROC against within-source 0.86–0.97. The probes learn benchmark-specific question statistics.
- **Truth is more image-grounded than error.** Probing the ground-truth answer (yes vs no, target A) gives a larger gain over text (object 0.98 vs 0.81 text) than probing the error does.
- **Verdict:** "readable is not used". Stage 1 shows that information about errors exists but cannot say what the model uses. It motivates the causal stages (DLA/ATP, patching, circuit tests).

![Probe vs baselines](figures/fig01_probe_vs_baselines.png)

*Fig 1. Test AUROC for the error target (false yes vs true yes) per group: best probe (higher of p1/p2 at its validation-selected layer), text-only baseline, the model's own Yes−No logit gap, and a vision-encoder-only baseline. Values from `baselines`, `probes` and `robustness` outputs.*

---

## 1. Questions asked and answered

| # | Question | Answer | Where |
|---|---|---|---|
| Q1 | Can a linear probe on LLaVA's hidden states tell a false yes from a true yes? | **Yes.** Test AUROC 0.87–0.94 (95% image-level bootstrap CIs in §5); permutation null ≈ 0.50 (p = 1/26 = 0.0385 is the minimum with 25 permutations; every permuted run fell below the observed value). | §5, §7 |
| Q2 | Is the probe reading the image, or just the question? | **Mostly the question.** Text-only TF-IDF reaches 0.77–0.88; vision-encoder-only is at chance (0.50–0.52). The probe adds only +0.05 to +0.14 AUROC over text. | §4, §5 |
| Q3 | Is the probe better than the model's own confidence (Yes−No logit gap)? | **Attribute and relation: yes by a wide margin (0.94 vs 0.71, 0.88–0.91 vs 0.56). Object: no** (0.91 vs 0.89, overlapping CIs). | §4, §5 |
| Q4 | At which layers is the error readable? | From **layer 1** for p1 (≈ 0.8 AUROC already for attribute/relation) and from **layer 0** for p2 (question tokens). Plateau from about layers 10–15. Best layers (chosen on validation) 10–25 for 9 of the 10 group/feature probes (the exception is AMBER-relation p2, layer 5). | §6 |
| Q5 | Does a probe trained on one relation benchmark work on the other? | **No.** 0.48–0.56 AUROC (CIs include 0.5), versus 0.86–0.97 within source. | §8 |
| Q6 | Is the signal specific to hallucination, or does the model also encode whether the answer should be yes? | Both. Ground-truth (target A) is readable with AUROC 0.92–0.98 and the gain over text is larger than for errors. | §5.1 |
| Q7 | Did an earlier, simpler probe (pooled image states, all questions) work? | **No.** It sat at 0.47–0.63 balanced accuracy, close to its label-shuffle null. | §9 |
| Q8 | Does reading imply using? | **Not tested here.** This is what Stages 2–4 address. | §10 |

---

## 2. Setup

```mermaid
flowchart LR
    C["Question-aware cache (00_caching)<br/>per question: p1, p2, pooled image states,<br/>vision-encoder embedding, answer logits"] --> L["labels: parse answer,<br/>false_yes / false_no, image-disjoint split"]
    C --> F["features: 33x4096 per question,<br/>p1 and p2 (probe_features_*)"]
    L --> B["baselines: majority, source,<br/>text TF-IDF, vision encoder, logit gap"]
    F --> P["probes: 33-layer sweep, 660 fits,<br/>layer chosen on validation"]
    B --> R
    P --> R["robustness: bootstrap CI over images,<br/>25-permutation null incl. layer search"]
    P --> T["results: layer curves with CI"]
    P --> X["transfer: AMBER to Reefknot and back"]
```

**Features (cached by `llava_question_aware_cache`, the prompt is the bare question).**

| Name | Definition | Shape per question |
|---|---|---|
| **p1** | hidden state at the **last prompt token** (the position that predicts Yes/No), all 33 layers (embedding + 32 blocks) | 33 × 4096 |
| **p2** | **mean hidden state over the question tokens** (span located by diffing against an empty-question prompt), all 33 layers | 33 × 4096 |
| image pool | mean hidden state over the image-token positions | 33 × 4096 |
| encoder embedding | mean of the frozen CLIP-ViT patch embeddings (used for the vision baseline) | 1 × 1024 |
| answer logits | logits at the last position | 32064 |

Cache checks (from the caching notebooks): the cached `answer_logits` agree with the final layer of p1 pushed through `lm_head` to a maximum absolute error of 0.016; the question span decodes to the exact question for 50 of 50 checked questions and 0 span mismatches over the full relation cache; pooled image states match the older cache with minimum cosine 1.00000; layer-0 p1 is identical across questions.

**Probe.** `StandardScaler` + `LogisticRegression(class_weight="balanced", C=0.01, max_iter=3000)`, with an automatic retry at C = 0.001 and 6000 iterations if not converged. All 660 fits (5 groups × 2 features × 2 targets × 33 layers) converged. The **layer is selected on validation balanced accuracy and test metrics are reported at that layer**.

**Targets.**

| Target | Rows used | Positive class |
|---|---|---|
| **A** (truth) | all questions of the group | ground truth is "yes" |
| **B** (error) | only questions the model answered **yes** | the yes is false (ground truth is "no") |

Target B is the one that matters for hallucination: it asks "given that the model said yes, can we tell if it was wrong?".

**Groups.** `attribute` (AMBER), `object` (POPE), `relation_all`, `relation_amber`, `relation_reefknot`.

---

## 3. Labels and data

### 3.1 Labelling (`labels.ipynb`)

- Answers are parsed from the generated token. Of 17,134 cached yes/no questions, **8 are unparseable** ("There", "In") and dropped, leaving **17,126 labelled questions**. The Yes and No token ids are 3869 and 1939 in all three caches (purity 1.0).
- Counts per type match the question file exactly: attribute 7,628 (7,620 after parsing), object 3,000, relation 6,506; no missing or duplicated question ids.
- Agreement with the earlier (v2) labels: 12,864 shared questions, agreement 0.99984 (2 differences).
- Splits are **by image** (`vlm-splits`), so no image appears in two splits. 358 multiple-choice Reefknot rows from the v2 generation are carried in the label file but not used here.

### 3.2 Model behaviour on the probing data

| Group | n | Accuracy | False-yes rate (truth = no) | False-no rate (truth = yes) | Yes answers (true / false) | False share among yes |
|---|---|---|---|---|---|---|
| Attribute (AMBER) | 7,620 | 0.734 | 0.456 | 0.076 | 3,522 / 1,736 | 0.33 |
| Object (POPE) | 3,000 | 0.894 | 0.129 | 0.083 | 1,375 / 194 | 0.12 |
| Relation, AMBER | 1,664 | 0.718 | 0.210 | 0.332 | 651 / 145 | 0.18 |
| Relation, Reefknot | 4,842 | 0.630 | 0.530 | 0.211 | 1,911 / 1,283 | 0.40 |

(Computed from the cross-tabulation printed in `labels.ipynb`.) Object errors are rare, so the object error probe works with only 194 false yes in total and 232 test rows. The truth labels are balanced for attribute (50/50), object (50/50) and Reefknot (50/50); AMBER relation is 41% no / 59% yes.

### 3.3 Data hygiene

- **Image duplicates across benchmarks:** the vision-encoder embeddings show 5 POPE–Reefknot image pairs with cosine > 0.98 (0.988–0.997, e.g. COCO_val2014_000000352895 ≈ Reefknot 2400897) and none for POPE–AMBER or AMBER–Reefknot. This is a minor leak risk only for the cross-benchmark analysis and is flagged in `duplicate_image_flags.json`.
- **Layer 0:** p1 at layer 0 is identical across all questions (verified within and across types), so any probe on it must score exactly 0.5, which it does (§6).

---

## 4. Baselines (`baselines.ipynb`)

All baselines are logistic regressions (balanced class weights) trained on the training split and evaluated on val and test, except the logit gap, which needs no training.

| Baseline | Input |
|---|---|
| majority | predicts the majority class (balanced accuracy 0.5 by definition; its share is reported separately) |
| source | one-hot of the source dataset |
| **text** | TF-IDF (1–2-grams, `min_df=2`, 5,000 features) of the question text |
| **vision encoder** | mean frozen-CLIP patch embedding of the image (standardised) |
| **logit gap** | $\Delta = \text{logit}(\text{Yes}) - \text{logit}(\text{No})$ at the answer position, scored as AUROC (direction-free, $\max(\text{AUC}, 1-\text{AUC})$) |

### 4.1 Target B (false yes vs true yes), test AUROC

| Group | Text | Vision encoder | Logit gap | Source | Majority share (test) |
|---|---|---|---|---|---|
| Attribute | 0.8778 | 0.5199 | 0.7113 | 0.5000 | 0.669 |
| Object | 0.7669 | 0.5052 | 0.8874 | 0.5000 | 0.884 |
| Relation (all) | 0.8542 | 0.4957 | 0.5609 | 0.6018 | 0.657 |
| Relation (AMBER) | 0.8428 | 0.5170 | 0.6929 | 0.5000 | 0.884 |
| Relation (Reefknot) | 0.8305 | 0.5058 | 0.5948 | 0.5000 | 0.599 |

### 4.2 Target A (truth), test AUROC

| Group | Text | Vision encoder | Source |
|---|---|---|---|
| Attribute | 0.8752 | 0.5000 | 0.5000 |
| Object | 0.8054 | 0.5000 | 0.5000 |
| Relation (all) | 0.8483 | 0.5251 | 0.5399 |
| Relation (AMBER) | 0.7290 | 0.5559 | 0.5000 |
| Relation (Reefknot) | 0.8851 | 0.5000 | 0.5000 |

### 4.3 What the baselines say

1. **Question wording carries a lot of the label.** A bag of n-grams of the question predicts both truth and false-yes with AUROC 0.73–0.89. This is a benchmark property (AMBER and Reefknot templates, and which objects/relations are asked about, correlate with the answer) and is the main caveat for everything that follows.
2. **A frozen image embedding alone is useless** (0.50–0.56). The signal is not a global "this image is hard" property.
3. **The model's logit gap is informative only where errors are confidently wrong.** It is strong for object (0.89) and weak for relation (0.56–0.59), meaning relation false yeses are made with the same confidence as true yeses.
4. A source-only baseline reaches 0.60 AUROC for relation target B (Reefknot has more false yeses than AMBER), a warning to analyse relation per source as well as pooled.

---

## 5. Probe results (`probes.ipynb`, `robustness.ipynb`)

### 5.1 Best layer per group, validation-selected (test metrics)

**Target B (false yes vs true yes).** Bootstrap CIs resample **test images**, not rows (1,000 draws).

| Group | Feature | Layer | Test bal. acc | Test AUROC | 95% CI (AUROC) | Test images / rows |
|---|---|---|---|---|---|---|
| Attribute | p1 | 18 | 0.8708 | **0.9405** | [0.919, 0.958] | 152 / 791 |
| Attribute | p2 | 25 | 0.8356 | 0.9319 | [0.911, 0.950] | 152 / 791 |
| Object | p1 | 10 | 0.8065 | 0.8835 | [0.817, 0.943] | 75 / 232 |
| Object | p2 | 12 | 0.7758 | **0.9077** | [0.861, 0.951] | 75 / 232 |
| Relation (all) | p1 | 14 | 0.7906 | 0.8804 | [0.850, 0.906] | 406 / 600 |
| Relation (all) | p2 | 14 | 0.8308 | **0.9138** | [0.888, 0.938] | 406 / 600 |
| Relation (AMBER) | p1 | 25 | 0.9176 | 0.9680 | [0.927, 0.995] | 112 / 121 |
| Relation (AMBER) | p2 | 5 | 0.7700 | 0.8625 | [0.703, 0.968] | 112 / 121 |
| Relation (Reefknot) | p1 | 14 | 0.7879 | 0.8685 | [0.836, 0.896] | 294 / 479 |
| Relation (Reefknot) | p2 | 16 | 0.8079 | **0.8877** | [0.858, 0.917] | 294 / 479 |

**Target A (ground truth yes vs no).**

| Group | p1 layer / AUROC | p2 layer / AUROC | Best minus text |
|---|---|---|---|
| Attribute | 19 / **0.9620** | 24 / 0.9584 | +0.087 |
| Object | 14 / **0.9784** | 13 / 0.9770 | +0.173 |
| Relation (all) | 18 / 0.9167 | 15 / **0.9330** | +0.085 |
| Relation (AMBER) | 24 / **0.9829** | 17 / 0.9727 | +0.254 |
| Relation (Reefknot) | 11 / 0.8942 | 14 / **0.9219** | +0.037 |

### 5.2 Gain over the baselines (error target)

| Group | Best probe | Text | Gain over text | Logit gap | Gain over logit gap |
|---|---|---|---|---|---|
| Object | 0.908 | 0.767 | **+0.141** | 0.887 | +0.020 (CIs overlap) |
| Attribute | 0.941 | 0.878 | **+0.063** | 0.711 | +0.230 |
| Relation (all) | 0.914 | 0.854 | +0.060 | 0.561 | +0.353 |
| Relation (Reefknot) | 0.888 | 0.831 | +0.057 | 0.595 | +0.293 |
| Relation (AMBER) | 0.968 | 0.843 | +0.125 (n = 121, wide CI) | 0.693 | +0.275 |

### 5.3 Observations

1. **High but mostly text-explained.** Over text, the error probe gains +0.06 (attribute, relation) and +0.14 (object). No confidence interval was computed for the probe-minus-text difference itself, so small gains (+0.05 to +0.06) should be read as indicative. Fig 1 summarises this.
2. **Truth is better grounded than error.** The probe's lead over text is larger when decoding the ground truth (object +0.17, AMBER relation +0.25) than when decoding the error, which suggests the model's states carry some "is it there?" information beyond question wording (the vision-encoder-only baseline is at chance for this target too) that is only partly reflected in its errors.
3. **p1 versus p2.** The last-token (p1) probe is best for attribute; the question-mean (p2) probe is best for object and Reefknot. p2 is already strong at layer 0 and cannot contain image information there, so its strength is largely lexical. This is the single clearest sign that the error probes partly read the question.
4. **Object probe equals the logit gap.** For object the model's own Yes/No margin is as good a detector (0.887) as the probe (0.88–0.91); the probe offers no extra detection power over the output.
5. **AMBER relation is tiny** (121 test yes-answers, 145 false yes in total): its 0.97 should be read with its [0.93, 0.995] interval, and the p2 variant (0.86, L5) is unstable, which is visible in the layer curve.

---

## 6. Layer curves with confidence bands (`results.ipynb`)

Every layer (0–32) was fitted for each group, with 500-draw image-level bootstrap bands on the test AUROC; text, vision-encoder and logit-gap baselines are overlaid.

![Attribute](figures/fig02_layerwise_attribute.png)

*Fig 2. Attribute (AMBER). p2 (question mean) is at ≈ 0.87 already at layer 0, level with the text baseline (grey dashed, 0.878). p1 jumps from 0.5 at layer 0 to ≈ 0.80 at layer 1 and rises to the 0.94 plateau by layer ≈ 15. The vision baseline (green) and logit gap (purple, 0.71) are far below.*

![Object](figures/fig03_layerwise_object.png)

*Fig 3. Object (POPE). Both probes plateau around 0.90–0.92 from layer ≈ 10 on, inside the large bootstrap band (232 test rows) and level with the logit gap (0.887). p2 starts near 0.76 at layer 0, equal to the text baseline.*

![Relation all](figures/fig04a_layerwise_relation_all.png)

*Fig 4a. Relation, AMBER and Reefknot pooled. p2 is ≈ 0.88 at layer 0 (above the text baseline 0.854) and peaks at ≈ 0.91 at layers 12–14; p1 reaches 0.88 by layer ≈ 12 and stays there. The logit gap is only 0.56.*

![Relation AMBER](figures/fig04b_layerwise_relation_amber.png)

*Fig 4b. Relation, AMBER only (121 test rows): wide bands; p1 climbs to ≈ 0.97 at layers 16–18 and drifts to ≈ 0.95; p2 degrades after layer ≈ 18.*

![Relation Reefknot](figures/fig04c_layerwise_relation_reefknot.png)

*Fig 4c. Relation, Reefknot only. p2 starts at ≈ 0.89 at layer 0 (above the text baseline of 0.83) and peaks at ≈ 0.90 at layers 12–14, then slowly declines to ≈ 0.87; p1 rises from 0.80 (layer 1) to 0.89 at layer 12.*

**Reading the curves (values are read off the plots unless a table gives them).**

- p1 is exactly 0.5 at layer 0 in every group, as it must be (the embedding of the final prompt token is the same for every question). It jumps to 0.7–0.8 at layer 1 and then rises slowly: **the last-token position acquires the error signal almost immediately** (a plausible reading is that attention in the first layers copies question information to it, but this report does not test that), rather than through a late "decision" computation.
- p2 starts high (0.76 for object; ≈ 0.87–0.89 for attribute and relation) at layer 0, confirming that lexical content alone suffices for most of the score.
- **No sharp transition at any layer.** After about layer 10–15 the curves are flat or drift down by 0.01–0.04. The validation-selected "best layers" (10–25) are therefore within a flat plateau and should not be over-interpreted as the location of the computation.
- The latter half of the network does not make errors more readable than the middle layers do.

---

## 7. Robustness

### 7.1 Image-grouped bootstrap

Test rows from the same image are resampled together (1,000 draws in `robustness`, 500 in `results`). CIs are reported in §5.1. The narrowest are for attribute (about ±0.02) and Reefknot (about ±0.03); the widest for object (±0.06–0.07) and AMBER relation (±0.07 to ±0.13).

### 7.2 Permutation null that includes layer selection

For each group and feature, the training labels (target B) were shuffled 25 times; for each permutation the **whole 33-layer sweep and validation-based layer selection were repeated**, and the test AUROC at the selected layer was recorded. This guards against the layer-selection bias (best of 33 layers).

| Group | Feature | Observed | Null mean | Null 95th pct. | p |
|---|---|---|---|---|---|
| Attribute | p1 | 0.9405 | 0.505 | 0.548 | 0.0385 |
| Attribute | p2 | 0.9319 | 0.511 | 0.553 | 0.0385 |
| Object | p1 | 0.8835 | 0.494 | 0.590 | 0.0385 |
| Object | p2 | 0.9077 | 0.469 | 0.540 | 0.0385 |
| Relation (all) | p1 | 0.8804 | 0.506 | 0.553 | 0.0385 |
| Relation (all) | p2 | 0.9138 | 0.507 | 0.534 | 0.0385 |
| Relation (AMBER) | p1 | 0.9680 | 0.502 | 0.629 | 0.0385 |
| Relation (AMBER) | p2 | 0.8625 | 0.484 | 0.663 | 0.0385 |
| Relation (Reefknot) | p1 | 0.8685 | 0.500 | 0.533 | 0.0385 |
| Relation (Reefknot) | p2 | 0.8877 | 0.504 | 0.541 | 0.0385 |

p = (1 + #null ≥ observed)/(1 + 25) = 1/26 = 0.0385 is the smallest p-value obtainable with 25 permutations, which every group achieves: **no permuted run came close to the observed AUROC** (null maxima are well below it in every row; the largest null 95th percentiles occur for the small AMBER relation set). The permutation test shows the signal is real; it does *not* say the signal is non-lexical (that is the baseline comparison in §4).

---

## 8. Cross-benchmark transfer (`transfer.ipynb`)

The relation error probe (target B) is trained on one benchmark's yes-answers (train split, at the layer chosen for its source) and tested on the other's test split.

| Train → test | Feature (layer) | Transfer AUROC [95% CI] | Within-source AUROC | Target-benchmark text baseline | Vision baseline |
|---|---|---|---|---|---|
| AMBER → Reefknot | p1 (25) | 0.537 [0.499, 0.574] | 0.968 | 0.831 | 0.506 |
| AMBER → Reefknot | p2 (5) | 0.476 [0.442, 0.509] | 0.863 | 0.831 | 0.506 |
| Reefknot → AMBER | p1 (14) | 0.534 [0.335, 0.718] | 0.869 | 0.843 | 0.517 |
| Reefknot → AMBER | p2 (16) | 0.561 [0.401, 0.711] | 0.888 | 0.843 | 0.517 |

![Transfer](figures/fig07_cross_benchmark_transfer.png)

*Fig 7. Within-source versus cross-benchmark AUROC. Every transfer interval includes 0.5.*

**Interpretation.** The probes lose essentially all of their power when the benchmark changes. A direction that tracked "the model is hallucinating a relation" in a benchmark-independent way would transfer; these do not. This is consistent with probes that exploit benchmark-specific question and object statistics (the text baselines show how strong those are); a second hypothesis, that the two benchmarks build their negative relations differently, was not tested. Image duplicates are not the explanation (only 5 POPE–Reefknot pairs overlap, none between AMBER and Reefknot).

---

## 9. The earlier attempt that failed (`linear_probing.ipynb`)

The first probing notebook is kept for the record; it motivated the redesign above.

| | Early attempt | Final pipeline |
|---|---|---|
| Features | pooled hidden state **over image tokens** (from the first, question-agnostic cache), one vector per layer | p1 (last token) and p2 (question mean) from the question-aware cache |
| Target | "hallucinated" = answer incorrect (false yes **and** false no), all questions | A: truth; B: false yes among yes answers |
| Rows | 13,222 (attribute 7,620, object 3,000, relation 2,602); 9,251 / 2,002 / 1,969 train / val / test | 17,126 |
| Probe | liblinear logistic regression, validation balanced accuracy | as in §2, AUROC and CIs |

**Result.** Validation balanced accuracy stayed at **0.47–0.53 for object, 0.51–0.56 for attribute, 0.54–0.64 for relation** at all layers (peak 0.64 for relation at layer 18). The 10-resample bootstrap versus label-permutation check at layers 0, 4, 10, 14, 18, 22, 28, 32 (read off Fig 6) showed the object probe within noise of its null (≈ 0.50), attribute about 0.02–0.04 above it and relation about 0.05–0.08 above.

![Early probe accuracy](figures/fig05_early_pooled_probe_by_layer.png)

*Fig 5. Early attempt: validation balanced accuracy per layer for the image-pooled probe. Object sits at chance.*

![Early robustness](figures/fig06_early_pooled_probe_robustness.png)

*Fig 6. Early attempt: probe (solid, ±1 s.d. over bootstrap resamples) versus label-permutation null (dotted). Object is indistinguishable from the null (≈ 0.50); attribute is about 0.02–0.04 above it; relation about 0.05–0.08 above (values read off the plot).*

**Why it failed (what the final design changed).**
1. The pooled **image** states come from positions that precede the question in the prompt, so under causal attention they cannot depend on the question and cannot encode whether *this question's* answer is wrong. The relevant state sits at the question and answer-prediction positions (p2, p1).
2. Mixing false yes and false no in one target blurs two different error types; the final design probes false yes (the dominant error and the one the later stages study).
3. Object errors were only 319 in 3,000 (10.6%), too few for a stable balanced-accuracy estimate on the validation split.

---

## Additional questions answered and observations

**How were the probes built?** Standardised features, class-weighted loss, balanced scores, an image-disjoint train/validation/test split (no k-fold cross-validation was run, so the deck's "grouped cross-validation" wording should read "image-disjoint split"); bootstrap intervals resample images, not rows. An earlier version with pooled image features and partly wrong labels was redone.

**Headline comparison (probe / text-only / logit gap, AUROC).** Object 0.91 / 0.77 / 0.89 (probe gain over text +0.14); attribute 0.94 / 0.88 / 0.71 (+0.06); relation 0.89 / 0.83 / 0.59 (+0.057). The vision encoder alone is ≈ 0.52 / 0.50, and question tokens at layer 0 already give 0.87.

**Shape of the layer curves (plateau levels read from the figures).** For attribute, probe 1 starts at 0.5, jumps to ≈ 0.8 at layer 1 and reaches ≈ 0.94 by layer 15. For relation, probe 1 peaks at ≈ 0.89 near layer 12 and drifts to ≈ 0.85.

**Why is 0.94 not strong evidence of an image-based mechanism?** Most of what the probe reads is the question, and readable is not used; only causal tests (reports 05–06) show use.

**Why is the logit gap weaker for attribute and relation?** The model's own margin is often confidently wrong on these types, so it carries less signal than the hidden state.

**Why is p1 exactly 0.5 at layer 0?** The last prompt token is identical across questions at layer 0, so a probe on it cannot beat chance; the jump to ≈ 0.8 at layer 1 is the first layer in which the last position has read the question.

**What do the baselines show?** The text-only classifier uses only the question, the vision-encoder baseline only frozen image features, and the logit gap the model's own confidence. Attribute and relation errors are not predicted by the model's confidence (0.71 and 0.59): they are confident errors.

**Relation.** The relation probe never clears the text baseline by much (gain +0.057), so the model's insides add little over the question for relation; this matches the later absence of any component-level relation signature (reports 03–05).

---

## 10. Conclusions

1. **Hallucination is decodable, but decodability is cheap.** A linear probe separates false yeses from true yeses with AUROC 0.87–0.94, yet a text-only classifier already gets 0.77–0.88 and the question-token mean gives ≈ 0.87 at layer 0. The incremental, image-dependent signal is small (+0.05 to +0.14).
2. **The model's output confidence is not where the information is for attribute and relation errors.** The logit gap detects object errors almost as well as the probe, but not attribute (0.71) or relation (0.56–0.59) errors. These two types need a mechanism beyond "the model was unsure".
3. **There is no privileged layer.** The error signal is present from layer 1 and is flat from the mid-network on, so probing cannot localise a circuit. This is the reason for the causal stages: direct logit attribution and attribution patching (Stages 2A/2B), activation and path patching (Stage 3) and circuit tests (Stage 4).
4. **The probes are benchmark-specific** (transfer 0.48–0.56), so a probe-based hallucination detector trained on one relation benchmark should not be expected to generalise.
5. **Interpretation boundary.** "Readable is not used": probes show information content only; they do not show that the model's computation uses it. Everything about *which components write or use* the answer is in reports 03–06.

---

## 11. What is not established

- Probes were trained at **one regularisation setting** (C = 0.01, with a fallback) with a single train/val/test split by image; there is no repeated-split or seed analysis, and the bootstrap only resamples the test images.
- The text baseline is a **TF-IDF logistic regression**, not the strongest possible text-only model. A stronger language-only baseline (for example the same LLaVA with a blank or noise image) would give a tighter bound on how much is lexical and was not run in this stage. The reported gains over text are therefore, if anything, optimistic.
- **Only false yes** is probed. False no, and errors on free-form or multiple-choice answers, are not analysed here.
- The AMBER relation group (121 test yes-answers) and the object group (232) are small; differences of a few points between p1 and p2 on them are not reliable.
- The permutation null uses 25 shuffles, so the reported p = 0.0385 is a floor, not an estimate of how small the true p is.
- The probe layers selected on validation (10–25) should not be read as the *location* of hallucination: the curves are flat.
- The deck's plateau values are rounded and mix p1/p2 (see §12).
- The raw sweep files (`layer_sweep.json`, `best_layer_summary.json`, `bootstrap_ci.json`, `permutation_null.json`, `transfer_results.json`, `layer_curve_with_ci.json`) live in the Kaggle datasets listed in §13 and are **not in this repository**; the numbers in this report come from the printed notebook outputs.

---

## 12. Reconciliation with the end-evaluation deck (page 3)

| Deck statement | Verified against | Status |
|---|---|---|
| Object probe 0.91, text 0.77, logit gap 0.89, gain +0.14 | Object B: p2 0.9077, text 0.7669, logit gap 0.8874 | ✔ matches (p2 value) |
| Attribute probe 0.94, text 0.88, logit gap 0.71, gain +0.06 | Attribute B: p1 0.9405, text 0.8778, logit gap 0.7113 | ✔ matches (p1 value) |
| Relation probe 0.88, text 0.83, logit gap 0.59, gain +0.05 | Reefknot B: probe 0.8685 (p1) / 0.8877 (p2), text 0.8305, logit gap 0.5948; pooled relation: probe 0.880 (p1) / 0.914 (p2), text 0.854, logit gap 0.561 | ✔ approximately; the relation row is the Reefknot subset, the gain is +0.04 (p1) to +0.06 (p2) |
| "Probes on p1 and p2 at all 33 layers" | `probes.ipynb`, 33 layers × 2 features | ✔ |
| "Test AUROC with grouped CV and bootstrap bands" | Image-disjoint train/val/test split, **image-level bootstrap**; no k-fold CV was run | ⚠ wording: replace "grouped CV" by "image-disjoint split" |
| "Errors are readable from layer 1" | p1 at layer 1 ≈ 0.7–0.8 AUROC (plots); layer 0 exactly 0.5 | ✔ |
| "The question tokens alone give 0.87 at layer 0" | p2 at layer 0 (plots): attribute ≈ 0.87, relation ≈ 0.88–0.89, object ≈ 0.76 | ✔ for attribute and relation, not for object (≈ 0.76); values read off the plots |
| "Plateau values, approximate" | — | ✔ the table is rounded |
| "Readable is not used" | not testable by probing | claim carried by Stages 2–4 |

No numeric contradiction was found. One caution for the deck: the 0.87 statement is for attribute and relation only.

---

## 13. Source files

| Item | Location |
|---|---|
| Labels | `notebooks/02_probing/labels.ipynb` (writes Kaggle `vlm-labeled-examples` v3) |
| Features | `notebooks/02_probing/features.ipynb` (writes `probe-features-{attribute,object,relation}`: p1, p2, image features; about 7 GB) |
| Baselines | `notebooks/02_probing/baselines.ipynb` (`probe-baselines`: `baseline_results.json`, `duplicate_image_flags.json`) |
| Layer sweep and best layers | `notebooks/02_probing/probes.ipynb` (`probe-results`: `layer_sweep.json`, `best_layer_summary.json`) |
| Bootstrap and permutation | `notebooks/02_probing/robustness.ipynb` (`probe-robustness`) |
| Layer curves and plots | `notebooks/02_probing/results.ipynb` (`probe-layer-curves`) |
| Cross-benchmark transfer | `notebooks/02_probing/transfer.ipynb` (`probe-transfer`) |
| Earlier pooled-image attempt | `notebooks/02_probing/linear_probing.ipynb` (`vlm-probing-results`) |
| Cache that feeds this stage | `notebooks/00_caching/llava_question_aware_cache.ipynb` |
| Figures here | `figures/` (Figs 2–6 extracted from notebook outputs; Figs 1 and 7 drawn from the printed numbers) |
