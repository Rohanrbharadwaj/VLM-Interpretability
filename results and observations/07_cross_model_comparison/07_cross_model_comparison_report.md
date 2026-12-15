# 07 · Stage 4B/4C — Confabulation vs misinterpretation, intervention selectivity, and do the three error types share a circuit?

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 4, parts B and C).
**Models:** LLaVA-1.5-7B and Qwen2.5-VL-7B (InternVL3-8B was not attached to these notebooks). **Data:** AMBER (attribute, relation), Reefknot (relation), POPE (object, LLaVA only).
**Notebooks:** `notebooks/07_cross_model_comparison/` — `hallucination_modes`, `hallucination_mode_robustness`, `mode_references_llava`, `mode_references_qwen`, `mode_references_analysis`, `label_audit`, `intervention_selectivity`.
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Definitions · 3 Mode shares · 4 Mode and the strength of the wrong Yes · 5 How robust is the mode label? · 6 Which attribute words are robust? · 7 Do the two models agree? · 8 Label audit · 9 Intervention selectivity · 10 Do the three error types share a circuit? · 11 Conclusions · 12 Not established · 13 Reconciliation with the decks · 14 Source files

---

## 0. Summary

- **Question.** Is a false yes a *confabulation* (the model would have said Yes anyway; the image contributes nothing) or a *misinterpretation* (the image itself pushes the answer to Yes)? The notebooks call these **prior-only** and **image-driven** (image-flipped + image-amplified). We use the confabulation / misinterpretation wording in this report as our reading of those labels.
- **The two models differ strongly.** LLaVA's false yes are mostly confabulations: prior-only is 54% of attribute, 66% of object, 95% (AMBER) and 84% (Reefknot) of relation false yes. Qwen's are mostly misinterpretations: 82% of attribute and 80% of Reefknot false yes are image-driven (prior-only 11% and 18%).
- **The label mostly reports how strong the wrong Yes is.** In LLaVA attribute the prior-only share falls from **0.96** (weakest third of false yes) to **0.64** to **0.02** (strongest third) while image-amplified rises from **0.00** to **0.21** to **0.85**. Qwen's image-amplified share rises with strength too (attribute 0.11 → 0.35 → 0.63, relation 0.00 → 0.24 → 0.60); its weak Yes are *image-flipped*, not prior-only. **Exception:** LLaVA relation stays **0.73–0.99** prior-only at every strength.
- **Therefore mode counts alone cannot separate confabulation from misinterpretation.** The prior-only share also depends on the threshold (LLaVA all false yes: 0.41 at τ = 0.5, 0.68 at τ = 1, 0.86 at τ = 2 logits) and on the reference run (LLaVA attribute prior-only ranges 0.31–0.64 over six references; Qwen 0.00–0.32).
- **Some words are robust.** In LLaVA, *black* and *white* are prior-only under all six references (0.58–0.89 and 0.58–0.82); *gloomy* is image-driven under all six (prior-only 0.15–0.32).
- **The two models agree on the mode of few questions.** On the 919 questions both get wrong, mode agreement is 0.24 (κ = 0.057, permutation null 0.020) and the correlation of the visual contribution V is 0.16.
- **Edits to the circuit do not separate the modes.** The AUC of the post-edit Yes margin for ranking true yes above image-driven false yes moves from 0.485 (chance) to at most **0.62** (LLaVA, ablate M2 + L28 ×2); for Qwen no edit raises it by more than 0.07 (most intervals include 0). Edits beat a plain threshold shift by ≤ 0.07–0.08 (LLaVA) and not at all (Qwen).
- **Shared pathway.** Object, attribute and relation false yes rely on the same mid-to-late evidence MLPs and brakes (DLA, reports 03–05); only attribute errors leave a mid-layer signature after matching (about 50 components, mostly MLPs L6–L16; relation 0–1).

![Mode share by strength of the wrong Yes](figures/fig01_mode_by_strength.png)

*Fig 1. Share of each mode in the weakest, middle and strongest third of false yes (by clean margin). The label follows the strength: weak Yes are prior-only (LLaVA) or image-flipped (Qwen), strong Yes are image-amplified. LLaVA relation is prior-only at every strength. Values from `hallucination_mode_robustness`.*

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Are false yes confabulations or misinterpretations? | LLaVA: mostly confabulation (54–95%, by type). Qwen: mostly misinterpretation (80–82% image-driven). | §3 |
| Q2 | Does the mode depend on how strong the wrong Yes is? | Yes. The strongest third is image-amplified in both models; LLaVA relation is the exception. | §4 |
| Q3 | Is the mode label stable to the threshold and the reference? | No. Prior-only share moves from 0.1 to 0.9 depending on both. | §5 |
| Q4 | Do individual attribute words have a stable mode? | A few do: *black*, *white* (prior-only), *gloomy* (image-driven). | §6 |
| Q5 | Do the two models produce the same mode for the same question? | Hardly (κ = 0.06). | §7 |
| Q6 | Could the "false yes" be label errors? | A 100-image manual audit was prepared; its outcome is not recorded in the notebooks. | §8 |
| Q7 | Does editing the circuit separate image-driven false yes from true yes? | No; the best edit raises AUC from 0.485 to 0.62. | §9 |
| Q8 | Do object, attribute and relation errors share a circuit? | One shared pathway sets the margin; only attribute has a mid-layer signature. | §10 |

---

## 2. Definitions

For every question the model gives a Yes−No logit difference $\Delta$, signed so that **positive = the correct answer**. A *false yes* has $\Delta_{\text{clean}} < 0$ and the model answers Yes. Two quantities are read from the corrupt (noised-image) run:

- $P = \Delta_{\text{corrupt}}$ — the margin when the image is destroyed (the model's *prior*);
- $V = \Delta_{\text{clean}} - \Delta_{\text{corrupt}}$ — the *visual contribution* to the correct answer (negative: the image pushes towards the wrong answer).

With a threshold $\tau$ (default 1 logit):

| Mode (notebook label) | Rule | Reading |
|---|---|---|
| **prior-only** | $\lvert V\rvert \le \tau$ | the image changes the margin by less than $\tau$: **confabulation** |
| **image-flipped** | $V < -\tau$ and $P \ge 0$ | without the image the answer would be correct; the image flips it: **misinterpretation** |
| **image-amplified** | $V < -\tau$ and $P < 0$ | wrong even without the image, and the image makes it more wrong: **misinterpretation** (amplified prior) |
| **under-rescued** | $V > \tau$ | the image helps but not enough |

"Image-driven" = image-flipped + image-amplified. The assignment of the notebooks' labels to the words *confabulation* and *misinterpretation* is a reading we apply to them; the notebooks themselves never use those words.

**Data.** The ATP selection (report 04): LLaVA 8,403 questions, 3,358 false yes (attribute AMBER 1,736; object POPE 194; relation AMBER 145 and Reefknot 1,283); Qwen 2,927 questions, 1,119 false yes (attribute 113; relation AMBER 4 and Reefknot 1,002). In the robustness notebooks AMBER and Reefknot relation are pooled (LLaVA 1,428; Qwen 1,006). InternVL3-8B is skipped in these notebooks ("not attached").

---

## 3. Mode shares (`hallucination_modes`)

False yes per type, τ = 1 logit (share; the bootstrap interval of the largest LLaVA class, attribute prior-only, is [0.52, 0.56]):

| Model | Type / source | n | image-flipped | image-amplified | **prior-only** | under-rescued |
|---|---|---|---|---|---|---|
| LLaVA | attribute / AMBER | 1,736 | 0.10 | 0.35 | **0.54 [0.52, 0.56]** | 0.01 |
| LLaVA | object / POPE | 194 | 0.09 | 0.25 | **0.66** | 0.01 |
| LLaVA | relation / AMBER | 145 | 0.02 | 0.01 | **0.95** | 0.02 |
| LLaVA | relation / Reefknot | 1,283 | 0.00 | 0.10 | **0.84** | 0.06 |
| Qwen | attribute / AMBER | 113 | 0.46 | 0.36 | **0.11** | 0.07 |
| Qwen | relation / Reefknot | 1,002 | 0.52 | 0.28 | **0.18** | 0.02 |

(Qwen relation / AMBER has 4 false yes and is not shown.)

**Consistency with report 04.** Report 04's "driven" false yes (total effect TE < −1) are 29% for LLaVA (971 of 3,358) and 81% for Qwen (904 of 1,119); the image-driven shares here for all false yes at τ = 1 are 0.29 (LLaVA: 0.06 flipped + 0.23 amplified) and about 0.8 (Qwen: prior-only is 0.17 at τ = 1, so image-driven plus the small under-rescued class is 0.83), the same split under the same threshold.

**Sensitivity to the threshold** (all false yes):

| τ (logits) | LLaVA: prior-only / image-amplified / image-flipped | Qwen: prior-only |
|---|---|---|
| 0.5 | 0.41 / 0.36 / 0.09 | 0.08 |
| 1.0 | 0.68 / 0.23 / 0.06 | 0.17 |
| 2.0 | 0.86 / 0.11 / 0.03 | 0.35 |

![Hallucination modes](figures/hallucination_modes_scatter_and_shares.png)

*Fig 2. Top: each false yes by its visual contribution V (x) and its prior margin P (y); grey = true yes. Colours are the four modes (τ = 1). Bottom: mode shares by type with 95% intervals. LLaVA false yes lie in the blue prior-only band; Qwen false yes lie far to the left (V ≪ 0).*

---

## 4. Mode and the strength of the wrong Yes (`hallucination_mode_robustness`)

The false yes of each type are split in thirds by clean margin (strength of the wrong Yes):

| Model / type | Third (median margin) | n | image-flipped | image-amplified | prior-only | under-rescued |
|---|---|---|---|---|---|---|
| LLaVA attribute | weakest (0.36) | 585 | 0.01 | 0.00 | **0.96** | 0.03 |
| | middle (1.23) | 572 | 0.15 | 0.21 | 0.64 | 0.01 |
| | strongest (3.03) | 579 | 0.13 | **0.85** | 0.02 | 0.00 |
| LLaVA relation | weakest (0.22) | 480 | 0.00 | 0.00 | **0.84** | 0.16 |
| | middle (0.70) | 479 | 0.00 | 0.00 | **0.99** | 0.01 |
| | strongest (1.48) | 469 | 0.00 | 0.27 | **0.73** | 0.00 |
| Qwen attribute | weakest (1.62) | 38 | 0.68 | 0.11 | 0.11 | 0.11 |
| | middle (4.45) | 37 | 0.43 | 0.35 | 0.11 | 0.11 |
| | strongest (8.25) | 38 | 0.26 | **0.63** | 0.11 | 0.00 |
| Qwen relation | weakest (0.64) | 335 | 0.56 | 0.00 | 0.39 | 0.04 |
| | middle (2.12) | 335 | 0.63 | 0.24 | 0.11 | 0.01 |
| | strongest (4.95) | 336 | 0.38 | **0.60** | 0.03 | 0.00 |

**Reading.**
- The wrong Yes that is *strongest* is image-amplified in both models: the image pushes an already wrong answer further.
- The *weakest* wrong Yes is prior-only in LLaVA (0.96, 0.84) and image-flipped in Qwen (0.68, 0.56): in Qwen even a weak false yes is typically created by the image.
- In LLaVA attribute, the margin alone predicts "prior-only vs the rest" with AUC **0.05** (that is, 0.95 in the other direction) and $\lvert V\rvert$ correlates with the margin at **0.95**: the label restates the margin. LLaVA relation 0.35 / 0.43, Qwen attribute 0.47 / 0.18, Qwen relation 0.20 / 0.66.
- **LLaVA relation is the exception**: prior-only at every strength (0.73–0.99). Relation false yes in LLaVA are confabulations regardless of how strong they are.

**Consequence.** A mode label mostly reports how strong the wrong Yes is, not a separate property of the error; mode counts alone cannot establish confabulation versus misinterpretation.

---

## 5. How robust is the mode label?

### 5.1 Threshold

Over the grid τ = 0.25–3.0 logits, the prior-only share rises from 0.17 to 0.88 (LLaVA attribute), 0.26 to 1.00 (LLaVA relation), 0.01 to 0.35 (Qwen attribute) and 0.05 to 0.56 (Qwen relation). The spread of V on true questions (IQR) is 1.97 logits for LLaVA and 4.09 for Qwen, so a fixed 1-logit threshold is a much narrower band for Qwen than for LLaVA (relative to its spread), which by itself lowers Qwen's prior-only share; setting the threshold to each model's own IQR changes the shares a lot (see 5.2).

### 5.2 Reference: the corrupt run is not a fixed "blind" prior

The corrupt-run margin $P$ depends on how the image is destroyed. `mode_references_*` re-run each question with six references (noise at four levels, a grey image, no image) — LLaVA 4,258 questions (about 2.5 h main + 1.4 h Reefknot), Qwen 1,719 questions (about 0.6 h + 1.1 h). Share of questions that the reference run answers Yes:

| | clean | gray | text only | noise levels |
|---|---|---|---|---|
| LLaVA | 0.913 | 0.283 | 0.712 | 0.5: 0.775 · 1.0: 0.322 · 1.5: 0.890 · 2.0: 0.957 |
| Qwen | 0.860 | 0.124 | 0.307 | 1.5: 0.774 · 3.0: 0.378 · 4.5: 0.020 · 6.0: 0.003 |

The LLaVA corrupt run is **not monotone in the noise level** (77% Yes at 0.5, 32% at 1.0, 89% at 1.5, 96% at 2.0) and leans Yes (88% at the original level); Qwen's corrupt run leans No (34% Yes) and becomes almost always No at high noise. "Prior" therefore means something different in each model and for each reference.

Prior-only share of false yes under each reference (τ = 1):

| Model / type | noise A | noise B | noise C | noise D | gray | text only |
|---|---|---|---|---|---|---|
| LLaVA attribute (0.5 / 1.0 / 1.5 / 2.0) | 0.64 | 0.32 | 0.53 | 0.57 | 0.31 | 0.57 |
| LLaVA relation | 0.76 | 0.49 | 0.84 | 0.77 | **0.05** | 0.62 |
| Qwen attribute (1.5 / 3.0 / 4.5 / 6.0) | 0.32 | 0.12 | 0.00 | 0.00 | 0.02 | 0.03 |
| Qwen relation | 0.61 | 0.17 | 0.01 | 0.00 | 0.11 | 0.14 |

LLaVA relation is prior-only for only 0.05 of false yes under the grey-image reference but 0.84 under noise 1.5. With the threshold set to each model's own IQR the shares change a lot (for example LLaVA grey reference 0.99; Qwen attribute noise 4.5 0.17). **At τ = 1 the contrast between the models holds for every reference except LLaVA relation under grey**: LLaVA attribute is 0.31–0.64 prior-only against Qwen's 0.00–0.32, and Qwen relation 0.00–0.61. The *level* of any share is reference-dependent.

**Recentring the reference** (so that the corrupt run leans neither Yes nor No; LLaVA shift +0.60, Qwen −0.88 logits):

| Type | Reference | prior-only | image-flipped | image-amplified | under-rescued |
|---|---|---|---|---|---|
| LLaVA attribute | raw | 0.54 | 0.10 | 0.35 | 0.01 |
| | recentred | 0.34 [0.32, 0.37] | 0.47 | 0.19 | 0.00 |
| | recentred, τ = IQR | 0.65 | 0.24 | 0.11 | 0.00 |
| LLaVA relation | raw | 0.85 | 0.00 | 0.09 | 0.06 |
| | recentred | 0.75 | 0.10 | 0.15 | 0.00 |
| | recentred, τ = IQR | 0.95 | 0.02 | 0.03 | 0.00 |
| Qwen attribute | raw | 0.11 | 0.46 | 0.36 | 0.07 |
| | recentred | 0.12 | 0.38 | 0.36 | 0.13 |
| | recentred, τ = IQR | 0.55 | 0.29 | 0.13 | 0.03 |
| Qwen relation | raw | 0.17 | 0.52 | 0.28 | 0.02 |
| | recentred | 0.28 | 0.32 | 0.34 | 0.06 |
| | recentred, τ = IQR | 0.81 | 0.11 | 0.08 | 0.00 |

Recentring moves LLaVA attribute from "mostly prior-only" (0.54) to "mostly image-driven" (0.66) — the mode of the *largest* false-yes class depends on how the blind reference is calibrated. (Here LLaVA and Qwen relation pool AMBER and Reefknot.)

### 5.3 Reference noise and agreement between references

- **Test-retest** of the noise reference (the same question, a different noise seed): LLaVA Pearson r = 0.833, median absolute difference 0.23 logits (SD 0.36, against a spread of 0.63); mode agreement 0.86 (κ = 0.712). Qwen r = 0.931, median difference 0.66 (SD 1.31, spread 3.51); mode agreement 0.77 (κ = 0.621). Seed noise is therefore smaller than the effect of changing the reference.
- **Per-question agreement between references** (κ of image-driven vs not): LLaVA 0.00–0.83 (grey vs noise ≈ 0.00–0.22; the original and retest noise runs 0.83); Qwen 0.00–0.69 (highest: noise 3.0 vs original 0.69, grey vs text-only 0.59; most pairs ≤ 0.40).

![Prior-only share by reference and test-retest](figures/mode_references_and_test_retest.png)

*Fig 3. Left: prior-only share of false yes under each of six references (blue attribute, orange relation). Right: test–retest of the noise reference (second seed against the original), with the identity line.*

![Threshold, recentring and strength](figures/mode_robustness_threshold_reference_strength.png)

*Fig 4. Left: prior-only share against the threshold τ (with 95% bands). Middle: raw, recentred and recentred-with-IQR-threshold references (dark to light). Right: prior-only share by strength of the wrong Yes.*

---

## 6. Which attribute words are robust? (`hallucination_modes`, `mode_references_analysis`)

LLaVA attribute false yes grouped by the last word of the question (words with ≥ 8 cases in `hallucination_modes`, ≥ 25 in `mode_references_analysis`); prior-only share under the six references (noise 0.5, 1.0, 1.5, 2.0, gray, text only):

| Word | n | Mode at τ = 1 (flipped / amplified / prior-only) | Prior-only under the six references | Verdict |
|---|---|---|---|---|
| **black** | 177 | 0.09 / 0.18 / **0.72** | 0.89, 0.59, 0.68, 0.78, 0.63, 0.82 | **prior-only under all six** |
| **white** | 33 | 0.12 / 0.15 / **0.73** | 0.76, 0.58, 0.76, 0.79, 0.64, 0.82 | prior-only under all six |
| closed | 30 | 0.07 / 0.10 / 0.80 | 0.63, 0.57, 0.87, 0.60, 0.67, 1.00 | prior-only (n small) |
| **gloomy** | 112 | 0.06 / **0.68** / 0.25 | 0.29, 0.15, 0.23, 0.28, 0.32, 0.32 | **image-driven under all six** |
| dirty | 123 | 0.36 / 0.43 / 0.21 | 0.57, 0.18, 0.24, 0.33, 0.35, 0.33 | image-driven except noise 0.5 |
| tall | 66 | 0.15 / 0.77 / 0.08 | 0.58, 0.06, 0.06, 0.21, 0.23, 0.62 | **depends on the reference** |
| blue | 26 | 0.12 / 0.31 / 0.58 | 0.85, 0.42, 0.62, 0.65, **0.08**, 0.69 | depends on the reference (gray) |
| withered | 116 | 0.03 / 0.28 / 0.66 | 0.22, 0.52, 0.64, 0.59, 0.58, 0.28 | depends |

Other words by clean mode (n ≥ 8, LLaVA): *waters* 59 (0.27 prior-only), *sparse* 40 (0.12), *uneven* 28 (0.11), *calm* 24 (0.33), *yellow* 22 (0.77), *people* 17 (0.94). Qwen, where only a few words have enough cases: *waters* 27 (0.07 prior-only), *calm* 13 (0.08), *gloomy* 9 (0.00) — image-driven.

**Reading.** Confabulation in LLaVA concentrates on **colour words** (black, white, yellow, blue; 336 colour-word false yes in the pool) — a plausible prior from co-occurrence; atmosphere and state words (*gloomy*, *dirty*, *uneven*, *calm*, *waters*) are image-driven. Only *black*, *white* and *gloomy* hold under every reference; for the rest the verdict depends on the reference.

---

## 7. Do the two models agree? (`hallucination_modes`, `hallucination_mode_robustness`)

On the **919 questions that are false yes in both models**:

| | LLaVA image-amplified | LLaVA image-flipped | LLaVA prior-only | LLaVA under-rescued |
|---|---|---|---|---|
| Qwen image-amplified | 100 | 1 | 192 | 7 |
| Qwen image-flipped | 68 | 2 | **344** | 26 |
| Qwen prior-only | 18 | 4 | 121 | 11 |
| Qwen under-rescued | 7 | 2 | 16 | 0 |

Agreement of the mode label: **0.24 (κ = 0.057, permutation-null 95th percentile 0.020)**; recentred reference with τ = IQR: agreement 0.71, κ = 0.162 (null 0.035); raw τ = IQR: 0.64, κ = 0.073; recentred τ = 1: 0.37, κ = 0.113. The correlation of V across the two models is 0.162, of P 0.009.

**Reading.** The two models do not share the mode of a given question: more than a third of the common false yes are LLaVA prior-only *and* Qwen image-flipped (344). The mode is a property of the model, not of the question. The agreement is above chance but small.

---

## 8. Label audit (`label_audit`)

To check whether false yes could be label errors (e.g. "black" objects that are really dark grey), the notebook draws 100 LLaVA attribute false yes at random from the pool of 1,736 (60 with a colour word, 40 other; the pool has 336 colour-word and 1,400 other cases), renders them on 9 pages of 12 images with the question and the AMBER label, for manual checking. **The notebook only produces the pages; no audit result is recorded in it**, so the label-error rate of the pool is not established here.

---

## 9. Does editing the circuit separate the modes? (`intervention_selectivity`)

The stage-B edits of report 06 (480 LLaVA validation/test questions and 313 Qwen questions from all splits) are re-scored by four quantities:

- **AUC**: the chance that a true yes question has a higher Yes margin than a hallucinated one after the edit (an edit that only shifts or rescales margins cannot change it; a rise means the edit *reorders* the questions);
- **edge over bias shift**: true yes questions that a plain constant shift of the baseline margins would lose to fix the same share of false yes, minus the share the edit loses (positive = better than moving the threshold);
- **selective shift**: mean margin change on true yes minus on the hallucinated group;
- **fixed / true yes lost**.

**LLaVA, image-driven false yes (120) against true yes (120):**

| Edit | AUC | AUC change | Fixed | True yes lost | Edge over bias shift | Selective shift |
|---|---|---|---|---|---|---|
| base | **0.485 [0.415, 0.555]** | – | 0.00 | 0.00 | – | – |
| abl L16 + L17 | 0.555 | +0.070 [+0.044, +0.096] | 0.14 | 0.21 | +0.08 [−0.02, +0.15] | +0.28 [+0.13, +0.44] |
| abl M2 | 0.592 | +0.107 [+0.070, +0.140] | 0.34 | 0.28 | +0.07 [+0.02, +0.19] | +0.40 [+0.23, +0.58] |
| L28 ×2 | 0.518 | +0.033 | 0.49 | 0.44 | +0.04 [0.00, +0.11] | +0.12 |
| L28 ×3 | 0.583 | +0.098 [+0.051, +0.149] | 0.99 | 0.97 | – | +0.32 |
| **abl M2 + L28 ×2** | **0.616 [0.546, 0.681]** | **+0.131 [+0.086, +0.174]** | 0.95 | 0.84 | +0.07 [0.00, +0.12] | +0.42 [+0.19, +0.64] |
| ×0.5 M2 + L28 ×1.5 | 0.538 | +0.053 | 0.28 | 0.28 | +0.06 [0.00, +0.11] | +0.24 |
| ctrl abl A (random MLPs) | 0.518 | +0.033 | 0.00 | 0.01 | – | +0.16 |
| ctrl abl B | 0.503 | +0.018 [−0.045, +0.077] | 0.09 | 0.03 | +0.18 [+0.09, +0.32] | +0.04 [−0.24, +0.34] |

The notebook's held-out table is the same to two decimals for LLaVA.

**LLaVA, prior false yes (120) against true yes:** base AUC **0.901 [0.861, 0.936]**; no edit improves it significantly (L17 ablation +0.014 [+0.002, +0.027]); L28 ×3 lowers it to 0.833 (−0.068); ctrl B −0.103. Ablating or amplifying the circuit moves prior-only false yes *further towards No* than true yes (selective shift −0.14 to −0.84): they are easy to fix because their margin is small.

**Qwen, image-driven false yes (93) against true yes (100):** base AUC **0.589 [0.502, 0.674]**; no edit raises it by more than 0.07, and only the half-strength edits have intervals that exclude 0 (×0.5 K and ×0.5 S, +0.04): abl S +0.068 [−0.003, +0.144], ×0.5 K +0.040 [+0.001, +0.076], abl K −0.048 [−0.117, +0.020], H2 ×3 −0.050 [−0.070, −0.028]. Edge over bias shift ≤ +0.01 for every edit on driven false yes, and negative for the ablations (for example abl K + H26 −0.05). Held-out only (20 driven false yes against 54 true yes): every AUC change has an interval that includes 0.

![Edits against a plain threshold move](figures/intervention_selectivity_vs_threshold_move.png)

*Fig 5. Each edit as a point: share of true yes flipped to No (x) against share of image-driven false yes fixed (y). The grey line is what a plain constant shift of the baseline margin achieves. LLaVA edits lie on or just above the line; Qwen's K and S edits lie on or below it.*

**Reading.**
1. **Image-driven false yes are as confident as true yes**: the Yes margin ranks them at chance (AUC 0.485 in LLaVA, 0.589 in Qwen). That is the strongest sense in which "the model cannot tell".
2. **No edit of the circuit separates them.** The best edit reaches 0.62 in LLaVA; no edit does more than +0.04 in Qwen (abl S +0.07, interval includes 0); the apparent gains over a threshold move are ≤ 0.08.
3. This is consistent with the faithful-but-non-specific circuit of report 06: the edited components set the margin for right and wrong answers alike.

---

## 10. Do the three error types share a circuit? (end deck, stage 4C)

The table of the end deck assembles results of reports 03–05 and a published object circuit. We checked each row against its source:

| | Object (POPE) | Attribute (AMBER) | Relation (Reefknot) | Checked against |
|---|---|---|---|---|
| Evidence MLPs, LLaVA | L17, L18, L20 (LLaVA-1.6) | L16, L17, L18; **L18 MLP writes 85%** of the gap | **L18 MLP writes 95%** | object: dual-pathway paper, Table 11; attribute / relation: report 03 (2.559 of 3.007; 2.036 of 2.156), report 05 |
| Evidence MLPs, InternVL3-8B | L19, L20, L22 | L23 MLP gate; L22 adds 20–25% | L23 MLP, **82%** | object: paper Table 11; attribute / relation: report 03 (6.546 of 7.722 = 85%; 4.272 of 5.205 = 82%) |
| Brake | LLaVA-1.6: L7 MLP, L12 and L31 attention; InternVL3-8B: L27 MLP | LLaVA L28 MLP; InternVL3 L27 MLP | late MLPs (report 03: L28 / L27 MLP subtract about 0.42 / 0.38 of the gap) | paper Table 11; reports 03, 06 |
| Signature after matching evidence | not tested | about 50 components, mostly mid-layer MLPs (L6–L16) | 0–1 | report 04 / 05 |
| Agreement across types | not tested | 16–17 of the top 20 components shared with relation in all three models | 16–17 of the top 20 shared with attribute | report 03 (flip contrast) |

(Object column: Dual-Pathway paper, arXiv 2605.13156, POPE-adversarial, single-component noise patching, LLaVA-v1.6 and InternVL3-8B; it is a different model version, a different corruption strength (3σ) and a different metric (Cohen's d of the indirect effect), so the comparison is at the level of *which layers*, not of effect sizes.)

**Our answer so far** (deck): one shared pathway sets the Yes/No margin for all three types, and scaling it moves right and wrong answers together (report 06). Attribute errors add an upstream mid-layer signature; relation errors show no component-level signature. Cross-token attention remains untested.

**Note.** The same paper reports that relational transfer of its object-derived pathway is good while attribute hallucination is largely unaffected. Our data are consistent with a relation-is-prior picture in LLaVA (84–95% prior-only, §4) but not in Qwen (about 80% image-driven), so that picture is model-dependent here.

---

## Additional questions answered and observations

**What do confabulate and misinterpret mean?** Confabulation is habit: the answer is driven by the prior and the image adds nothing. Misinterpretation is the image driving a wrong answer. Mode shares depend on the threshold and on the reference (six references), so counts alone cannot separate them.

**Is the threshold arbitrary?** Shares move with the cut-off (a fixed 1-logit threshold is a narrower band for Qwen). The robust statements are those that survive all references; for example LLaVA relation is mostly prior-only (0.73–0.99), although under the grey reference the share is 0.05.

**What is the cross-model conclusion?** The models share the answer-writing gate but there is no separate hallucination pathway. The object column is published (Dual-Pathway paper, arXiv 2605.13156; LLaVA-v1.6 and InternVL3-8B; POPE-adversarial; single-component noise patching), not from our pipeline. That paper reports that scaling its hallucination pathway cuts POPE-adversarial hallucination by 40–76% at ≤ 2 pp accuracy cost.

**What distinguishes our work from the paper?** Attribute and relation questions, exact and path patching, a margin-matched control, an error taxonomy and the two companion tracks; the paper uses component-sublayer patching and no path patching or DLA.

**Is the object column our own result?** No: it is taken from the published paper (a different checkpoint, LLaVA-1.6, a different corruption strength and method), and object was not tested in our matched-evidence pipeline.

**Where do the types differ?** Not at the output gate: object, attribute and relation false yes rely on the same mid-to-late evidence MLPs and brakes. They differ only in the signature after matching evidence: about 50 components in layers 6–16 for attribute, 0–1 for relation. Cross-token attention, which could carry a relation mechanism, was not measured.

**Relation to the published pathway claim.** Our matched contrasts find no separate hallucination component for attribute or relation (report 03 §9, reports 04–06), but the paper's setting (object existence, single-component patching) is not like-for-like, so this is a difference of approach, not a refutation.

**Why the mode is not a fixed property of an error.** A false yes is not of a single kind: the strength of the wrong Yes sets which kind one sees. The weakest are almost all prior-only (habit), the strongest almost all image-amplified. This ties the modes to the dial result (report 06): a circuit that sets the margin will produce different-looking errors at different margins.

**Model differences.** LLaVA relation is almost always habit (prior-only 0.73–0.99 at every strength). Qwen's weak false yes are image-flipped (the image pushes the wrong way) instead of prior-only.

---

## 11. Conclusions

1. **The mode is a property of the model and of the strength of the wrong Yes.** LLaVA: mostly confabulation (and for relation at every strength). Qwen: mostly misinterpretation (image-flipped when weak, image-amplified when strong).
2. **The mode label restates margin strength** (correlation 0.95 with $\lvert V\rvert$ in LLaVA attribute; AUC 0.05) and depends on the threshold and on the reference, so counts of modes are not evidence for or against confabulation by themselves.
3. **A few words are robust**: *black* and *white* are prior-only in LLaVA; *gloomy* is image-driven. These give a falsifiable handle for later work.
4. **The two models rarely agree** (κ = 0.06): what one confabulates, the other often misinterprets.
5. **Editing the shared circuit does not separate the modes** (AUC ≤ 0.62; no edit beats a plain threshold shift by more than 0.08).
6. **One shared pathway sets the margin for all three types**; attribute errors add a mid-layer signature, relation errors do not.

---

## 12. What is not established

- **No ground-truth for "confabulation".** Prior-only is defined from the margin change under one corruption; with three other corruptions the share moves by up to ±0.3. We do not know whether a "prior-only" Yes would also occur with no image at all (the text-only and grey-image references answer Yes for 71% / 28% (LLaVA) and 31% / 12% (Qwen) of all questions).
- **InternVL3-8B has no mode analysis.** The ATP data for it were not attached (`atp-intern-noising: not attached, skipped`).
- **Qwen attribute has 113 false yes** (38 per tercile); LLaVA relation merges AMBER (145) and Reefknot (1,283), whose modes differ (0.95 vs 0.84 prior-only).
- **Label noise is not quantified** (§8): some false yes may be questionable labels, especially colour words.
- **Selection.** The false-yes pool is the ATP selection; modes of questions outside the pool are not computed.
- **Edits.** §9 reuses the report-06 stage-B edits; they are not designed to separate the modes.
- **Object column of the shared-pathway table** comes from a published paper on other model versions.
- **Cross-token attention** has not been tested.

---

## 13. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| LLaVA attribute prior-only 0.96 → 0.64 → 0.02 and image-amplified 0.00 → 0.21 → 0.85 | end deck p8 | `hallucination_mode_robustness` terciles | ✔ |
| Qwen image-amplified 0.11 → 0.35 → 0.63 (attribute), 0.00 → 0.24 → 0.60 (relation); weak Yes image-flipped | end deck p8 | terciles (flipped 0.68, 0.56 in the weakest third) | ✔ |
| LLaVA relation 0.73–0.99 prior-only at every strength | end deck p8 | 0.84, 0.99, 0.73 | ✔ |
| Mode mostly reports strength; threshold and reference matter | end deck p8 | |V|–margin correlation 0.95; §5 | ✔ |
| Black and white prior-only under six references; gloomy image-driven under all six | end deck p8 | table in §6 | ✔ (LLaVA) |
| AUC on image-driven errors 0.485 → 0.62 | end deck p7 | `intervention_selectivity`: 0.485 base; 0.616 for the best edit (abl M2 + L28 ×2); L28 ×3 gives 0.583 | ✔ (0.62 is the best edit) |
| Evidence MLPs object L17/L18/L20, L19/L20/L22; brakes L7 MLP, L12, L31 attn, L27 MLP | end deck p9 | Dual-Pathway paper Table 11 | ✔ |
| Attribute 85%, relation 95% (LLaVA) and 85%/82% (InternVL3) | end deck p9, progress deck | report 03 | ✔ |
| About 50 components, relation 0–1 after matching | end deck p9 | report 04 / 05 | ✔ |
| 16–17 of the top 20 components shared | end deck p9 | report 03 | ✔ |

One wording point: the decks use "confabulation vs misinterpretation" as the slide title; the notebooks use *prior-only* and *image-driven*. This report keeps both and states the mapping in §2.

---

## 14. Source files

| Item | Location |
|---|---|
| Mode shares, words, cross-model agreement | `notebooks/07_cross_model_comparison/hallucination_modes.ipynb` |
| Threshold, recentring, terciles | `hallucination_mode_robustness.ipynb` |
| Six reference runs | `mode_references_llava.ipynb`, `mode_references_qwen.ipynb` (Kaggle: `modes-references-llava`, `modes-references-qwen`) |
| Reference analysis, words, test-retest | `mode_references_analysis.ipynb` |
| Label audit pages | `label_audit.ipynb` |
| Intervention selectivity | `intervention_selectivity.ipynb` (inputs `patch-llava-intervene`, `patch-qwen-intervene`) |
| Figures | `figures/` (Fig 1 drawn from the tercile table; Figs 2–5 extracted from notebook outputs) |
