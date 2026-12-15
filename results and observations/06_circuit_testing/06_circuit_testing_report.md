# 06 · Stage 4A — Circuit tests: is the candidate circuit enough, and is it specific to the false yes?

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 4, part A).
**Models:** LLaVA-1.5-7B and Qwen2.5-VL-7B. **Data:** AMBER **attribute** only (the only type with a patching survivor list). InternVL3-8B, relation and object questions were not circuit-tested.
**Notebooks:** `notebooks/06_circuit_testing/{llava,qwen}/` — `testing` (completeness), `llava_circuit_signed` (signed re-run), `split_signed` (held-out split of the signed run), `dissect` (promoter/brake/addition sets), `flips` (answer flips), `interventions` (edits and scalings), plus `analysis` (LLaVA completeness curve).
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Method · 3 LLaVA: completeness · 4 LLaVA: promoters and brakes · 5 LLaVA: answer flips and interventions · 6 Qwen · 7 Cross-model comparison · 8 Conclusions · 9 Not established · 10 Reconciliation with the decks · 11 Source files

---

## 0. Summary

- **Question.** Report 05 gave each model a short list of components (11 survivors each) that exact patching says move the false yes. Stage 4A asks whether that list is a *circuit*: (a) is it **faithful** (does knocking it out remove the image's effect, and does restoring it bring the effect back), (b) is it **specific** (does it carry the false yes more than the matched true yes), and (c) does **editing** it fix wrong answers without breaking right ones.
- **LLaVA has a distributed circuit with a brake.** The 15-component core alone removes only **0.19** of the image's effect when knocked out and restores only **0.25**. The 7 promoters plus the 8 best positive-support additions (15 cells in all) take both shares to **≥ 0.95**; adding unsigned ATP-ranked components reaches 0.90–0.96 knockout but restoring stays at 0.5–0.55. The 7 promoters (L11 H26, L16–L18 MLPs) carry **+0.64 / +0.54**; the 8 brakes (L10 MLP visual, L12 H13, L16 H15, L16 H0, L28 MLP, L31 MLP …) carry **−0.77 / −0.54**. Promoters plus brakes are **not additive** (+0.64 − 0.77 = −0.14 against the core's +0.19).
- **Faithful is not the same as specific.** Beyond the first ~8–16 added components the sets are faithful but *no longer specific* to the false yes (false yes minus true yes: P+pos8 +0.257 [+0.144, +0.374]; P+pos32 +0.015 [−0.085, +0.111]). Specific to the false yes are only the promoters (+0.366 [+0.268, +0.464]) and the brakes (−0.668 [−0.863, −0.477]).
- **No LLaVA edit fixes false yes without hurting true yes.** Ablating the three-cell promoter set (L11 H26, L16 MLP, L17 MLP) fixes 35% of driven false yes but turns 29% of true yes into No. Scaling the L28 MLP brake ×3 fixes **99%** of driven false yes and flips **97%** of true yes. Ablating three random MLPs outside the circuit fixes 0–10% and hurts 1–3% (random B: 26% of true no).
- **Qwen has a faithful but non-specific evidence block, plus a small specific set.** The core (10 cells) removes **0.95** / restores **0.93**; the shared block S (L15 H26, L17–L21 MLPs) alone removes 0.91 / restores 0.88, but flips as many true yes as false yes (**net 0.00 [−0.12, +0.11]**). The specific set K (L1 MLP visual, L14 MLP, L15 MLP, L20 H2) carries only 0.39 / 0.16 of the effect but is specific (+1.2 logits, false yes minus true yes) and nets **+0.10 [0.00, +0.20]** — and ablating K fixes about as many false yes as ablating random MLPs.
- **Message for both models.** The false yes is produced by a distributed evidence circuit with a brake; the part that distinguishes a false yes from a true yes is small. A circuit that is *faithful* (reproduces the answer) is mostly the same circuit that produces true answers.

![Faithfulness against specificity](figures/fig01_faithfulness_vs_specificity.png)

*Fig 1. Left and centre: share of the image's effect removed (knockout) and restored, for the core, the promoters, the brakes and the largest sets. Dashed line = 0.8 target. Right: specificity (false yes minus matched true yes) for the knockout, mean with 95% interval. Values from the `llava_circuit_signed`, `testing` (Qwen) and `split_signed` notebooks.*

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Is the patching survivor list (the "core") a complete circuit? | LLaVA: no (0.19 / 0.25). Qwen: yes (0.95 / 0.93). | §3, §6 |
| Q2 | How many components must be added to reach 0.8 of the effect? | LLaVA: promoters plus 8 signed additions (15 cells) reach ≥ 0.8 on both; unsigned ranking: knockout at 16–32, restoration never reaches 0.8 before 256. Qwen: none. | §3, §6 |
| Q3 | Which components promote and which brake the false yes? | LLaVA: promoters L11 H26, L16/L17/L18 MLPs; brakes L28 MLP (largest), L12 H13, L16 H15/H0, L10 MLP visual. Qwen: promoters L15 H26, L17–L21 MLPs; L20 H2 brake. | §4, §6 |
| Q4 | Does the circuit separate false yes from true yes (specificity)? | Only a small part: LLaVA promoters +0.37, brakes −0.67; Qwen K +1.2 but the shared block ≈ 0. | §4, §6 |
| Q5 | Do the sets fix wrong answers selectively? | No. LLaVA PA: fixes 40% / hurts 32% (net +0.08 [−0.06, +0.22]); Qwen S: 52% / 52%, K net +0.10. | §5, §6 |
| Q6 | Can the circuit be turned like a dial? | LLaVA yes, but it moves right and wrong answers together (L28 ×3: 99% fixed, 97% of true yes flipped). | §5 |
| Q7 | Do the findings survive held-out data? | Shares yes (held-out values track the full sample); specificity uncertain (17 LLaVA / 10 Qwen held-out units). | §4, §6 |

---

## 2. Method

```mermaid
flowchart LR
    S["Survivors from exact patching (report 05)<br/>LLaVA 15 cells · Qwen 10 cells = CORE"] --> G["Add components ranked by ATP support<br/>unsigned (|support|) or signed (positive = promoter, negative = brake)"]
    G --> T["Four runs per question and per set<br/>knockout · only-kept · restored · rest-restored"]
    T --> F["Faithfulness shares of the image effect TE"]
    T --> P["Specificity: false yes minus matched true yes"]
    T --> A["Flips and edits: share of answers moved to No"]
```

**Units.** Driven attribute false yes (TE < −1, i.e. the image itself pushed the answer to Yes) paired with a matched true yes: LLaVA 777 such pairs in the pool, 100–150 used per notebook (train / val / test = 72 / 14 / 14 to 107 / 22 / 21); Qwen all 93 (73 / 10 / 10). Questions are AMBER attribute.

**Four intervention runs** (all *exact*, cell by cell, with the noisy copy of the same input as counterfactual; identity checks must reproduce clean/corrupt runs: max error 0.000 in all notebooks):

| Run | What is done | Share reported |
|---|---|---|
| knockout | clean input, the set's activations replaced by their noisy-run values | share of the clean → corrupt change **removed** |
| only kept | clean input, *everything outside the set* knocked out | share of clean behaviour **kept** (1 − removed) |
| restored | noisy input, the set's activations put back to clean values | share **recovered** |
| rest restored | noisy input, everything outside the set restored | share recovered without the set |

A set is **faithful** when both knockout and restored shares are ≥ 0.8 (the target). **Specific** when false yes minus matched true yes (support for Yes, logits) has an interval excluding 0. **Brake**: knocking it out *increases* the Yes effect (negative share).

**Sets.**

| Name | Cells |
|---|---|
| core | survivors from patching (LLaVA 15: L10 MLP visual, L11 H26 text, L12 H13 text, L16 H15, L16 H0, L16/L17/L18/L28 MLP, L31 MLP and tail variants; Qwen 10: L15 H26, L20 H2, L1 MLP visual, L14–L15 MLP, L17–L21 MLP) |
| P (promoters) | core cells with positive ATP support. LLaVA 7 components = 4 distinct cells (L11 H26, L16–L18 MLP); Qwen 6 (S: L15 H26, L17–L21 MLP) |
| B (brakes) | core cells with non-positive support. LLaVA 8 components = 6 distinct cells (L10 MLP visual, L12 H13, L16 H15, L16 H0, L28 MLP, L31 MLP); Qwen 4 (K) |
| PA | LLaVA dissect: P + 7 positive additions (L15, L6, L30, L2, L13 MLP; L12 H25; L11 H17) = 11 distinct cells |
| P+pos*n* | P plus the *n* best positive-support additions (LLaVA 8–128; Qwen 8–128) |
| B+neg*n* | B plus the *n* best negative-support additions |
| signed*n* | the *n* best additions of both signs |
| rank+*n* | (LLaVA `testing` only) core plus the *n* highest unsigned ATP-ranked additions, or random additions as a control |

**Specificity** is false yes minus matched true yes for the same intervention; it asks "does this set carry the false yes more than a true yes?".

---

## 3. LLaVA: how complete is the core?

**First test (`testing`, unsigned ranking, 150 pairs / 300 questions, 1.74 h, 0 failures).** The 15-cell core removes **0.20 [0.15, 0.24]** of the image's effect on driven false yes and restores **0.25 [0.20, 0.30]**; with everything else restored the effect is recovered at 1.08 (so almost all the effect lives outside the core). Specificity of the core is nil (knockout −0.027 [−0.160, +0.120]).

| Core + *n* ATP-ranked additions | Components | Knockout | Restored | Rest restored |
|---|---|---|---|---|
| core | 15 | 0.20 [0.15, 0.24] | 0.25 [0.20, 0.30] | 1.08 |
| +8 | 23 | 0.63 | 0.31 | 1.05 |
| +16 | 31 | 0.90 [0.87, 0.93] | 0.24 | 1.04 |
| +32 | 47 | 0.96 [0.92, 0.99] | 0.54 | 1.00 |
| +64 | 79 | 0.70 | 0.53 | 0.94 |
| +128 | 143 | 0.76 | 0.50 | 0.68 |
| +256 | 271 | 0.92 | 0.76 | 0.38 |
| random +32 | 47 | 0.41 | 0.27 | 1.08 |
| random +128 | 143 | 1.01 | 0.62 | 1.09 |

(Table shows point estimates; intervals ≤ ±0.05 except at the core.) **Verdict printed by the notebook: the core "keeps 0.00 of the clean behavior and restores 0.25 of the effect; it is not faithful at the 0.8 target. First step reaching the target on both: none up to rank+256".** Core by split: train + val 0.18 / 0.25 (n = 129), test 0.27 / 0.27 (n = 21).

![LLaVA completeness](figures/llava_circuit_completeness.png)

*Fig 2. LLaVA, driven false yes: share of the image effect removed by knockout (orange) and recovered by restoring (green) as ATP-ranked components are added to the 15-cell core; grey = recovery without the circuit; crosses = random additions. Knockout reaches ≈ 0.9–0.96 at +16 to +32, but restoration stays around 0.5.*

**Why restoration lags.** The unsigned ranking mixes promoters and brakes — its top ten included L14 MLP and L11 H9, which the signed ranking puts among the strongest *negative* contributors. Adding brakes to the set cancels the promoters in the restoring run. The signed re-run (§4) fixes this.

**Signed re-run (`llava_circuit_signed`, 120 pairs / 240 questions, 1.49 h, 0 failures, train/val/test 86 / 17 / 17).** Promoter additions get faithful quickly:

| Set | Cells | Knockout | Restored | Rest restored |
|---|---|---|---|---|
| core | 15 | 0.19 [0.13, 0.25] | 0.25 [0.19, 0.30] | 1.08 |
| promoters P | 7 | 0.64 [0.60, 0.66] | 0.54 [0.50, 0.57] | 1.00 |
| brakes B | 8 | −0.77 [−0.89, −0.67] | −0.54 [−0.64, −0.45] | 1.01 |
| **P + pos8** | 15 | **1.18 [1.14, 1.22]** | **0.95 [0.92, 0.98]** | 1.00 |
| P + pos16 | 23 | 1.13 | 1.03 | 0.93 |
| P + pos32 | 39 | 0.97 | 1.02 | 0.73 |
| P + pos64 | 71 | 1.05 | 1.02 | 0.67 |
| P + pos128 | 135 | 1.09 | 1.06 | 0.33 |
| B + neg8 | 16 | −0.60 | −0.65 | 1.02 |
| B + neg32 | 40 | 1.00 | 0.13 | 1.00 |
| signed16 | 47 | 1.07 | 0.54 | 1.00 |
| signed64 | 143 | 0.68 | 0.52 | 0.65 |

The first step with both shares ≥ 0.8 is **P + pos8 (15 cells)**; the promoters plus the eight best positive additions carry the whole effect, while rest-restored is still 1.00 (the remaining components add nothing). The held-out values track the full sample (core 0.32 / 0.32; promoters 0.64 / 0.57; brakes −0.52 / −0.43).

**Additivity.** Promoters (+0.64) and brakes (−0.77) sum to −0.14 against the core's +0.19 in knockout, and +0.54 − 0.54 = 0.00 against +0.25 in restoration: the set effects are **not additive**, the interaction between promoters and brakes is part of what the core does.

---

## 4. LLaVA: promoters, brakes and specificity (`dissect`)

100 pairs / 200 questions, 2.15 h, 0 failures, 37 steps (74 forwards per question). Sets and cells:

| Set | Knockout | Restored | Specificity, knockout | Specificity, restored |
|---|---|---|---|---|
| P (4 cells: L11 H26, L16, L17, L18 MLP) | +0.64 [+0.61, +0.67] | +0.54 [+0.50, +0.58] | **+0.371 [+0.252, +0.487]** | **+0.240 [+0.104, +0.379]** |
| B (6 cells: L10 MLP visual, L12 H13 text, L16 H15, L16 H0, L28 MLP, L31 MLP) | −0.80 [−0.94, −0.70] | −0.57 [−0.69, −0.48] | **−0.728 [−0.942, −0.523]** | **−0.769 [−0.983, −0.557]** |
| PA (P + 7 additions, 11 cells) | +1.18 [+1.14, +1.23] | +0.95 [+0.92, +0.99] | +0.211 [+0.090, +0.338] | +0.301 [+0.132, +0.472] |

**Each cell alone** (share of the false-yes effect, knockout / restored; specificity knockout):

| Cell | Role | Knockout | Restored | Spec knockout |
|---|---|---|---|---|
| L17 MLP | promoter | +0.46 | +0.49 | +0.163 [+0.109, +0.216] |
| L11 H26 text | promoter (router) | +0.30 | +0.01 | +0.273 [+0.167, +0.370] |
| L16 MLP | promoter | +0.17 | +0.37 | +0.266 [+0.180, +0.356] |
| L18 MLP | promoter | +0.08 | +0.08 | +0.069 [−0.027, +0.167] (n.s.) |
| **L28 MLP** | **brake** | **−0.39** | **−0.55** | −0.112 [−0.198, −0.027] |
| L12 H13 text | brake | −0.19 | −0.01 | −0.088 |
| L16 H0 / L16 H15 | brake | −0.13 / −0.08 | −0.08 / −0.08 | −0.071 / −0.177 (restored spec −0.33 / −0.31) |
| L10 MLP visual | brake | −0.07 | −0.01 | **−0.281 [−0.365, −0.197]** |
| L31 MLP | brake (null) | 0.00 | +0.11 | n.s. |
| L15 MLP | addition | +0.28 | +0.24 | n.s. |
| L6 MLP | addition | +0.23 | −0.02 | **+0.523 [+0.327, +0.715]** (knockout only; restored −0.195) |
| L30 MLP | addition | +0.21 | +0.20 | 0.00 |
| L13 MLP | addition | +0.10 | +0.22 | −0.162 [−0.288, −0.035] |
| L2 MLP, L12 H25, L11 H17 | addition | +0.12 to +0.22 | ≤ 0.04 | n.s. |

![LLaVA cells alone](figures/llava_cells_alone.png)

*Fig 3. LLaVA, each cell alone: share of the image effect removed when knocked out (left) and recovered when restored (right). Blue = promoter, orange = brake, grey = positive addition.*

**Observations.**
1. **L28 MLP is the largest single brake** (−0.39 / −0.55), consistent with the suppressor found in the DLA stage (report 03: L28 is LLaVA's late suppressor).
2. **L17 and L16 MLPs are the largest promoters** and the most specific ones (+0.16 to +0.27 false yes over true yes). **L18 MLP**, the top DLA writer, has the smallest individual effect (+0.08) and a non-significant specificity.
3. **Leave-one-out of PA.** Removing L18 MLP *raises* the share (knockout drop −0.45 [−0.51, −0.41], restored −0.73): inside the set L18 acts as a brake on the other promoters. Removing L17 MLP lowers the shares (+0.17 / +0.27): L17 carries the largest part of PA. In the brake set, the largest leave-one-out drop belongs to L28 MLP (−0.42 / −0.45), then L12 H13 (−0.15 knockout).
4. **L11 H26 is necessary but not sufficient**: knockout +0.30, restoration +0.01 (the same router signature as in report 05).
5. **Specificity falls as sets grow**: P + pos8 +0.257 [+0.144, +0.374]; P + pos16 +0.113 [+0.004, +0.237]; P + pos32 +0.015 [−0.085, +0.111]; P + pos128 +0.069 [−0.029, +0.169]. The more of the circuit is included, the less it distinguishes a false yes from a true yes. Held-out values (17 units) have wide intervals that include 0 for all but the promoters (+0.275 [+0.013, +0.503]), the brakes (restored −1.057 [−1.606, −0.512]) and P + pos8 restored (+0.348 [+0.006, +0.655]).

![LLaVA signed sets with held-out](figures/llava_signed_sets_with_heldout.png)

*Fig 4. LLaVA, signed sets: knockout share (left) and restored share (right) for all units (dark) and the held-out units (light). Promoter-plus-addition sets pass the 0.8 line from P + pos8 onwards; the brake set is negative.*

---

## 5. LLaVA: answer flips and interventions

### 5.1 Flips (`flips`; 100 matched units; knockout)

*Fixed* = false yes moved to No; *hurt* = true yes moved to No; *net* = fixed − hurt.

| Set | Fixed | Hurt | Net | Net train / held-out | Logit shift (false yes / true yes) |
|---|---|---|---|---|---|
| P (4) | 0.02 [0.00, 0.05] | 0.00 | +0.02 [0.00, 0.05] | +0.03 / 0.00 | +1.46 / −1.08 |
| B (6) | 0.00 | 0.00 | 0.00 | 0 / 0 | −1.83 / +1.10 |
| PA (11) | 0.40 [0.30, 0.49] | 0.32 [0.23, 0.41] | **+0.08 [−0.06, +0.22]** | +0.12 / −0.04 | +2.69 / −2.48 |
| PA − L18 MLP | 0.96 [0.91, 0.99] | 0.85 [0.78, 0.91] | +0.11 [+0.04, +0.19] | +0.08 / +0.18 | +3.73 / −3.30 |
| PA − L2 MLP | 0.43 | 0.19 | **+0.24 [+0.11, +0.36]** | +0.32 / +0.04 | +2.63 / −2.24 |
| each single cell | ≤ 0.03 (L6 MLP 0.03) | ≤ 0.02 | ≤ ±0.03 | – | – |

Reading: the logit shift is large and symmetrical (+2.69 against −2.48), so the sets move every Yes towards No; this is consistent with flips being decided by how close each question is to the decision boundary rather than by whether the Yes is false. Net selectivity is at most +0.24, with intervals that often include 0.

![LLaVA flips](figures/llava_flips.png)

*Fig 5. LLaVA: share of false yes fixed (blue) and true yes hurt (orange) by knocking out each cell alone and by the sets P, B and PA. Singles do nothing; the full PA set fixes and hurts at nearly the same rate.*

### 5.2 Interventions (`interventions`)

Stage A (100 pairs, 0.68 h) fits the sets; **stage B evaluates edits on 480 questions drawn only from the val and test splits: 120 driven false yes, 120 prior false yes, 120 true yes, 120 true no** (pools: 219 / 310 / 471 / 306). Edits: ablation (×0), half (×0.5), ×1.5, ×2, ×3 of a cell set; controls ablate two random sets of three MLPs outside the circuit (layers 15, 19, 22 = *ctrl A*; layers 8, 9, 25 = *ctrl B*). M2 = L11 H26, L16 MLP, L17 MLP.

| Intervention | False yes (driven) moved to No | False yes (prior) | True yes kept | True no kept | Macro |
|---|---|---|---|---|---|
| base | 0.00 | 0.00 | 1.00 | 1.00 | 0.67 |
| abl L17 | 0.03 | 0.62 | 0.95 | 1.00 | 0.66 |
| abl L16 + L17 | 0.14 [0.08, 0.20] | 0.83 | 0.79 | 1.00 | 0.64 |
| abl M2 | **0.35 [0.27, 0.43]** | 0.92 | 0.71 [0.63, 0.79] | 1.00 | 0.69 |
| ×0.5 M2 | 0.02 | 0.60 | 0.94 | 1.00 | 0.65 |
| **L28 ×2** | 0.49 [0.41, 0.58] | 0.98 | 0.56 | 1.00 | 0.68 |
| **L28 ×3** | **0.99 [0.97, 1.00]** | 1.00 | **0.03 [0.01, 0.07]** | 1.00 | 0.68 |
| abl M2 + L28 ×2 | 0.95 [0.91, 0.98] | 1.00 | 0.16 [0.09, 0.23] | 1.00 | 0.70 |
| ×0.5 M2 + L28 ×1.5 | 0.28 | 0.93 | 0.72 | 1.00 | 0.67 |
| ctrl abl A | 0.00 | 0.36 | 0.99 | 0.99 | 0.66 |
| ctrl abl B | 0.10 [0.05, 0.16] | 0.35 | 0.97 | **0.74** | 0.61 |

(The macro score is the mean of driven false yes, true yes and true no; "prior false yes" are those whose Yes also survives without the image.)

**Observations.**
1. **Scaling L28 ×3 or ablating M2 plus ×2 L28 "fixes" 95–99% of driven false yes and also 84–97% of true yes.** The macro accuracy stays at 0.67–0.70 whichever edit is used: the edit trades one kind of error for another.
2. **Prior false yes are the easiest to flip** (0.62 for ablating L17 alone) because their margin is smallest: this is how confident the false yes is, not what produced it (report 07).
3. **The random controls do not do this**: ablating three random MLPs changes driven false yes by 0.00–0.10 and true yes by 0.01–0.03 (but ctrl B costs 26% of true no).
4. **Mean change of the Yes − No gap** (logits, driven false yes / prior false yes / true yes / true no): abl M2 −2.32 / −1.54 / −1.92 / −0.99; L28 ×3 −5.53 / −4.52 / −5.21 / −3.03; ctrl A −0.67 / −0.40 / −0.51 / −0.47; ctrl B −1.03 / −0.14 / −0.99 / +0.50. All four groups shift in the same direction, which is why accuracy does not improve.

![LLaVA interventions](figures/llava_interventions.png)

*Fig 6. LLaVA, stage B: share of answers correct under each edit (blue: driven false yes moved to No; green: true yes kept; orange: true no kept).*

**AUC.** The decks quote an AUC defined as the chance that a true yes question has a higher post-intervention Yes margin than a driven false yes (a constant shift of the margins cannot change it): it moves from 0.485 (base) to 0.592 (abl M2), 0.583 (L28 ×3) and 0.616 (abl M2 + L28 ×2) — computed in `07_cross_model_comparison/intervention_selectivity.ipynb` and reported in report 07.

---

## 6. Qwen2.5-VL-7B

93 attribute pairs (all driven false yes with a matched true yes), 186 questions, train / val / test = 73 / 10 / 10; 0 failures in all notebooks (`testing` 1.41 h, `dissect` 1.69 h, `interventions` A 0.66 h, B 0.92 h).

### 6.1 Faithfulness (`testing`)

| Set | Cells | Knockout | Restored | Rest restored |
|---|---|---|---|---|
| core | 10 | **0.95 [0.93, 0.97]** | **0.93 [0.91, 0.95]** | 1.01 |
| promoters S (L15 H26, L17–L21 MLP) | 6 | 0.91 [0.89, 0.92] | 0.88 [0.85, 0.90] | 1.00 |
| "brakes" K (L1 MLP visual, L14, L15 MLP, L20 H2) | 4 | 0.39 [0.32, 0.47] | 0.16 [0.08, 0.24] | 1.00 |
| P + pos8 … pos128 | 14 – 134 | 0.98 – 1.03 | 0.98 – 1.07 | 0.85 → −0.19 |
| B + neg8 | 12 | 0.40 | −0.02 | 1.01 |
| B + neg32 | 36 | 1.03 | **−0.90** | 1.01 |
| signed16 / signed64 | 42 / 138 | 1.01 / 1.01 | 1.03 / 0.97 | 1.04 / 0.77 |

Both target shares are met by every set except the brake-based ones (K, B + neg8, B + neg32). Held-out values (10 units) match the full sample (core 0.94 / 0.88).

**The ATP "brakes" in Qwen are not brakes.** The four cells with non-positive ATP support (K) have a *positive* exact knockout share (+0.39, restored +0.16): removing them removes part of the effect instead of strengthening it. Only **L20 H2 is a true brake (−0.12 / −0.15)**. The ATP sign for L1 MLP visual, L14 and L15 MLP is therefore not reliable (report 05 found the same for visual-position MLPs: ATP-vs-exact slope 0.26 in Qwen). For this reason the Qwen sets are named **S** (shared) and **K** (specific) in the `dissect` and `flips` notebooks.

![Qwen set faithfulness](figures/qwen_set_faithfulness.png)

*Fig 7. Qwen, driven false yes: share removed (left) and recovered (right) for the core, the promoter set and the brake set, and for sets with additions (blue: promoter additions; orange: brake additions; green: signed additions). Dashed line 0.8.*

### 6.2 Shared block and specific set (`dissect`)

| Set | Knockout | Restored | Specificity, knockout | Specificity, restored |
|---|---|---|---|---|
| S (6 cells) | 0.91 [0.89, 0.92] | 0.88 [0.85, 0.90] | −0.169 [−0.967, +0.643] | −0.274 [−1.057, +0.530] |
| K (4 cells) | 0.39 [0.32, 0.47] | 0.16 [0.08, 0.24] | **+1.214 [+0.488, +1.956]** | **+1.356 [+0.693, +2.068]** |
| SK (10 cells) | 0.95 [0.93, 0.97] | 0.93 [0.91, 0.95] | +0.016 [−0.823, +0.877] | −0.034 [−0.937, +0.855] |

**Each cell alone** (knockout share / restored share; specificity, knockout):

| Cell | Knockout | Restored | Spec knockout |
|---|---|---|---|
| L19 MLP (shared) | +0.42 | +0.37 | −0.206 (n.s.) |
| L18 MLP | +0.34 | +0.26 | **−0.534 [−0.919, −0.150]** |
| L17 MLP | +0.27 | +0.29 | +0.283 (n.s.) |
| L20 MLP | +0.27 | +0.22 | **−0.539 [−0.847, −0.218]** |
| L21 MLP | +0.11 | +0.08 | **−0.420 [−0.635, −0.210]** |
| L15 H26 | +0.11 | +0.09 | +0.214 [+0.120, +0.305] |
| L14 MLP (specific) | +0.25 | +0.17 | +0.544 [+0.173, +0.961] |
| L1 MLP visual (specific) | +0.21 | +0.07 | **+1.209 [+0.536, +1.882]** (restored n.s.) |
| L15 MLP (specific) | +0.10 | +0.10 | **+0.841 [+0.464, +1.198]** |
| L20 H2 (specific) | −0.12 | −0.15 | +0.316 [+0.170, +0.452] |

![Qwen cells alone](figures/qwen_cells_alone.png)

*Fig 8. Qwen, each cell alone: share removed when knocked out (left) and recovered when restored (right). Blue = shared block, orange = specific set.*

**Observations.**
1. **The Qwen circuit is a shared evidence block** (L17–L21 MLPs, with L19 the largest cell) that carries about 90% of the image effect on a false yes, **and it carries the same share on true yes**: its specificity is ≈ 0, and for L18, L20 and L21 MLPs significantly *negative* (these carry more of the true yes).
2. **A small specific set (L15 MLP, L14 MLP, L1 MLP visual, L20 H2)** carries a minority share (0.39 knockout) but is the only part with a positive specificity (+1.2 [+0.49, +1.96]). The held-out specificity of K (+2.130 [−0.022, +4.504], 10 units) is in the same direction but not significant on its own.
3. **Leave-one-out of SK:** L19 MLP carries the most (drop +0.10 knockout, +0.19 restored), then L18 / L20 / L17 (+0.05 to +0.07); L15 H26, L20 H2 and L1 MLP visual are ≈ 0.

![Qwen signed sets with held-out](figures/qwen_signed_sets_with_heldout.png)

*Fig 9. Qwen, signed sets: share removed (left) and recovered (right) for all units (dark) and held-out units (light).*

### 6.3 Flips and interventions

**Flips (`flips`, 93 matched units).**

| Set | Fixed | Hurt | Net | Net train / held-out | Logit shift (false yes / true yes) |
|---|---|---|---|---|---|
| S | 0.52 [0.42, 0.61] | 0.52 [0.42, 0.61] | **0.00 [−0.12, +0.11]** | +0.04 / −0.15 | +5.04 / −5.20 |
| K | 0.24 [0.15, 0.33] | 0.14 [0.08, 0.20] | **+0.10 [0.00, +0.20]** | +0.04 / +0.30 | +2.18 / −0.97 |
| SK | 0.54 [0.44, 0.63] | 0.53 [0.43, 0.62] | +0.01 [−0.11, +0.12] | +0.03 / −0.05 | +5.28 / −5.26 |
| L17 MLP alone | 0.23 | 0.13 | +0.10 [−0.01, +0.19] | | |
| L14 MLP alone | 0.19 | 0.10 | +0.10 [+0.01, +0.19] | | |
| L15 MLP alone | 0.11 | 0.02 | +0.09 [+0.02, +0.15] | | |
| L19 / L18 / L20 MLP alone | 0.27 / 0.23 / 0.19 | 0.26 / 0.22 / 0.20 | +0.01 / +0.01 / −0.01 | | |

![Qwen flips](figures/qwen_flips.png)

*Fig 10. Qwen: share of false yes fixed (blue) and true yes hurt (orange) per cell and per set. S fixes and hurts the same share; only K, L14 MLP and L15 MLP lean towards fixing.*

**Interventions (`interventions`).** Stage B: 313 evaluation questions from **all splits** (driven false yes 93, prior false yes 20, true yes 100, true no 100; only 20 driven false yes, 54 true yes and 36 true no come from the held-out val/test splits); two random MLP triples outside the circuit as controls.

| Intervention | Driven false yes fixed | True yes kept | True no kept | Net (fixed − true yes lost) |
|---|---|---|---|---|
| abl L14 + L15 | 0.17 [0.11, 0.25] | 0.87 [0.80, 0.93] | 0.99 | +0.04 [−0.06, +0.15] |
| abl K | 0.17 [0.10, 0.26] | 0.86 [0.79, 0.92] | 0.99 | +0.03 [−0.07, +0.14] |
| abl K + H26 | 0.26 [0.16, 0.35] | 0.79 [0.70, 0.87] | 1.00 | +0.05 [−0.07, +0.17] |
| ×0.5 K | 0.05 | 0.99 | 1.00 | +0.04 [−0.01, +0.10] |
| abl L19 | 0.08 [0.03, 0.13] | 1.00 | 1.00 | **+0.08 [+0.03, +0.13]** |
| abl S | 0.01 | 0.99 | 0.97 | 0.00 |
| abl H2 / H2 ×2 / H2 ×3 | 0.01 / 0.01 / 0.02 | 1.00 / 0.99 / 0.99 | 1.00 | 0.00 to +0.01 |
| **ctrl abl A (random MLPs)** | **0.20 [0.13, 0.29]** | 0.89 | 1.00 | +0.09 [−0.01, +0.19] |
| ctrl abl B | 0.00 | 1.00 | 0.99 | 0.00 |

Held-out only (20 driven false yes): abl K fixes 0.10 and loses 0.17 (net −0.07 [−0.21, +0.11]); abl K + H26 +0.20 / −0.26.

![Qwen interventions](figures/qwen_interventions.png)

*Fig 11. Qwen, stage B: share of answers correct under each edit (blue: driven false yes moved to No; green: true yes kept; orange: true no kept).*

**Observations.**
1. **Ablating the specific set K fixes about as many false yes as ablating three random MLPs (0.17 vs 0.20)**, and hurts about as many true yes (0.14 vs 0.11): the K edit is not better than a random edit. The only selective ablation is L19 MLP, and the gain is small (+0.08).
2. **Ablating or amplifying L20 H2 does nothing to answers**, although exact patching found a positive effect (+0.41 / +0.38, report 05): its effect on the logit gap is real but too small to flip answers.
3. **Mean change of the Yes − No gap** (logits): abl S −2.60 for false yes, −2.63 for true yes, **+7.86 for true no**; abl K −2.23 / −2.58 / +3.46. Ablating the evidence block moves true no *towards* Yes while moving yes answers towards No, which is consistent with the block setting the *size* of the margin in both directions rather than pushing only towards Yes.

---

## 7. Cross-model comparison

| | LLaVA-1.5-7B | Qwen2.5-VL-7B |
|---|---|---|
| Units (driven attribute pairs) | 100–150 per notebook (777 available) | 93 (all) |
| Patching core, faithfulness (knock / restore) | **0.19 / 0.25** | **0.95 / 0.93** |
| Smallest set with ≥ 0.8 on both | promoters + 8 signed additions (15 cells) | the core itself (10 cells) |
| Promoters (share removed / restored) | 7 cells: 0.64 / 0.54 | 6 cells (S): 0.91 / 0.88 |
| Brakes | 8 cells: −0.77 / −0.54 (L28 MLP largest) | one true brake (L20 H2, −0.12 / −0.15); the other "brakes" carry +0.39 |
| Specificity of the largest faithful sets | +0.07 (P+pos128) – ns | −0.17 (S) – ns |
| Specific part | promoters +0.37, brakes −0.67 | K +1.21 [+0.49, +1.96] |
| Net flips of the faithful set (fixed − hurt) | PA +0.08 [−0.06, +0.22] | S 0.00 [−0.12, +0.11] |
| Best edit | L28 ×3 fixes 99%, hurts 97% | abl L19 fixes 8%, hurts 0% |

1. **Both models are a distributed evidence circuit; in neither is the part that separates a false yes from a true yes large.**
2. **LLaVA needs the brake to describe it**: the L28 MLP is the biggest single component and the circuit's effect is the difference of promoters and brakes; Qwen's effect is essentially a one-sided evidence block (L17–L21 MLPs).
3. **Depth.** LLaVA's promoters are at L16–L18 and its brake at L28; Qwen's block is at L17–L21 (a 28-layer model: 0.61–0.75 of depth), matching the DLA write-out (L23) and the exact-patching drivers (report 05).
4. **ATP signs are only partly reliable**: the LLaVA signed ranking separates promoters from brakes well; the Qwen "brakes" are mostly not.
5. **Edits act as a dial on the decision margin, not as a hallucination remover.** In both models all answer groups shift in the same direction and by similar amounts (§5.2, §6.3).

---

## Additional questions answered and observations

**Is the circuit a dial or a switch?** A dial. Removing the core removes ≈ 0.2 logits; adding 16–32 ATP-ranked components reaches 0.9; restoring reaches 0.5–0.55.

**Qwen.** The S set nets 0.00; K nets +0.10 [0.00, 0.20] with specificity +1.2, and ablating K is comparable to random MLPs. No Qwen intervention beat a constant margin shift.

**Stage B (120 questions per group).** Ablating M2 (router + L16 + L17) fixes 0.35 / flips 0.29; L28 ×2 fixes 0.49 / flips 0.44; M2 + L28 ×2 fixes 0.95 / flips 0.84; L28 ×3 fixes 0.99 / flips 0.97. Random controls fix 0.00–0.10 and flip 0.01–0.03.

**Why is selectivity the honest measure?** A large fix rate from L28 reflects moving the gate (a margin shift), so the selectivity AUC (0.485 → 0.616 for the best edit) is what separates a real circuit edit from a shift.

**Reading the completeness test.** The named core (router, drivers, brake) removes only ≈ 0.2 of the effect; 16–32 further ATP-ranked components are needed to reach 0.9, and restoring the core alone returns only 0.5–0.55: the circuit is real but wide.

**Qwen interpretation.** The shared block S flips as many correct answers as wrong ones (net 0.00), so it is general evidence machinery, not a hallucination component. The small specific set K helps selectively but weakly (net +0.10, interval touching 0; strongest members the L14 and L15 MLPs) and is comparable to ablating neighbouring random MLPs.

**Dial vs switch.** A switch would hit only the wrong answers; a dial moves right and wrong answers together, which is what scaling the L28 brake does (×3 fixes 0.99 and flips 0.97, AUC 0.485 → 0.62).

---

## 8. Conclusions

1. **LLaVA: a distributed circuit with a brake.** About 15 components (promoters L11 H26, L16–L18 MLPs and 8 positive additions) account for the false yes' image effect; the brakes (L28 MLP, L12 H13, L16 H15/H0, L10 MLP visual) oppose it by about the same amount.
2. **Qwen: a shared evidence block plus a small specific set.** The block (L17–L21 MLPs) is non-specific; the specific set (L1 MLP visual, L14 and L15 MLP, L20 H2) is small, and editing it is no better than editing random MLPs.
3. **Faithful does not mean specific.** The part of the circuit that reproduces the answer is mostly the part that reproduces true answers too.
4. **Editing the circuit moves right and wrong answers together.** In LLaVA the L28 brake is a dial: ×3 fixes 99% of driven false yes but flips 97% of true yes; macro accuracy is unchanged.
5. **A likely consequence** is that a fix that targets these components acts as a confidence control rather than a correction of what the model saw; report 07 examines this with the confabulation / misinterpretation split.

---

## 9. What is not established

- **Attribute questions only**, from one dataset (AMBER); no circuit test for relation (nothing to test — no survivors, report 05), object or InternVL3-8B.
- **Corrupt-run knockout.** "Knockout" swaps in the *noisy-image* activations; it measures what the set does to the answer and is not a deployable edit. The scalings in §5.2 and §6.3 are deployable edits, but they were tried only with the multipliers listed.
- **Selection and evaluation share a pool.** The core comes from report 05's survivors and the additions are ranked by ATP on 558 driven train false yes (LLaVA) or 73 (Qwen), evaluated on 100–150 units from the same pool. Held-out numbers use 17 (LLaVA) and 10 (Qwen) units for the signed notebooks, 28 and 20 for `flips`, and are therefore wide.
- **Small Qwen sample.** 93 pairs; 20 prior false yes only in stage B.
- **Sets are not minimal.** "Faithful" sets of 15 to 135 components say that the circuit is distributed; they do not identify a minimal circuit.
- **Interactions.** Promoters and brakes are non-additive; the shares of sets cannot be read as sums of cells.
- **"Brake" and "promoter" are labels from ATP sign**; the Qwen K set shows that the label can be wrong for cells whose exact knockout has the opposite sign.
- **Cross-token attention** and **question-type interactions** are untested (end deck, shared-pathway slide).
- **AUC (0.485 → 0.62)** is computed in report 07's notebooks, not here.

---

## 10. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| "Core alone removes about 0.2 of the effect" | end deck p7 | testing 0.20 [0.15, 0.24]; signed 0.19 | ✔ |
| "Adding 16 to 32 ATP-ranked components reaches 0.9" | end deck p7 | rank+16 0.90, rank+32 0.96 | ✔ |
| "Restoring alone stays at 0.5 to 0.55" | end deck p7 | restored 0.54 (+32), 0.53 (+64), 0.50 (+128); 0.76 at +256; 0.24–0.31 at +8/+16 | ✔ (range holds for +32 to +128 only) |
| Qwen S non-specific, flips net 0.00 | end deck p7 | 0.00 [−0.12, +0.11] | ✔ |
| Qwen K nets +0.10 [0.00, 0.20], patching specificity +1.2 | end deck p7 | +0.10 [0.00, 0.20]; +1.214 [+0.488, +1.956] | ✔ |
| "Strongest L14 and L15 MLP" in K | end deck p7 | flips: L14 +0.10 [0.01, 0.19], L15 +0.09 [0.02, 0.15], L17 +0.10 (shared) | ✔ |
| "Ablating K is about equal to ablating neighbouring random MLPs" | end deck p7 | abl K 0.17 / ctrl A 0.20 | ✔ |
| "L28 ×3 fixes 99% of driven false yes but flips 97% of true yes" | end deck p7 | 0.99 / true yes kept 0.03 | ✔ |
| "AUC on image-driven errors only moves from 0.485 to 0.62" | end deck p7 | `07/intervention_selectivity`: base 0.485; abl M2 + L28 ×2 0.616 (L28 ×3: 0.583) | ✔ (0.62 is the best edit, not the L28 ×3 edit) |

No numerical discrepancy was found. Wording points: the deck's "Qwen shared evidence block plus small specific set" is the S / K naming from the `dissect` notebook; the deck's "the part specific to hallucination is small" matches K's +0.10 net flips.

---

## 11. Source files

| Item | Location |
|---|---|
| LLaVA completeness (unsigned ranking) | `notebooks/06_circuit_testing/llava/testing.ipynb`, `analysis.ipynb` (`patch-llava-circuit`) |
| LLaVA signed re-run and held-out split | `llava/llava_circuit_signed.ipynb`, `llava/split_signed.ipynb` |
| LLaVA promoters, brakes, specificity | `llava/dissect.ipynb` (`patch-llava-circuit-dissect`) |
| LLaVA flips | `llava/flips.ipynb` |
| LLaVA edits and scalings | `llava/interventions.ipynb` (`patch-llava-intervene`) |
| Qwen | `qwen/{testing,dissect,flips,interventions,split_signed}.ipynb` (`patch-qwen-circuit*`) |
| Figures | `figures/` (Fig 1 drawn from notebook values; Figs 2–11 extracted from notebook outputs) |
