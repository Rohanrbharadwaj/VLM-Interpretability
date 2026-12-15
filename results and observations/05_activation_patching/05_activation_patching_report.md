# 05 · Stage 3 — Exact activation patching and path patching: what the false yes causally depends on

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 3 of 4).
**Models:** LLaVA-1.5-7B (primary), Qwen2.5-VL-7B. InternVL3-8B was **not** patched (its ATP shortlist exists, report 04, but no exact patching was run).
**Data:** AMBER (attribute, relation), Reefknot (relation), POPE (object, LLaVA only, too few false yes for the matched contrasts).
**Notebooks:** `notebooks/05_activation_patching/{llava,qwen}/` — `collect_A_run`, `collect_B_shard*` (Qwen: `qwen_patching_b2` is shard 2), `analysis`, `path_patching` (LLaVA also `path_patching_routers`, `path_patching_windows`; Qwen also `path_split_check`).
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Method · 3 Scale of the experiments · 4 How good was the ATP screen? · 5 LLaVA activation patching · 6 Qwen activation patching · 7 Necessity and sufficiency in the driven false yes · 8 Path patching, LLaVA · 9 Path patching, Qwen · 10 Cross-model comparison · 11 Conclusions · 12 Not established · 13 Reconciliation with the decks · 14 Source files

---

## 0. Summary

- **Method.** The ATP shortlists (report 04) were tested by *exact* patching: each component's activation is replaced by its value from a noised copy of the same input ("noising", necessity) or put back into the noised run ("denoising", sufficiency), and the change in the Yes−No logit is measured directly. Effects are compared between false yes and *matched* true yes, as in the DLA and ATP stages.
- **Attribute false yes have a causal signature in LLaVA: three MLPs drive the false yes and one head and one late MLP oppose it.** For the image-driven false yes the L16 MLP (+0.32 noising / +0.23 denoising), the L18 MLP (+0.20 / +0.19) and the L17 MLP (+0.14 / +0.13) support the wrong Yes. The L16 H15 head opposes it (−0.15 / −0.26) and the L28 MLP is a brake (−0.09 / −0.14, evidence-matched). Effects are of order 0.1–0.3 logits, not whole logits.
- **Qwen has the same kind of picture at a different place.** The L15 MLP is the driver (+0.76 / +0.86); the L18, L20 and L21 MLPs oppose (−0.82 / −0.72, −0.74 / −0.44, −0.59 / −0.33) and L20 H2 supports (+0.41 / +0.38).
- **11 components in each model are material in *both* directions with the same sign** ("survivors"), and these are the ones that go on to circuit tests (report 06). LLaVA's sit at 52–58% depth (plus late L28, L31), Qwen's at 56–78%.
- **Relation false yes have no causal signature.** In both models there are 0 material components on the evidence-matched Reefknot contrast, in both directions (Qwen: 1 in the denoising direction only). Qwen's matched-driven relation contrast has a handful (5 / 8) of small L17–L20 MLP effects of 0.05–0.16 logits that are not stable in the held-out noising direction (sign agreement 0.60).
- **The router L11 H26 is necessary but not sufficient** (LLaVA): noising it lowers false-yes support (+0.175, necessity) but restoring it alone gives nothing (+0.011). Together with its neighbours it feeds the L12–L18 MLPs.
- **Path patching** splits each effect by the route it takes. LLaVA: the L16 MLP's effect (+0.28 false yes vs true yes) goes almost entirely through the L16–L18 MLPs (+0.25); L16 H15's (−0.18) goes through the same window (−0.15); L11 H26's (+0.23) does *not* go mainly through L16–L18 (+0.07 via the window, +0.15 via other MLPs). Qwen: effects are spread across later MLP windows and are mostly in an "interaction" term (joint effect of several routes at once).
- **All effect sizes are small and this is the finding.** A single component moves the false yes by at most 0.3 logits in LLaVA (against a typical false-yes gap of 1.3 logits), and the net of all components cancels. The decision is distributed and redundant: it takes an ablation of whole *sets* of components to change an answer (report 06).

![Necessity and sufficiency summary](figures/fig01_necessity_sufficiency_summary.png)

*Fig 1. Exact patching effects (support for Yes, false yes minus matched true yes) in both directions for the leading attribute components. Drivers have positive values, opposers negative. Noising and denoising agree in sign for all but the router L11 H26, which is necessary but not sufficient. Values from `analysis` (focus tier, train split).*

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Does exact patching confirm what the ATP screen shortlisted? | Largely yes for heads and for MLPs it ranked high; LLaVA slope 0.81, Qwen 0.54 (ATP overstates). | §4 |
| Q2 | Which components cause attribute false yes in LLaVA? | Drivers: L16, L17, L18 MLPs. Opposers: L16 H15, L28 MLP. Router: L11 H26 (necessary only). | §5 |
| Q3 | Which in Qwen? | Driver: L15 MLP (and L15 H26, L20 H2). Opposers: L18, L20, L21 MLPs. | §6 |
| Q4 | Do relation false yes show a causal signature? | **No**, in either model. | §5–§6 |
| Q5 | Is a component necessary, sufficient, or both? | Mostly both (same sign in both directions); the router is necessary only. | §7 |
| Q6 | How do the drivers influence the answer — directly or through later layers? | Through later MLPs (LLaVA: L16–L18 window; Qwen: L19–L27). | §8, §9 |
| Q7 | Do the findings hold on held-out data? | LLaVA: yes (sign agreement 1.00 on the main contrasts). Qwen: 28 of 31 path routes keep their sign, 10 exclude zero on 20 held-out pairs. | §5, §9 |
| Q8 | How big are the effects? | Single components: ≤ 0.32 logits in LLaVA, ≤ 0.9 logits in Qwen. | §5, §6 |

---

## 2. Method

```mermaid
flowchart LR
    A["Clean run<br/>(cache every head output, MLP output, residual)"] --> P
    B["Corrupt run<br/>Gaussian noise on the visual embeddings<br/>(same noise level as the ATP stage)"] --> P
    P["Patch one component (cell) at a time<br/>noising: put the corrupt value into the clean run<br/>denoising: put the clean value into the corrupt run"] --> M["Recompute layers from the patched layer onward<br/>measure Δ = Yes − No logit (sign-corrected)"]
    M --> C["Contrast: false yes vs matched true yes<br/>(per source, matched on clean gap)"]
    C --> S["Material = beats permutation null, same sign held-out, ≥ 0.05 logits"]
    S --> V["Survivors = material in BOTH directions with the same sign"]
    V --> R["Path patching of survivors → routes"]
```

**Cells.** A *cell* is (component, position group): a head output (before $o\_proj$), an MLP output, or the residual stream, at all positions or at the visual / text / tail positions (last 4 tokens in LLaVA, 5 in Qwen).

**Patching.** The patched layer's cell is overwritten and the model is re-run from that layer; chunks of up to 12 (LLaVA) or 8 (Qwen) cells are batched. A built-in **identity check** patches the whole noise in (or out) at layer 0 and must reproduce the other run: max error 0.016 (LLaVA), 0.047 (Qwen, fp16 noise).

**Sign convention for the contrast tables.** *Support for Yes* is reported so that positive means "this component pushes towards Yes" in both directions; a driver of the false yes is positive in both noising and denoising. (The raw per-question columns in the `analysis` notebooks, for example "exact_denoising" in the first table, use the opposite raw sign for denoising; contrast tables and survivors use the support convention.)

**Necessity vs sufficiency.** Noising a component asks whether the false-yes support *depends on it* (necessity); denoising it into the noised run asks whether it alone *brings back* the support (sufficiency).

**Two-stage design.** Stage A patches a broad list of cells (LLaVA 157 cells = 74 head + 83 MLP; Qwen 100 cells) on 150 matched pairs. Stage B patches the 40 highest-effect cells (plus gate cells) on many more pairs, in three shards. Tiers in the analysis: *full* (stage A, all cells), *focus* (A+B, the stage-B cells), *gateB* (B only; an independent re-check of A's selection).

**Contrasts.** Evidence (false yes vs true yes), evidence-matched (the same within bins of the clean gap per source, 3 bins attribute, 8 for Reefknot, 4 for object), matched-driven (only driven false yes, TE < −1). Statistics as in reports 03 and 04.

**Path patching.** A sender component is patched (as in activation patching), but only a chosen set of *receivers* (a window of later MLPs, or all later heads, or both) is allowed to recompute; all others are held at clean values. The effect is then decomposed into routes: *direct* (to the output only), *via heads only*, *via a MLP window* (L16–L18, L19–L21, …) and *interaction* (what appears only when several routes are open at once = total minus the sum of the single routes).

---

## 3. Scale of the experiments

| | LLaVA-1.5-7B | Qwen2.5-VL-7B |
|---|---|---|
| ATP pool (report 04) | 8,403 questions | 2,927 questions |
| False yes units with a matched true yes | 2,846 of 3,358 | 889 of 1,119 |
| Stage A | 150 pairs (300 questions), **157 cells**, 93 s/question, **7.97 h** | 150 pairs (300 questions), **100 cells**, 25 s/question, 2.30 h |
| Stage B | 3 shards × 800 questions = **2,400 questions**, 44 cells, 24 s/question, 5.4–5.5 h each | 567 + 571 + 570 = **1,708 questions**, 42 cells, 11–19 s/question, 1.9–2.3 h each |
| Analysis tiers | full 300 q; focus 2,700 q (42 cells); gateB 2,400 q (44 cells) | full 300 q; focus 2,008 q; gateB 1,708 q |
| Failed runs | 0 | 0 |
| Path patching | 120 pairs (240 questions) per notebook; 16 senders × 8 receiver sets (1.74 h); routers (10 senders, 1.82 h); MLP windows (5 senders, 0.77 h) | attribute 93 pairs + relation 100 pairs (386 questions), 13 senders, noising only, 1.82 h |
| Driven false yes in the contrasts | attribute train 558; gateB attribute 202 | attribute train 73; Reefknot 563 |

In the *focus* tier LLaVA has 486 attribute pairs and 362 Reefknot pairs in train (object only 54). Qwen has 89 attribute and 538–697 Reefknot pairs. Qwen attribute therefore rests on **89 false yes**, as in the DLA and ATP stages; the 93 used in path patching are the driven ones across all splits.

---

## 4. How good was the ATP screen?

Exact patching gives the answer to the calibration question left open by report 04, on far more data.

| ATP vs exact noising | LLaVA | Qwen |
|---|---|---|
| Stage A pilot (3 pairs) | Spearman 0.838, slope 0.789 (942 cells) | Spearman 0.714, slope 0.422 (600 cells) |
| **Stage A, all 150 pairs** | **Spearman 0.803, slope 0.810** (47,100 entry-cells) | **Spearman 0.733, slope 0.537** (30,000) |
| Heads / MLPs | 0.909 (slope 0.915) / 0.718 (0.765) | 0.986 (0.975) / 0.651 (0.498) |
| By position group (tail / text / visual / all) | 0.871 / 0.818 / 0.758 / 0.780 | 0.976 / 0.911 / **0.496** (slope 0.257) / 0.766 |
| Per-question top-10 / top-20 recall | 0.579 / 0.672 | 0.598 / 0.682 |
| Sign agreement on large effects | 0.908 | 0.868 |
| Stage B shards (35,200 / ≈ 24,000 entry-cells each) | 0.913, 0.908, 0.908 (slope 0.92–0.93) | 0.741, 0.753, 0.746 (slope 0.38–0.57) |

**Reading.** The report-04 conclusion holds on a much larger sample: ATP ranks heads very well and MLPs less well, it is calibrated for LLaVA (slope ≈ 0.8–0.9) and overstates Qwen (slope 0.4–0.6; ≈ 2×), and it is least reliable for visual-position MLPs in Qwen (slope 0.26). Within stage B the shortlisted cells are easier to rank than the full list (0.91 vs 0.80 for LLaVA). Stage-B slopes in Qwen vary by shard (0.378–0.565), a reminder that this is a ratio measured on different subsets, not a constant.

---

## 5. LLaVA activation patching

### 5.1 Contrasts

| Tier | Unit | Contrast | Pairs (train) | Material, noising | Material, denoising | Held-out sign agreement |
|---|---|---|---|---|---|---|
| full | attribute | evidence | 54 | 9 | 0 | 0.78 |
| focus | attribute | evidence | 486 | 29 | 11 | 1.00 |
| focus | attribute | **evidence, matched** | 486 | **29** | 11 | 1.00 |
| focus | attribute | **matched, driven** | 230 / 486 | **30** | 11 | 1.00 |
| focus | object | evidence | 54 | 13 | 6 | 1.00 |
| focus | Reefknot | evidence | 362 | **0** | **0** | – |
| focus | Reefknot | evidence, matched | 362 | **0** | **0** | – |
| gateB | attribute | evidence, matched | 432 | 28 | 12 | 1.00 |
| gateB | attribute | matched, driven | 202 / 432 | 30 | 11 | 1.00 |
| gateB | Reefknot | evidence / matched | 322 | 0 | 0 | – |

(Object and AMBER relation matched contrasts skipped for lack of pairs; stage A alone has too few pairs for the matched contrasts.) Cells that are material in both directions with the same sign: **9 (evidence matched) and 8 (matched driven)**. **gateB**, which uses only stage-B data and so cannot be influenced by the stage-A selection, reproduces the counts (28 / 12, 30 / 11).

### 5.2 Which components? (focus tier, train / test)

**Matched, driven (attribute):**

| Cell | Noising (train / test) | Denoising (train / test) | Both material | Role |
|---|---|---|---|---|
| L16 MLP all | +0.320 / +0.321 | +0.234 / +0.235 | yes | **driver** |
| L18 MLP all | +0.199 / +0.162 | +0.191 / +0.208 | yes | **driver** |
| L17 MLP all | +0.142 / – | +0.128 / – | yes | driver |
| L16 H15 all | −0.151 / −0.169 | −0.257 / −0.297 | yes | **opposes** |
| L10 MLP visual | −0.227 / −0.219 | −0.010 / −0.006 | noising only | necessary only |
| L11 H26 text | +0.175 / +0.249 | +0.011 / +0.018 | noising only | **router: necessary, not sufficient** |
| L15 MLP tail / all | +0.184 / +0.062, +0.167 / +0.006 | ≈ 0 | noising only | weak, **test effect ≈ 0** |

**Evidence-matched (attribute):** L16 H15 −0.138 / −0.274, L16 MLP +0.210 / +0.104, L12 H13 text −0.167 / +0.006, L11 H26 text +0.163 / −0.006, L10 MLP tail +0.149 / +0.010, L11 H9 text −0.146 / +0.012; **L28 MLP −0.091 / −0.143** (brake), L31 MLP +0.050 / +0.065.

**Survivors (11 cells, material in both directions with the same sign):** L16 MLP (all, tail), L18 MLP (all, tail), L17 MLP (all, tail), L16 H15 (all, tail), L28 MLP (all, tail), L31 MLP (all).

### 5.3 Reading

- The **drivers are consecutive MLPs L16–L18** (52–58% depth, just before the L18 DLA write-out of report 03) and the **opposer is a single head L16 H15 (and the late L28 MLP)**. In DLA, L18 was the biggest *negative* direct contributor (it suppresses No); patching shows its *causal support for the false yes* is positive. These are different quantities and do not conflict: DLA measures the direct write to the logit difference; patching measures what the answer depends on.
- Noising and denoising mostly agree, so these components are both necessary and sufficient *for the small, matched-gap portion of the false-yes support*; 9 / 8 cells survive both directions.
- The effects are small: single drivers are 0.14–0.32 logits against a false-yes margin of about 1.3.
- On the Reefknot relation contrast **no cell is material in either direction** (largest: L4 MLP −0.089, within the null).
- The unmatched evidence contrast has more material cells (29–30), consistent with the ATP finding that unmatched differences are dominated by confidence.

![ATP vs exact patching, LLaVA](figures/llava_atp_vs_exact_and_necessity_sufficiency.png)

*Fig 2. LLaVA. Left: ATP estimate against exact noising effect per question and cell (47,100 points; Spearman 0.80). Right: necessity (x) against sufficiency (y) for the mean false yes: most cells lie on the horizontal axis, only the L16–L18 MLPs and L30 lie in the top right (support the Yes in both directions), L28 MLP in the bottom left (opposes). (The right-hand panel of the notebook figure — a layer-wise line plot — draws duplicate layers as a zig-zag line and was left out.)*

---

## 6. Qwen2.5-VL-7B activation patching

### 6.1 Contrasts

| Tier | Unit | Contrast | False yes / controls (train) | Material, noising | Material, denoising | Held-out sign agreement |
|---|---|---|---|---|---|---|
| focus | attribute | evidence = evidence, matched | 89 / 89 | 11 | 8 | 1.00 |
| focus | attribute | matched, driven | 73 / 89 | 9 | 4 | 1.00 |
| focus | Reefknot | evidence | 697 / 538 | 18 | 14 | 1.00 |
| focus | Reefknot | **evidence, matched** | 697 / 538 | **0** | **1** | – / 1.00 |
| focus | Reefknot | matched, driven | 563 / 538 | 5 | 8 | 0.60 / 1.00 |
| gateB | attribute | evidence, matched | 77 / 77 | 13 | 11 | 1.00 |
| gateB | Reefknot | evidence, matched | 603 / 444 | **0** | **0** | – |
| gateB | Reefknot | matched, driven | 486 / 444 | 2 | 1 | 1.00 |

In Qwen the attribute "evidence" and "evidence-matched" analyses coincide (the attribute unit has a single bin). Cells that are material in both directions with the same sign: 7 (attribute evidence-matched), 3 (attribute matched-driven), 0 (Reefknot evidence-matched), 4 (Reefknot matched-driven).

### 6.2 Which components?

| Cell | Contrast | Noising (train / test) | Denoising (train / test) | Role |
|---|---|---|---|---|
| **L15 MLP all** | attribute, matched driven | **+0.764 / +0.608** | **+0.855 / +1.496** | **driver** |
| L15 H26 text | attribute, evidence-matched / matched driven | +0.204 / +0.217 | +0.275 / +0.235 (here the two numbers are the two contrasts, not train/test) | supports |
| **L18 MLP all** | attribute, evidence-matched | **−0.825 / −1.009** | −0.717 / −1.105 | **opposes** |
| **L20 MLP all** | same | −0.735 / −0.628 | −0.438 / −0.402 | opposes |
| L21 MLP all | same | −0.585 | −0.329 | opposes |
| **L20 H2 all / tail** | same | +0.410 / +0.402 | +0.377 / +0.348 | supports |
| L19 MLP all | same | −0.603 / −0.615 | −0.452 / −0.335 | opposes (not material in the focus tier; noising is material in gateB, −0.821) |
| L1 MLP visual / all | attribute, matched driven | +1.510 / +0.467, +1.415 / +0.550 | +0.083 / +0.328, +0.055 / +0.153 | noising only; large, early, unstable |
| L14 MLP | attribute, matched driven | +0.507 | +0.956 / +1.254 | denoising only |
| L17, L18, L19 MLP; L20 MLP tail | Reefknot, matched driven | +0.155, +0.103, +0.125, +0.053 | +0.181, +0.108, +0.097, +0.098 | small (0.05–0.16) |

**Survivors (11 cells):** L15 MLP, L15 H26 (all, text), L17, L18, L19, L20 MLP (L20 MLP also tail), L21 MLP, L20 H2 (all, tail). The L15 MLP is the largest effect among the Qwen cells that are material in both directions (+0.76 / +0.86 logits).

### 6.3 Reading

- **Qwen has a driver (L15 MLP), an opposing block (L18, L20, L21 MLPs) and a supporting head (L20 H2).** These are the same cells that ATP ranked highest (report 04), now confirmed in both directions: the ATP L15 MLP, the L18/L20/L21 MLP negatives and L20 H2 reappear with the same signs.
- **L1 MLP visual** has the largest noising effect (+1.51) but is not sufficient and its test effects are far smaller (+0.47): this is an early MLP on the visual tokens, where the first-order screen is least reliable (§4); it is not treated as a robust finding.
- Relation: no material cell on the evidence-matched contrast, but 5 / 8 small cells on the matched-driven contrast (L17, L18, L19, L20 MLPs, 0.05–0.16 logits); the noising held-out sign agreement is 0.60, so this is weak.
- All Qwen effect sizes are larger than LLaVA's because the Qwen logit gap is much larger (DLA flip gap 6–17 logits vs 2–3).

![ATP vs exact patching, Qwen](figures/qwen_atp_vs_exact_and_necessity_sufficiency.png)

*Fig 3. Qwen2.5-VL. Left: ATP versus exact noising per question and cell (Spearman 0.73, wider scatter than LLaVA, flatter slope). Right: necessity against sufficiency for the mean false yes: the L17–L20 and L22 MLPs lie in the top right (support the Yes in both directions); the largest negative outliers are the L9 MLP visual and cells near L1. (Layer-wise line panel omitted, as in Fig 2.)*

---

## 7. Necessity and sufficiency in the driven false yes

Mean effect over **all** driven false yes (not a contrast with true yes), as a share of the mean total effect TE (the image's total push):

| Model | Cell | Necessity (noising) | Sufficiency (denoising) |
|---|---|---|---|
| LLaVA (397 driven false yes, mean TE −2.39) | L17 MLP | +0.425 | +0.475 |
| | L28 MLP | −0.392 | −0.546 |
| | L16 MLP | – | +0.314 |
| | L15 MLP | +0.273 | +0.242 |
| | L11 H26 text | +0.293 | ≈ 0 |
| | L11 H17 text | +0.224 | – |
| | L11 H6 text | −0.187 | – |
| | L20 MLP | −0.187 | – |
| | L4 MLP, L8 MLP | – | −0.270, −0.173 |
| Qwen, attribute (93 driven, mean TE −5.56) | L18 H4 | +0.463 | +0.467 |
| | L22 MLP | +0.432 | +0.457 |
| | L19 MLP | +0.422 | +0.374 |
| | L18 MLP | +0.338 | +0.256 |
| | L17 MLP, L20 MLP | +0.271, +0.270 | +0.289, +0.216 |
| Qwen, Reefknot (807 driven, mean TE −3.69) | L18 MLP | +0.355 | +0.267 |
| | L20, L19, L17 MLP | +0.353, +0.335, +0.310 | +0.302, +0.314, +0.305 |
| | L22 MLP, L27 MLP | +0.247, +0.221 | +0.189, +0.182 |

**Reading.**
- The image's total effect on the false yes is carried by **a handful of MLPs that each account for 25–50% of it**, in both necessity and sufficiency, in both models: L17 (+0.43/+0.48) and the L28 brake (−0.39/−0.55) in LLaVA; L17–L22 in Qwen.
- Shares are large because they are against the *image-induced* change TE, which is a small number in LLaVA. They do not sum to 1: effects of individual cells overlap and have opposite signs.
- **The router pattern (necessary, not sufficient) appears only for the L11 text heads in LLaVA** (L11 H26 text: necessity +0.29, sufficiency ≈ 0) — consistent with a component that is needed to *route* information but cannot create support on its own.
- In Qwen necessity and sufficiency agree closely cell by cell (differences ≤ 0.1 of TE), including for the Reefknot relation driven false yes: when relation false yes are image-driven, the image's effect passes through the same L17–L22 MLP block. (These shares describe the false yes alone; they do not by themselves distinguish false yes from true yes.)

---

## 8. Path patching, LLaVA

**Experiment.** 120 matched pairs (driven false yes vs a matched true yes; AMBER attribute and relation, Reefknot, POPE) with 16 senders and eight receiver sets (`direct`, `mlp_16_18`, `mlp_15_20`, `mlp_21_31`, `mlp_28`, `mlp_all`, `heads_all`, `total`); two follow-ups specialise on the routers (L10 MLP visual, L11 H26/H17/H9/H6 text, L12 H13 text) and on five MLP windows (0–11, 12–15, 16–18, 19–20, 21–31).

### 8.1 Where do the effects travel? (false yes − matched true yes, noising; mean [95% interval over 120 units])

| Sender | Total | Via L16–L18 MLPs | Via the rest (not 16–18) | Via heads |
|---|---|---|---|---|
| L16 MLP | **+0.281 [+0.198, +0.358]** | **+0.247 [+0.169, +0.319]** | +0.055 | −0.017 |
| L17 MLP | +0.146 [+0.093, +0.198] | +0.098 [+0.029, +0.159] | −0.014 | −0.007 |
| L15 MLP | +0.092 [+0.012, +0.162] | +0.137 [+0.074, +0.197] | −0.107 [−0.179, −0.041] | −0.031 |
| L18 MLP | +0.087 [−0.006, +0.176] | 0 | −0.015 | −0.008 |
| **L16 H15** | **−0.175 [−0.228, −0.117]** | **−0.150 [−0.199, −0.097]** | −0.028 | +0.022 |
| L16 H0 | −0.066 [−0.131, +0.002] | −0.015 | +0.047 | −0.018 |
| **L11 H26 text** | **+0.227 [+0.125, +0.318]** | not separable here (0 by construction; see §8.2) | +0.228 (all in the "mixed" bucket) | +0.004 |
| L10 MLP visual | −0.242 [−0.329, −0.160] | not separable here | −0.242 | −0.003 |
| L12 H13 text | −0.080 [−0.137, −0.019] | not separable here | −0.080 | +0.017 |
| L28 MLP | −0.105 [−0.188, −0.023] | – | +0.027 | −0.013 |
| L20, L30, L31 MLP | ≈ 0 (intervals include 0) | | | |

("Via L16–L18" lets only the MLPs of L16–L18 that lie after the sender respond; it is zero by construction for senders at or after L18 and for the early L10–L12 senders in this first notebook, whose routes are split in the routers and windows notebooks, §8.2.)

**Reading.**
1. **The L16 MLP drives the false yes almost entirely through L16–L18** (+0.247 of +0.281): its path to the answer is the neighbouring MLPs L17–L18, not a direct write.
2. **L16 H15 opposes via the same window** (−0.150 of −0.175): it suppresses the three drivers, not the answer.
3. **The L11 H26 router does not use that window as its main route.** The follow-up with explicit MLP windows (§8.2) shows its effect passes through L12–L15 (+0.082) and L16–L18 (+0.073) MLPs, with the largest part not attributed to any single window.
4. **L10 MLP on the visual tokens** has a negative effect (−0.24), and none of it through L16–L18: it works through other MLPs (12–15: −0.050, 16–18: −0.058).
5. In **denoising**, only the L16 MLP (+0.252 total, +0.177 via L16–L18) and the L16 H15 (−0.291, −0.319 via L16–L18) and L16 H0 (−0.306, −0.349 via L16–L18) are clearly sufficient; the L11 text heads add ≤ 0.08 (L11 H6 +0.080 and L11 H9 +0.034 are the only ones whose intervals exclude zero).

![LLaVA path patching routes](figures/llava_path_patching_routes.png)

*Fig 4. Decomposition of each sender's mean effect on driven false yes into routes (direct, via L16–L18, via other MLPs, via heads, mixed) for the noising (left) and denoising (right) directions. L17 MLP's positive total splits into a positive L16–L18 part and a negative part through other MLPs: a local excitation–inhibition pair.*

### 8.2 Promoter routes and windows

![LLaVA promoter routes](figures/llava_path_patching_promoter_routes.png)

*Fig 5. Same decomposition with the "promoter" route (L16–L18 MLPs) separated from other MLPs and from heads only. L17 MLP's total +1.05 on driven false yes consists of +0.56 direct, +0.32 heads only, +1.18 promoter and −1.00 through other MLPs (L16 MLP: +0.56 promoter, −0.21 other MLPs).*

![LLaVA MLP windows](figures/llava_path_patching_mlp_windows.png)

*Fig 6. Five MLP windows and an interaction term for five senders (noising, driven false yes). L11 H26 text flows through L12–L15 and L16–L18 and the interaction; L16 H0 and L16 H15 depend strongly on the L16–L18 window (and L16 H0 on a large interaction).*

False yes minus true yes, window routes present (interval excludes 0 and |mean| ≥ 0.05): L10 MLP visual → L12–L15 (−0.050), L16–L18 (−0.058); L11 H26 text → L12–L15 (+0.082), L16–L18 (+0.073); L12 H13 text → L16–L18 (+0.077) (and L21–L31 −0.141); L16 H15 → L16–L18 (−0.217) and L21–L31 (+0.067); L16 H0 → L19–L20 (−0.142) and L21–L31 (+0.205).

**Interpretation.** Early components of the circuit (L10 visual MLP, L11 and L12 text heads) feed the L12–L18 MLPs; the L16–L18 MLPs write the false yes; the L16 H15 head opposes them. This suggests a *three-stage* picture (route → promote → write/brake); it is a reading of the route tables, not a circuit that was tested end to end here (report 06 does that), and it is consistent with the ATP shortlist's early-to-mid components (report 04) and the L18/L28 write and brake (report 03).

---

## 9. Path patching, Qwen (noising only)

![Qwen path patching, attribute](figures/qwen_path_patching_attribute.png)

*Fig 7. Qwen attribute: decomposition of each sender's mean effect on driven false yes (93 units) into direct, heads only, five MLP windows and an interaction term. Most effects are spread across several windows plus a large interaction (L18 H4, L1 MLP visual, L15 MLP).*

### 9.1 Attribute (93 pairs): false yes − matched true yes (mean [95%])

| Sender | Total | Main routes |
|---|---|---|
| L1 MLP visual | +1.216 [+0.588, +1.912] | interaction +1.106 |
| **L15 MLP** | **+0.842 [+0.473, +1.217]** | interaction +0.602; L19–L21 +0.131; heads +0.063 |
| L14 MLP | +0.547 [+0.127, +0.959] | interaction +0.506 |
| L18 H4 | +0.366 [−0.093, +0.797] | L19–L21 +0.183 and L22–L27 +0.125 |
| L20 H2 | +0.314 [+0.171, +0.443] | interaction +0.201, L22–L27 +0.138 |
| L15 H26 text | +0.207 [+0.124, +0.292] | interaction +0.144, L19–L21 +0.026 |
| **L18 MLP** | **−0.532 [−0.903, −0.148]** | L22–L27 −0.469 |
| **L20 MLP** | **−0.541 [−0.831, −0.225]** | L19–L21 −0.408 |
| L21 MLP | −0.421 [−0.624, −0.202] | L19–L21 −0.388 |
| L19 MLP, L17 MLP, L16 MLP | −0.206, +0.284, +0.065 (intervals include 0) | |

### 9.2 Relation (100 pairs)

No sender has an interval that excludes zero for its total except L20 H2 (−0.070 [−0.145, −0.002]), L21 MLP (+0.063) and L19 MLP (+0.174 [+0.031, +0.331]), all ≤ 0.2 logits. The L15 MLP's total is +0.204 [−0.045, +0.476]. **No relation route is robust.**

![Qwen path patching, relation](figures/qwen_path_patching_relation.png)

*Fig 8. Qwen relation (Reefknot): same decomposition as Fig 7; effects are mostly small and their intervals include zero.*

### 9.3 Held-out check (`path_split_check`)

| Unit | Train pairs / held-out pairs | Train-significant routes | Keep sign held-out | Also exclude 0 held-out |
|---|---|---|---|---|
| Attribute | 73 / 20 | 31 | **28** | **10** (on only 20 pairs) |
| Relation | 70 / 30 | 4 | 3 | **0** |

Held-out examples (attribute): L20 H2 total +0.344 [+0.046, +0.664] (confirmed), L20 MLP total −0.791 [−1.338, −0.236] (confirmed), L15 MLP total +0.773 [−0.079, +1.567] (same sign, interval wide), L18 H4 total changes sign (+0.551 train, −0.309 held out) (**not confirmed**).

**Reading.** In Qwen the L15 MLP promotes and the L18–L21 MLPs oppose via L19–L27 receivers. Much of the effect lies in the "interaction" term (several routes jointly), which means these components do not act on the answer by one tidy path; and the held-out check on 20 pairs is too small to separate many routes from zero.

---

## 10. Cross-model comparison

| | LLaVA | Qwen |
|---|---|---|
| Driver cells | L16, L17, L18 MLPs (0.14–0.32) | **L15 MLP** (0.76–0.86), L15 H26, L20 H2 |
| Opposers | L16 H15, L28 MLP (−0.09 to −0.26) | L18, L20, L21 MLPs (−0.33 to −0.83) |
| Router | L11 H26 text (necessary, not sufficient) | – |
| Depth of drivers | 0.52–0.58 | 0.56 (L15) and 0.67–0.78 (L18–L21 opposers) |
| Survivors (both directions) | 11 | 11 |
| Relation (Reefknot, evidence-matched) | 0 / 0 | 0 / 1 |
| Where effects travel | L16–L18 MLP window; L11 → L12–L15 → L16–L18 | L19–L27 MLPs plus a large interaction term |
| DLA write-out layer (report 03) | L18 MLP | L23 MLP |

1. **Same architecture of effect, different layers.** In both models a small set of MLPs promotes the false yes and another set (in LLaVA one head and the L28 brake, in Qwen three MLPs and a head) opposes it; effect sizes are modest. Depths do not transfer (driver at ≈ 52–58% in LLaVA, 56% for L15 in Qwen, which is *earlier* than Qwen's DLA write-out at 82%).
2. **Relation is the clean negative result across both stages (ATP and exact) and both models.** Wherever relation false yes are analysed on the evidence-matched contrast there is nothing to find; where they are image-driven (Qwen Reefknot) they use the same L17–L22 MLP block as attribute and as true yes.
3. **Early components are less reliable.** Cells in L1–L10 show large noising effects (Qwen L1 MLP visual +1.5; LLaVA L10 MLP visual −0.23) without sufficiency, and ATP is least reliable there.

---

## Additional questions answered and observations

**Headline effects (noising / denoising).** LLaVA: L16 MLP +0.32 / +0.23, L18 +0.20 / +0.19, L17 +0.14 / +0.13 (drivers); L16 H15 −0.15 / −0.26 (opposes); L28 MLP −0.09 / −0.14 (brake). Qwen: L15 MLP +0.76 / +0.86 (depth 0.56); L18, L20, L21 MLPs oppose (depth 0.67–0.78).

**Necessary, sufficient or specific?** Noising tests necessity and denoising sufficiency; a component counts only if both agree and the effect beats random same-size components.

**Why do 0.1–0.3 logit effects count as drivers?** They pass the permutation, held-out sign and ≥ 0.05 screens. Individual effects are small because the mechanism is distributed: these are dials, not switches.

**Qwen routing.** The L15 MLP is the main sender (+0.84) with interaction +0.60; the router L15 H26 (+0.21) is weak; only L20 H2 survived the held-out check (93 attribute pairs, 20 held out). The router effect passes almost entirely through MLP routes; L28 is direct.

**Why no strong relation circuit?** All relation effects are < 0.2 logits and 11 components survive in Qwen. This reflects power and what a last-position decomposition can see (cross-token attention is untested), not proof that no mechanism exists.

**What do "necessary but not sufficient" and "specificity" mean here?** Necessity is the support lost when a component is noised; sufficiency the support regained when it alone is restored; specificity the false-yes minus true-yes support. The router head L11 H26 (a head reading the question text positions) has high necessity but almost no sufficiency, so it relays information to later MLPs rather than writing the answer; path patching confirms its effect passes almost entirely through MLP routes.

**Qwen compared with LLaVA.** The driver sits at the same relative depth (L15 of 28 vs L16–L18 of 32), but the opposition is spread over three MLPs (L18, L20, L21; depth 0.67–0.78) instead of one late brake (L28, depth 0.90), the router is weak, and most of the L15 effect comes from interaction between routes rather than a clean MLP chain. Qwen has few attribute false yes, so its estimates are noisier.

**Why are the individual effects small?** Because the circuit is spread over many components (report 06 tests this directly).

**Different causal roles.** Components fall into distinct kinds: drivers (necessary and sufficient, e.g. L17 MLP), brakes and opposers (L28 MLP, L16 H15: removing them makes the false yes *stronger*) and relays (necessary but not sufficient, e.g. the router). A single ablation score would hide the difference between a driver, a relay and a brake. Most heads sit at the origin of the necessity–sufficiency plot.

**What path patching adds.** Heads upstream feed the MLPs and have little direct effect; the router sets up the MLPs that write the answer instead of writing it; L28 acts directly on the output (it writes against Yes). This turns a ranked list into an ordered route: router → L16–L18 MLP drivers → answer, with L28 braking.

---

## 11. Conclusions

1. **Exact patching confirms the ATP shortlist's main components** and rejects some of its early ones. 11 cells per model survive both directions.
2. **LLaVA attribute false yes are driven by the L16–L18 MLPs, opposed by L16 H15 and braked by L28; the L11 H26 head routes.** Qwen's are driven by the L15 MLP and opposed by the L18/L20/L21 MLPs.
3. **Relation false yes have no robust causal signature.** This is the same answer as in DLA and ATP, now from a third, direct method.
4. **Mechanism = a distributed MLP block with local excitation and inhibition.** Single-cell effects are small (≤ 0.3 logits in LLaVA), they travel through neighbouring MLPs rather than directly to the output, and the effects of the drivers largely cancel against opposers — which is why circuit-level tests (report 06) are needed.
5. **The method gives effect sizes, not just rankings.** All reported effects are exact patching values, not ATP estimates.

---

## 12. What is not established

- **Single corruption.** All patching uses Gaussian noise on the visual embeddings. Effects under another counterfactual (a different image, blurring) are untested.
- **Small effects.** Most per-cell effects are 0.05–0.3 logits (LLaVA); a component can be statistically material and practically minor. Per-question effects are noisy; the contrasts average over hundreds of questions.
- **Selection.** Stage B cells were selected from stage A (150 pairs). Cells outside the stage-B list were not re-tested on the large sample; the `gateB` tier (stage B alone) checks the selected cells' stability but cannot say what was missed.
- **Qwen attribute has 89 false yes** (93 in path patching); Qwen path-patching held-out intervals rest on 20 pairs; 28 of 31 routes keep their sign, but only 10 are distinguishable from zero.
- **InternVL3 was not patched.** Its attribute signature was unstable even in ATP (report 04), and the 3,328-token tile configurations do not fit; its cross-model status is therefore ATP-only.
- **Interaction terms.** Much of Qwen's path-patching effect sits in the "interaction" term, which is a residual (total minus the single routes). It is not a separately measured route.
- **L15 MLP in LLaVA** (ATP rank high) has a noising effect that does not hold up on the test split (+0.062 / +0.006), so it is not listed as a driver.
- **Some raw outputs are only in notebook logs.** The LLaVA `path_patching_routers` notebook failed all its Kaggle uploads ("Subtitle length must be between 20 and 80 characters") and its results exist only in the notebook output; `effects.json`, `survivors.json` and the per-question patching files are on Kaggle, not in the repository.
- The right-hand panel of the notebook overview figure (layer line plot) is drawn with duplicate layers and is not interpretable; it is omitted.

---

## 13. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| L16, L17, L18 MLPs drive the false yes: L16 +0.32 / +0.23, L18 +0.20 / +0.19, L17 +0.14 / +0.13 | end deck p6 | `analysis` survivors: L16 (0.320, 0.234), L18 (0.199, 0.191), L17 (0.142, 0.128) | ✔ |
| L16 H15 opposes, −0.15 / −0.26 | end deck | −0.151 / −0.257 (matched driven) | ✔ |
| L28 MLP brakes, −0.09 / −0.14 | end deck | −0.091 / −0.143 (evidence-matched) | ✔ |
| Router L11 H26 necessary but not sufficient | end deck | noising +0.175, denoising +0.011 (matched driven) | ✔ |
| Qwen L15 MLP drives (+0.76 / +0.86); L18, L20, L21 oppose | end deck | 0.764 / 0.855; −0.825/−0.717, −0.735/−0.438, −0.585/−0.329 | ✔ |
| Exact patching in both directions on the ATP shortlist plus every MLP | end deck | stage A cell list (157 cells: 74 heads, 83 MLP cells incl. position groups); stage B 44 cells | ✔ (Stage B covers 40 cells, not every MLP) |
| Specificity measured as false yes minus true yes support in logits | end deck | `m_train` (matched contrast, logits) | ✔ |
| ATP calibration slope 0.82 (LLaVA), Qwen ≈ 2.3× | progress deck | 0.81 on 47,100 entry-cells (patching run); 0.54 for Qwen on 30,000 entry-cells (≈ 1.9×) | ✔ (patching run gives 1.9× for Qwen, the validation run 2.3×) |

Differences between the decks and the notebooks: none in the numbers. One nuance: the deck says patching covered "every MLP"; the *stage B* cells are the 40 strongest cells of stage A, which are mostly but not only MLPs, whereas stage A (150 pairs) covers every MLP layer.

---

## 14. Source files

| Item | Location |
|---|---|
| Stage A collection | `notebooks/05_activation_patching/{llava,qwen}/collect_A_run.ipynb` (`patch-llava-exact`, `patch-qwen-exact`) |
| Stage B collection | `llava/collect_B_shard{0,1,2}.ipynb`; `qwen/collect_B_shard{0,1}.ipynb`, `qwen/qwen_patching_b2.ipynb` (`patch-*-exact-b*`) |
| Analysis, survivors | `…/analysis.ipynb` (`patch-*-effects`: `effects.json`, `survivors.json`) |
| Path patching | `llava/path_patching.ipynb`, `path_patching_routers.ipynb`, `path_patching_windows.ipynb`; `qwen/path_patching.ipynb`, `path_split_check.ipynb` (`patch-llava-paths-*`, `patch-qwen-paths`) |
| Figures | `figures/` (Fig 1 drawn from the `analysis` outputs; Figs 2–8 extracted from notebook outputs) |
