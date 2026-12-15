# 01 · Stage 1 — Logit lens and tuned lens: reading a layer in the vocabulary

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (Stage 1, "lenses").
**Notebooks:** `notebooks/01_logit_tuned_lens/` — `gpt2_logit_lens_sanity`, `gpt2_tuned_lens`, `llava_tuned_lens`, `llava_tuned_lens_verification`.
**Models:** GPT-2 large (sanity and method check), LLaVA-1.5-7B (the model we use for the results).
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Method · 3 GPT-2 sanity check of the logit lens · 4 GPT-2 tuned lens · 5 Tuned lens for LLaVA · 6 Image versus text positions · 7 Conclusions · 8 Not established · 9 Reconciliation with the decks · 10 Source files

---

## 0. Summary

- **What a lens does.** A *logit lens* reads the hidden state of any layer through the model's own final norm and unembedding, giving a guess for the next word at every depth. A *tuned lens* (Belrose et al. 2023) first passes the hidden state through a learned affine map per layer, trained so that the resulting distribution matches the model's own final distribution (forward KL).
- **Logit lens works on the final layer by construction and is noisy before.** On GPT-2 large the last-layer reading reproduces the model's logits to $1.1\times10^{-5}$; the intermediate layers show the expected stages (generic words, then candidate cities, then *Paris* from layer 26).
- **Tuned lens is smoother on GPT-2.** On the Eiffel prompt top-1 flips fall from 7 to 4 and the confidence "jaggedness" from 2.59 to 1.65; over seven prompts jaggedness falls on every prompt, while flips fall on four of seven.
- **On LLaVA the tuned lens reads much earlier.** Top-1 agreement with the model's real output on 70 held-out images (all kept positions): at the embedding output **0.2% → 35.6%**, at layer 25 **21.2% → 65.1%**, at layer 31 **57.4% → 83.1%** (plain → tuned). Both are 1.0 at the final layer by construction.
- **It works for image and text positions**, and text positions are read better than image positions.
- **Limits.** The tuned lens measures agreement with the model, not correctness, and was trained on caption positions of 276 images, not on our question-and-answer position. We use it as supporting evidence; the headline results of the project come from DLA and patching (reports 03–06).

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | Is our logit-lens code wired correctly (final norm, unembedding)? | Yes: the last-layer reading reproduces the real logits (max abs. difference $1.1\times10^{-5}$, GPT-2). | §3 |
| Q2 | Does a tuned lens reduce the layer-to-layer noise of the logit lens? | Yes on GPT-2 (jaggedness down on 7/7 prompts, flips down on 4/7). | §4 |
| Q3 | Can we train a tuned lens for a 7B VLM from cached hidden states? | Yes: 32 translators, 537M parameters, 20 epochs on 276 COCO images. | §5 |
| Q4 | How much better is it than the logit lens on LLaVA, by layer? | 35.6% vs 0.2% at the first layer; 65.1% vs 21.2% at layer 25; 83.1% vs 57.4% at layer 31. | §5 |
| Q5 | Does it work on image positions as well as text positions? | Yes for both; text positions are read better. | §6 |
| Q6 | Can we use it to claim that the model "knows" the answer at a layer? | No: it shows agreement with the output, not truth. | §8 |

---

## 2. Method

```mermaid
flowchart LR
    H["hidden state h<sub>l</sub><br/>(layer l, position t)"] --> T["translator A<sub>l</sub> h + b<sub>l</sub><br/>(tuned lens only)"]
    H --> N["final norm"]
    T --> N
    N --> U["unembedding<br/>lm_head"]
    U --> P["next-word distribution q<sub>l</sub>"]
    F["model's real final<br/>distribution p"] -. "KL(p || q<sub>l</sub>)" .-> P
```

- **Logit lens** (nostalgebraist 2020): $q_l = \operatorname{softmax}\!\big(W_U\,\mathrm{LN}_f(h_l)\big)$. The last layer's hidden state is already after the final norm in the Hugging Face outputs, so no extra norm is applied there (checked in the caching notebooks, report 00).
- **Tuned lens**: $q_l = \operatorname{softmax}\!\big(W_U\,\mathrm{LN}_f(A_l h_l + b_l)\big)$ with $A_l\in\mathbb{R}^{d\times d}$ initialised to the identity and $b_l=0$, so the untrained tuned lens equals the logit lens (checked: maximum difference 0.0 in both GPT-2 and LLaVA).
- **Loss.** For every layer $l$ the forward KL $\mathrm{KL}(p\,\|\,q_l)$ between the model's own final distribution $p$ and the lens output; the summed loss over layers is minimised with Adam. The lens only reads: it never changes the forward pass.
- **Metrics.** *Top-1 match rate*: how often the lens's top word equals the model's real top word, per layer. *Flip count*: how many times the top-1 word changes from one layer to the next. *Jaggedness*: total variation of the top-1 probability across layers, $\sum_l |p_{l+1}-p_l|$ (smaller = smoother).

---

## 3. GPT-2 sanity check of the logit lens (`gpt2_logit_lens_sanity`)

Model: GPT-2 large (36 layers, width 1,280). Prompt *"The Eiffel Tower is located in the city of"*; top-1 word at the last position, by layer:

| Layer | Top-1 word (probability) |
|---|---|
| embedding | ' of' (1.00) — the input token itself |
| 1–8 | ' the' (0.14 → 0.02) |
| 10–17 | ' San' (0.03 → 0.13) |
| 18–23 | ' North' / ' San' (0.08–0.12) — generic city-name stems |
| 24–25 | ' Amsterdam' (0.08, 0.15) |
| **26** | **' Paris' (0.70)** |
| 27–33 | ' Paris' (0.94 → 1.00) |
| 34–36 | ' Paris' (0.97 → 0.79 → 0.60) |

- **Wiring check.** The maximum absolute difference between the real output logits and the last-layer logit lens is **$1.1\times10^{-5}$**.
- **Reading.** The answer appears abruptly (0.15 at layer 25, 0.70 at 26, 0.94 at 27) and the probability of *Paris* then *decreases* over the last two layers (0.60 at the output): late layers spread mass over alternatives (Lyon, Le, Vers …). Earlier layers show generic stems rather than the right answer, which is why a plain lens is "noisy".
- **Control prompt** *" Zephyr Quilbo river mountain Zephyr"* (made-up words): the embedding reading is the input token ('yr' at 1.00), then unstable sub-word fragments (rha, r, ion, ian, Sanct …) until the late layers settle on ' Qu' (probability 0.96 at layer 28, 0.26 at the output). The lens follows the model's own copying behaviour rather than a meaningful answer, as expected.

![P(Paris) by layer](figures/gpt2_logit_lens_p_paris.png)

*Fig 1. Probability of ' Paris' at the last position, by layer (0 = embedding). The rise is abrupt between layers 24 and 27.*

---

## 4. GPT-2 tuned lens (`gpt2_tuned_lens`)

**Training.** 36 translators ($36\times(1280^2+1280)=$ **59,028,480** parameters), WikiText-2 train split cut into **37,744 blocks of 64 tokens**, batch 16, Adam (learning rate $10^{-3}$), **300 steps**. Summed KL loss: **134.9** at step 0, **46.6** at step 50, **42.5** at step 100, **41.1** at step 200, **41.5** at step 250 (the last printed step); it has nearly flattened after 100 steps.

**Eiffel prompt.**

| Lens | Top-1 flips | Jaggedness | Top-1 at layers 22–25 |
|---|---|---|---|
| plain | 7 | 2.59 | ' San' → ' Amsterdam' (0.08–0.15) |
| tuned | **4** | **1.65** | ' Paris' from layer 22 (0.03 → 0.11) |

The tuned lens already puts ' Paris' on top at layer 22, four layers earlier than the plain lens, but at lower confidence (0.50 at layer 26, 0.89 at layer 31 against 0.70 and 1.00).

**Seven prompts.**

| Prompt type | Prompt | Flips plain / tuned | Jaggedness plain / tuned |
|---|---|---|---|
| factual recall | The capital of Japan is | 5 / 4 | 2.67 / 1.93 |
| factual recall | Isaac Newton is famous for the theory of | 6 / 6 | 2.83 / 2.28 |
| induction | The quick brown fox … lazy | 2 / 8 | 2.20 / 1.30 |
| induction | Alice and Bob were friends. One day, Alice and | 5 / 6 | 2.17 / 1.47 |
| multi-hop | The author of Romeo and Juliet was born in the town of | 10 / 7 | 2.44 / 0.54 |
| ambiguous | The best programming language is | 12 / 5 | 1.84 / 1.06 |
| hallucination-prone | The capital of Australia is | 9 / 5 | 2.42 / 0.85 |

- **Smoother:** jaggedness is lower for the tuned lens on **all 7** prompts; flips are lower on 4, equal on 1 and higher on 2 (the two copying prompts, where the plain lens is already clean and the tuned lens adds early flips of low confidence).
- **Final answers are identical** (same top-1 at the last layer for all prompts, by construction).
- **Trade-off.** In late layers of factual-recall prompts the tuned lens is *less confident* than the plain lens (for *Japan* about 0.75 against 0.96 at its peak).

![Eiffel prompt, plain vs tuned](figures/gpt2_eiffel_plain_vs_tuned.png)

*Fig 2. GPT-2, Eiffel prompt. Left: top-1 probability by layer (tuned lens is non-trivial from the first layer and smoother). Right: flip count and jaggedness.*

![Seven prompts](figures/gpt2_seven_prompts_plain_vs_tuned.png)

*Fig 3. Seven prompts, top-1 probability by layer, plain (blue) and tuned (orange).*

![GPT-2 translator training](figures/gpt2_translator_training_loss.png)

*Fig 4. GPT-2 tuned-lens training loss (summed KL over 36 layers).*

---

## 5. Tuned lens for LLaVA-1.5-7B (`llava_tuned_lens`)

**Data.** The caching notebook (report 00) stored hidden states for 350 COCO val2014 images (5 batches of 70) under the prompt *"Describe this image in detail."* followed by the model's own generated caption (up to 100 tokens), at every layer and at image and caption positions (prompt-template tokens are dropped). 4 images overlapping with POPE were excluded: **346 images → 276 for training, 70 held out** (seed 42). The target is the model's own output distribution at every kept position.

**Training.** 32 translators of size $4096\times4096$ plus bias: **537,001,984 trainable parameters**. 20 epochs (about 5,500 steps, one image per step, all positions), summed KL over the 32 layers: **151.5** at step 0, 87.6 at step 20, 52.1 at step 200, 34.5 at step 640, roughly 15–42 in epochs 10–19 (noisy step to step). Checkpoints were saved after epochs 4, 9, 14 and 19.

**Result on the 70 held-out images (top-1 match with the real final output, all positions).**

| Layer index (0 = embedding output, 32 = final) | plain logit lens | tuned lens |
|---|---|---|
| 0 | 0.0020 | **0.356** |
| 5 | 0.0053 | 0.403 |
| 10 | 0.0121 | 0.456 |
| 15 | 0.0318 | 0.499 |
| 20 | 0.1214 | 0.571 |
| 25 | 0.2116 | **0.651** |
| 30 | 0.4093 | 0.775 |
| 31 | **0.5739** | **0.831** |
| 32 (final) | 1.000 | 1.000 |

![Tuned vs plain, LLaVA](figures/llava_tuned_vs_plain_top1_match.png)

*Fig 5. LLaVA-1.5-7B: top-1 match rate with the model's real output, by layer, on 70 held-out images. The plain logit lens stays near zero until about layer 15; the tuned lens is informative from the first layer.*

**Reading.**
- The plain logit lens is essentially blind until layer 15 (3%) and only reaches 12% at layer 20; the tuned lens already agrees with the model on a third of all positions at the first layer and improves smoothly with depth.
- At layer 31 the tuned lens agrees at 83%, against 57% for the plain lens: the last layer before the output is still not in the output basis, which the translator corrects.
- The tuned-lens agreement at *early* layers largely reflects frequent tokens at predictable positions (image tokens and generic caption words) rather than evidence of an early answer.

![LLaVA translator training loss](figures/llava_translator_training_loss.png)

*Fig 6. LLaVA tuned-lens training loss.*

---

## 6. Image versus text positions (`llava_tuned_lens_verification`)

The verification notebook reloads the saved checkpoint (`tuned_lens_llava.pt`), recovers the same **70 held-out images** from the stored image ids, confirms the **537,001,984** trainable parameters in 32 translators, and recomputes the match rate separately for image-token positions and caption-token positions.

![Position type](figures/llava_tuned_vs_plain_by_position_type.png)

*Fig 7. Top-1 match with the real output by layer, split by position type. Solid: tuned lens; dashed: plain logit lens. The notebook plots the curves without printing the values; numbers below are read off the figure.*

- Both lenses read **text positions better than image positions** at almost every layer; the gap is largest in the middle layers (tuned lens about 0.65 on text against about 0.47 on image at layer 15).
- The **tuned lens beats the plain lens on both position types at every layer** (for example, at layer 30 about 0.87 on text and 0.76 on image against about 0.63 and 0.37 for the plain lens).
- At the first layer the tuned lens is near 0.35–0.37 for both position types.

---

## Additional questions answered and observations

**What is the lens for?** It shows *when* the Yes/No decision becomes readable from the residual stream. It does not say which component writes it (reports 03–05).

**Does the tuned lens read earlier layers better than the plain lens?** Yes. Top-1 agreement with the final answer rises from 0.002 to 0.356 at layer 0, 0.212 to 0.651 at layer 25 and 0.574 to 0.831 at layer 31, so the plain lens under-reads early layers.

**Caveat.** Readable is not used: a decision visible at a layer need not be causally needed there. Only the patching stages test use.

---

## 7. Conclusions

1. The logit lens is correctly wired (last-layer reading equals the real logits to $10^{-5}$) but is noisy and uninformative in early and middle layers.
2. A tuned lens trained on 276 caption-position images gives a usable layer-by-layer reading of LLaVA: **35.6% top-1 agreement at the first layer, 65% at layer 25 and 83% at layer 31**, against 0.2%, 21% and 57% for the logit lens.
3. It is smoother than the plain lens on GPT-2 (jaggedness down on every prompt) at the cost of lower late-layer confidence.
4. The lens was used for orientation. The project's claims about where the Yes/No decision forms come from the exact methods of Stages 2–4 (DLA, patching, circuit tests).

---

## 8. What is not established

- **Agreement is not correctness.** A high match rate means the lens reproduces the model's own prediction, not that the layer "knows" the true answer.
- **Train/use mismatch.** The translators were trained on caption positions (image tokens and generated caption words), not on the last prompt token of a Yes/No question; they are not validated on that position. No hallucination claim in this project rests on the lens.
- **Small training set.** 276 images; no comparison across checkpoints (epochs 4/9/14/19) or against a lens trained on question positions.
- **Early-layer agreement.** It is not shown which token classes drive the 35.6% at layer 0.
- **GPT-2 study is qualitative.** Seven prompts; no confidence intervals.
- **Only LLaVA** has a tuned lens; Qwen2.5-VL and InternVL3 do not.

---

## 9. Reconciliation with the decks

| Statement | Source | Verified against | Status |
|---|---|---|---|
| 32 translators, 537M parameters, trained on cached COCO caption states, 70 images held out | progress deck, stage 1 | `llava_tuned_lens`: 537,001,984; 276/70 | ✔ |
| Layer 0: 0.2% → 35.6%; layer 25: 21% → 65% | progress deck | plain 0.0020 / tuned 0.3555; 0.2116 / 0.6506 | ✔ |
| Plain lens near zero until about layer 15, 57% at layer 31; tuned 83% at layer 31 | progress deck | 0.0318 at layer 15; 0.5739; 0.8310 | ✔ |
| Tuned lens beats the plain lens at image and text positions, text read better | progress deck | verification plot (values read from the figure) | ✔ |
| "Logit lens mentioned only as background" | progress deck | GPT-2 sanity notebook (Eiffel, wiring check) is the only logit-lens work | ✔ |
| Trained on caption positions, not question position; supporting evidence only | progress deck | training cell uses cached caption states, all positions | ✔ |

---

## 10. Source files

| Item | Location |
|---|---|
| GPT-2 logit-lens sanity check | `notebooks/01_logit_tuned_lens/gpt2_logit_lens_sanity.ipynb` |
| GPT-2 tuned lens | `gpt2_tuned_lens.ipynb` |
| LLaVA tuned-lens training and evaluation | `llava_tuned_lens.ipynb` (checkpoint `tuned_lens_llava.pt`; Kaggle dataset `tuned-lens-llava-all`) |
| Position-type split | `llava_tuned_lens_verification.ipynb` |
| Cached hidden states used for training | report 00 (`llava_hidden_state_cache`, Kaggle datasets `hidden-state-cache-llava-batch1…5`) |
| Figures | `figures/` (extracted from notebook outputs) |
