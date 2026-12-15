# 00 · Setup — Question bank, labels, splits and hidden-state caches

**Track:** main UGP, *Mechanistically localising attribute and relation hallucination in vision-language models* (setup for all later stages).
**Notebooks:** `notebooks/00_data_prep/trackb_pope_sampling.ipynb` and `notebooks/00_caching/` — `llava_hidden_state_cache`, `llava_unpooled_hidden_state_cache`, `llava_question_aware_cache`, `qwen_cache_relational`, `intern_cache_attribute`, `intern_cache_relation`.
**Models:** LLaVA-1.5-7B, Qwen2.5-VL-7B-Instruct, InternVL3-8B-hf. **Benchmarks:** POPE (object), AMBER (attribute, relation), Reefknot (relation).
**Authors:** Ponish Bhatia, Rohan Rajeev Bharadwaj (IIT Kanpur). Supervisor: Prof. Tushar Sandhan.

**Contents.** 0 Summary · 1 Questions asked and answered · 2 Pipeline · 3 The question bank (`trackb_pope_sampling`) · 4 Baseline error rates · 5 The caches · 6 Validation checks · 7 Cost and status · 8 Conclusions · 9 Not established · 10 Reconciliation with the deck · 11 Source files

---

## 0. Summary

- **Question bank.** One schema for all three benchmarks: **13,230** yes/no and multiple-choice questions in the first version (POPE 3,000; AMBER 9,292; Reefknot 938) and **17,492** in the version used by all later notebooks (Reefknot enlarged to 2,500 images). Splits are made **by image** (70 / 15 / 15) so that no image appears in two splits.
- **Ground truth for "hallucination".** A question counts as hallucinated when the model's own parsed answer differs from the benchmark label. On the first 13,222 parseable LLaVA answers the error rates are **object 10.6%** (319/3,000), **attribute 26.6%** (2,025/7,620) and **relation 34.5%** (897/2,602).
- **Four cached views of every question**, in the same schema for the three models: `p1` (the last prompt token, every layer — where the Yes/No forms), `p2` (mean over the question tokens), the pooled image tokens and the pooled vision-encoder output. A small unpooled cache (100 relation questions, per-patch) exists for LLaVA.
- **Validation.** In all three pipelines the last-layer hidden state through `lm_head` reproduces the model's logits to **0.0156**; the question span is located correctly in **50/50** checked questions; layer 0 is identical across questions; there are no NaN or inf values (Qwen, InternVL3 checked on 50 questions). The new LLaVA question-aware cache matches the old pooled cache (cosine similarity 1.00000, answers 50/50).
- **Cost.** LLaVA 0.54 s per question (6,506 relation questions in 58.3 min), Qwen 0.84 s, InternVL3 about 4.7–4.9 s (images of up to 3,328 tokens take about 7 s).
- **Stored notebook outputs for Qwen and InternVL3 show only partial runs** (about 2,500 of 6,506 / 7,628 questions logged); the caches were completed across resumed Kaggle sessions.

---

## 1. Questions asked and answered

| # | Question | Answer | Section |
|---|---|---|---|
| Q1 | What data do we study object / attribute / relation hallucination on, and how are the splits made? | POPE, AMBER and Reefknot in one schema; image-level 70/15/15 splits. | §3 |
| Q2 | How often does LLaVA hallucinate on each type? | Object 10.6%, attribute 26.6%, relation 34.5% (relation MCQ 59.8%). | §4 |
| Q3 | What exactly is cached so that later stages need no GPU for the forward pass? | `p1`, `p2`, pooled image tokens, pooled encoder embedding; plus answer logits. | §5 |
| Q4 | Is the same schema valid for three architectures with different resolution handling? | Yes, after rebuilding the empty-question template per image size for Qwen and InternVL3. | §5.3 |
| Q5 | Do cached states equal what the model actually computes? | Yes: last layer reproduces logits to 0.0156; spans decode to the question 50/50. | §6 |
| Q6 | Is the cache cheap enough for all questions? | LLaVA and Qwen yes (under 1 h per 6,506 questions); InternVL3 needs resumed sessions. | §7 |

---

## 2. Pipeline

```mermaid
flowchart TD
    A["POPE · AMBER · Reefknot<br/>(official repositories)"] --> B["unified question list<br/>image_id · question_id · text · label · format · type"]
    B --> C["image-level splits<br/>70 / 15 / 15"]
    B --> D["model answers each question<br/>(LLaVA, 5 new tokens)"]
    D --> E["parse yes / no · compare with label<br/>→ labeled_examples.json"]
    B --> F["question-aware cache<br/>(LLaVA, Qwen2.5-VL, InternVL3)"]
    F --> G["p1 · p2 · pooled image · encoder embedding<br/>· answer logits"]
    G --> H["Stages 1–4:<br/>lenses · probes · DLA · ATP · patching"]
    E --> H
```

---

## 3. The question bank (`trackb_pope_sampling`)

| Source | Type | Questions | How built |
|---|---|---|---|
| POPE | object | 3,000 | POPE "random" setting, 500 COCO val2014 images × 6 questions (`--sample_num 3 --img_num 500`); label yes/no |
| AMBER | attribute + relation | 9,292 | AMBER discriminative questions (7,628 attribute, 1,664 relation) |
| Reefknot | relation | 938 (first version) → 5,200 (final; by subtraction from the 17,492 total) | images sampled, not questions, stratified by perception / cognitive relation type (500 images, then 2,500); YES/NO and multiple-choice questions kept, with `relation_type` stored |
| **Total** | | **13,230 → 17,492** | |

- **Schema.** `image_id`, `question_id` (`pope_*`, `amber_*`, `reefknot_*`), `question_text`, `ground_truth_answer`, `answer_format` (`yes_no` / `mcq`), `hallucination_type` (object / attribute / relation).
- **Splits** are made on images with seed 42 (70% train, 15% validation, 15% test): POPE 350 / 75 / 75 images, AMBER 702 / 150 / 152, Reefknot 350 / 75 / 75 in the first version and **1,750 / 375 / 375 (2,500 images)** in the final one. Splitting by image prevents the same picture from appearing in training and testing.
- **A caption-based object labeller** was also built (COCO annotations, the CHAIR synonym list and lemmatisation) to label objects mentioned in captions as real or hallucinated; the discriminative POPE questions are the primary object benchmark (the notebook says so explicitly), and the caption labeller is a secondary tool.
- **Cross-check of the final counts.** 17,492 total − 358 Reefknot multiple-choice questions = **17,134** yes/no questions = 7,628 attribute + 3,000 object + 6,506 relation, the figure used in report 03; the 6,506 relation yes/no questions are AMBER 1,664 + Reefknot 4,842 (by subtraction).
- **Later notebooks assert the version.** Question-aware caching asserts `len(all_questions) == 17492` (dataset `vlm-questions`, version 2).

---

## 4. Baseline error rates (labelling by the model's own answers)

The answers stored by the first LLaVA question caches (`discriminative-cache-{pope,amber,reefknot}`) are parsed (`yes`/`no` at the start of the answer, otherwise the only of the two words present; multiple choice: the first letter) and compared with the label. Of 13,230 questions, **13,222 parse**; 8 do not (for example *"There are three oranges"*).

| Type | Source / format | Wrong | Total | Error rate |
|---|---|---|---|---|
| attribute | AMBER, yes/no | 2,025 | 7,620 | 26.6% |
| object | POPE, yes/no | 319 | 3,000 | 10.6% |
| relation | AMBER, yes/no | 470 | 1,664 | 28.2% |
| relation | Reefknot, yes/no | 213 | 580 | 36.7% |
| relation | Reefknot, multiple choice | 214 | 358 | 59.8% |
| relation (all) | | 897 | 2,602 | 34.5% |

![LLaVA baseline error rates](figures/fig01_llava_baseline_error_rates.png)

*Fig 1. LLaVA-1.5-7B baseline accuracy by benchmark and format on the first question bank (13,222 parseable answers). Object hallucination is the least frequent; relation multiple choice the most.*

**Reading.** The object control is mostly solved by LLaVA (10.6% wrong); attribute and relation questions, the focus of the project, are wrong 2.5–3 times as often. The false-yes sets used later (report 04 onward) come from these answers and from the logits cached in the question-aware cache.

---

## 5. The caches

### 5.1 Caption cache (`llava_hidden_state_cache`) — for the lens

For 350 random COCO val2014 images (5 batches of 70, seed 42) LLaVA generates a caption (*"Describe this image in detail."*, greedy, up to 100 new tokens); a second, teacher-forced pass over prompt + caption stores **all 33 hidden states** (embedding output plus 32 layers) at the kept positions (image tokens and caption tokens; the fixed template is dropped), with boolean masks `is_image_at_keep` / `is_caption_at_keep` and the model's real output distribution `target_probs`. A wiring check asserts that the last hidden state through `lm_head` reproduces `target_probs` (tolerance 0.03). These states train the tuned lens (report 01). The notebook also draws per-patch heat-maps of the logit-lens probability of chosen words (for example "gun", "nintendo", "floor") over the image, as a qualitative check.

### 5.2 Discriminative caches (`llava_hidden_state_cache`, cells 9–15)

For every AMBER question the model answers with up to 5 new tokens (stored as `answer_text`), then a teacher-forced pass stores the image-token **mean** at all 33 layers (`pooled_hidden_states`, 33 × 4,096) and the mean vision-encoder embedding. The first version took about **1.2 s per question** (ETA about 3 h for 9,292) and wrote one file per 200 questions (`discriminative-cache-amber`; similar caches exist for POPE and Reefknot). This version has no question-position states and was superseded by 5.3.

### 5.3 Question-aware caches (`llava_question_aware_cache`, `qwen_cache_relational`, `intern_cache_*`)

One forward pass over the real question (no generation) stores, for every question:

| Field | Content |
|---|---|
| `p1_hidden` | hidden state at the **last prompt token**, every layer (this is where the Yes/No decision is read) |
| `p2_hidden` | mean over the **question tokens**, every layer (sees the image through attention because the question comes after the image tokens) |
| `pooled_image_hidden` | mean over the **image tokens**, every layer (cannot depend on the question because of causal masking) |
| `pooled_encoder_embedding` | mean vision-module output (a forward hook; before the projector for LLaVA, after it for Qwen and InternVL3) |
| `answer_logits`, `answer_text`, `span_text` | logits at the last position, the decoded top token and the decoded question span |

| | LLaVA-1.5-7B | Qwen2.5-VL-7B | InternVL3-8B |
|---|---|---|---|
| Hidden states stored per question | 33 × 4,096 | 29 × 3,584 | 29 × 3,584 |
| Language-model layers | 32 | 28 | 28 |
| Image tokens | 576, fixed | dynamic (260–1,008 in the validation sample; pixels bounded between 256 × 28² and 1,024 × 28²) | 256 per 448-pixel tile, dynamic (256–3,328 in the sample) |
| Questions in the stored notebooks | relation yes/no 6,506 | relation yes/no 6,506 | attribute yes/no 7,628, relation yes/no 6,506 |
| Hidden dimension | 4,096 | 3,584 | 3,584 |

**Finding the question span.** The question tokens are located by tokenising the same template with an **empty question** and diffing against the real input: the first differing position from the left and from the right bound the span. For LLaVA a single blank 336×336 image suffices because the image-token count is fixed. For Qwen2.5-VL and InternVL3 the number of image tokens depends on the image size, so the empty template is **rebuilt per image on a blank image of the same size** (an initial global template would silently misalign the span). Qwen's notebook records this as the fix over an earlier draft that used a global template.

**Cross-model comparison** is therefore by relative depth, not layer index, and the schema keeps the same field names in all three models.

---

## 6. Validation checks (all taken from stored notebook outputs)

| Check | LLaVA | Qwen2.5-VL | InternVL3 (attribute / relation) |
|---|---|---|---|
| `lm_head(p1_hidden[-1])` against the real logits, max abs. error | 0.0156 | 0.0156 | 0.0156 / 0.0156 |
| Extra final norm applied on top (wrong convention), max abs. error | – | 13.39 | 16.78 / 23.84 |
| Layer 0 of `p1` identical across questions | yes | yes | yes / yes |
| Question span decodes to the question | 50/50 (new cache); 6,506/6,506, 0 mismatches in the full run | 50/50 | 50/50 / 50/50 |
| NaN / inf in 50 validated questions | – | – | 0 / 0 |
| Entries per question | 33 | – | 29 (expected 29) |
| Seconds per question (50-question check) | 0.57 | 0.80 | 4.91 / 4.42 |

- **Final-layer convention.** `hidden_states[-1]` is **already after the final norm** in all three models, so no extra norm is applied when reading the last layer; applying one gives errors of 13–24 logits.
- **Regression against the old cache (LLaVA).** On 50 AMBER questions the new question-aware pipeline gives the same answers as the old discriminative cache (50/50), cosine similarity of pooled image states **1.00000** (minimum over layers and questions), and 0.57 s per question.
- **Answer format.** Some answers start with a word other than yes/no (for example *"The"*): Qwen relation has **93 of 6,506** such answers (the progress deck gives 11.6% for the Qwen attribute cache), so correctness is derived from the answer **logits** later (report 02 onward) rather than from the generated text.

---

## 7. Cost and status

![Caching cost per question](figures/fig02_caching_cost_per_question.png)

*Fig 2. Last logged average time per question in the stored notebook outputs.*

| Run | Questions | Time per question | Total |
|---|---|---|---|
| LLaVA discriminative (AMBER, pooled) | 9,292 | 1.2 s | about 3 h (ETA at start) |
| LLaVA question-aware (relation) | 6,506 (33 files, 0 skipped) | 0.54 s | **58.3 min** |
| Qwen2.5-VL question-aware (relation) | 6,506 | 0.55–0.84 s | about 1 h (ETA 60 min at start) |
| InternVL3 question-aware (attribute) | 7,628 | 4.9–7.1 s | ETA about 7–15 h |
| InternVL3 question-aware (relation) | 6,506 | 4.7 s | ETA about 5 h |

- Each notebook uploads every 250 questions (200 for LLaVA) to a Kaggle dataset and can **resume** from the dataset after an interrupted session. The stored outputs for Qwen and InternVL3 therefore end at about 2,500–2,600 questions although the caches were completed later (progress deck, status line: Qwen attribute cache complete; Qwen and InternVL relation and InternVL attribute needed resumed sessions).
- **Unpooled diagnostic** (`llava_unpooled_hidden_state_cache`): per-patch states (33 × 576 × 4,096) and encoder patch embeddings for **100 relation questions (50 correct, 50 hallucinated, matched sample from the labelled set)**, about 157 MB per question (projected 15.7 GB), 0 skipped, 0 errors. It exists because pooling discards spatial detail.

---

## Additional questions answered and observations

**Why yes/no questions?** Captions rarely state attributes and relations reliably, whereas a yes/no answer gives one clean logit difference at one position. Every later stage (probes, DLA, ATP, patching) therefore reads the same quantity. The cost is that this is not free-form generation.

**Why these datasets?** AMBER (attribute and relation), Reefknot (relation, expanded to 2,500 images) and POPE (object; the reference and the basis of the companion tracks) cover the three question types with labelled yes/no answers.

**Why LLaVA-1.5-7B first?** It is the primary model (32 layers, open, fully cached) and the only independent family. Qwen2.5-VL-7B and InternVL3-8B are replications, and the two share a language-model lineage, so their agreement is not independent evidence.

**Data-quality fixes.** A letter-case bug in the Reefknot multiple-choice answers was found and fixed and the labels were rebuilt. An earlier probe version used pooled image features and partly wrong labels and was redone (report 02).

**Why LLaVA-1.5 as the primary model?** Earlier hallucination-circuit work used LLaVA, so the pipeline could be checked against published results. Qwen2.5-VL and InternVL3 connect vision to the language model differently, which makes them useful tests of generality (but see the shared-lineage caveat above).

**What does the closest published work cover?** The Dual-Pathway paper (arXiv 2605.13156) studies object existence only; attribute and relation errors had been measured for frequency and attacked with decoding tricks, but not localised inside the model. This is the gap the project addresses.

**Why was Reefknot enlarged?** The stated reason is that relation had too few false yes answers; the stored outputs do not print the post-enlargement breakdown (see §9).

---

## 8. Conclusions

1. All later results rest on one question bank (17,492 questions; image-level splits) and one cache schema shared by three models, validated by direct comparison against the models' own logits.
2. LLaVA's error rate rises from object (10.6%) to attribute (26.6%) to relation (34.5%), which is why attribute and relation are the focus.
3. For dynamic-resolution models the empty-question template must be rebuilt per image; otherwise the question span is wrong.
4. The Yes/No decision is read at `p1` (last prompt token); the pooled views are for probing and the lens, not for patching.

---

## 9. What is not established

- **The labels are the model's own answers compared with benchmark labels**; benchmark label noise is not quantified (report 07 notes a prepared manual audit with no recorded outcome).
- **Error rates in §4 are for the first 13,222 questions** with generated-text parsing; later analyses recompute correctness from logits on the 17,492-question bank, so numbers can differ slightly.
- **The stored outputs of the Qwen and InternVL3 runs are partial logs**, so completion counts for those caches are from the progress deck, not from the stored notebook outputs.
- **Reefknot enlargement.** The breakdown of the final 5,200 Reefknot questions is not printed in the stored outputs (only the total 17,492 and 2,500 images).
- **InternVL3 image-token budget** is not capped (`MAX_TILES = None`); the effect of the tile count on results is not tested.

---

## 10. Reconciliation with the progress deck

| Statement | Source | Verified against | Status |
|---|---|---|---|
| Four cached views: p1, p2, pooled image, encoder | progress deck, setup | field list in `llava_question_aware_cache` | ✔ |
| 33 × 4,096 (LLaVA), 29 × 3,584 (Qwen, InternVL3) | progress deck | hidden-state counts and validation | ✔ |
| Image tokens 576 fixed; Qwen 266–1,014 dynamic; InternVL3 256 per tile | progress deck | 260–1,008 and 256–3,328 in the 50-question validation samples | ✔ (ranges depend on the sample) |
| About 0.54 s per question for LLaVA relation | progress deck | 0.54 s/question, 58.3 min | ✔ |
| Span validation 50/50; `lm_head` on `p1` matches logits to 0.0156 | progress deck | validation cells | ✔ |
| Pooled image cannot see the question; p2 sees the image | progress deck | causal masking; question after image tokens | ✔ (design argument) |
| Unpooled cache of 100 relation questions | progress deck | `llava_unpooled_hidden_state_cache`: 100 entries | ✔ |
| InternVL3 3,328-token images take about 7 s | progress deck | 7.1 s/question when most images have 3,328 tokens | ✔ |
| 11.6% non-yes/no answers in Qwen attribute | progress deck | not in the stored notebook (Qwen relation: 93/6,506 = 1.4%) | not checkable here |

---

## 11. Source files

| Item | Location |
|---|---|
| Question bank, splits, labels | `notebooks/00_data_prep/trackb_pope_sampling.ipynb` (Kaggle datasets `vlm-questions`, `vlm-splits`, `vlm-labeled-examples`) |
| LLaVA caption and discriminative caches | `notebooks/00_caching/llava_hidden_state_cache.ipynb` |
| LLaVA question-aware cache | `llava_question_aware_cache.ipynb` (dataset `question-aware-cache-relation`) |
| LLaVA unpooled diagnostic | `llava_unpooled_hidden_state_cache.ipynb` (dataset `unpooled-diagnostic-relation`) |
| Qwen2.5-VL cache | `qwen_cache_relational.ipynb` (dataset `question-aware-cache-qwen25vl-relation`) |
| InternVL3 caches | `intern_cache_attribute.ipynb`, `intern_cache_relation.ipynb` (datasets `question-aware-cache-internvl3-{attribute,relation}`) |
| Figures | `figures/` (drawn from the table values above) |
