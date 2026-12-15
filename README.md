# VLM-Interpretability

**Mechanistically localising attribute and relation hallucination in vision-language models.**
Undergraduate project, IIT Kanpur. Authors: Rohan Rajeev Bharadwaj and Ponish Bhatia. Supervisor: Prof. Tushar Sandhan.

## The question

Object hallucination in vision-language models (VLMs) has a known circuit. Do attribute and relation hallucinations use the same one? We study yes/no questions and read the answer as

$$\Delta = \operatorname{logit}(\text{Yes}) - \operatorname{logit}(\text{No})$$

at the last prompt token, signed so that positive means correct.

## Main findings

- Attribute and relation hallucinations share the answer-writing gate with object hallucination, but there is no separate hallucination pathway.
- In LLaVA-1.5-7B, the L16, L17 and L18 MLPs drive attribute false yes, while L16 H15 and the L28 MLP oppose them. Qwen2.5-VL-7B has the same kind of picture, with the L15 MLP as the driver.
- The circuit acts as a dial, not a switch: effects are 0.1–0.3 logits, and scaling it moves right and wrong answers together.
- Relation errors leave no clear last-position signature.
- Companion tracks: a JEPA encoder swap (same mechanism, less evidence) and a neuroscience analogue (an in-prompt prior acts as an additive offset on gratings but is a weak lever on POPE).

Limits: LLaVA is the only independent model family, objects were not run through our own pipeline, the relation mechanism is untested, and several samples are small. Full details are in the reports.

## Models and data

| | |
|---|---|
| Models | LLaVA-1.5-7B (primary), Qwen2.5-VL-7B, InternVL3-8B; JEPA-Vicuna and a CLIP projector-only control for the encoder-swap track |
| Data | POPE (object), AMBER (attribute, relation), Reefknot (relation) |

## Repository layout

```
notebooks/                         all analysis code, one folder per stage
  00_caching                       hidden-state and question-aware caches (LLaVA, Qwen, InternVL3)
  00_data_prep                     question bank sampling
  01_logit_tuned_lens              logit and tuned lens (GPT-2 sanity check, LLaVA)
  02_probing                       linear probes for false yes vs true yes
  03_dla                           direct logit attribution
  04_atp                           attribution patching (screen)
  05_activation_patching           exact and path patching
  06_circuit_testing               necessity, sufficiency and interventions
  07_cross_model_comparison        error modes, label audit, shared pathway
  08_jepa_encoder_swap             JEPA-Vicuna vs LLaVA-1.5 (companion track)
  09_neuroscience_prior_vs_evidence  prior-vs-evidence on gratings, mice and POPE (companion track)
results and observations/          one written report per notebook folder, plus an index
outputs/                           raw output files produced by the notebooks (large; .npz and similar)
```

## Where to start

1. Read [`results and observations/README.md`](results%20and%20observations/README.md). It has the index of reports, shared definitions and open items.
2. Open the report for the stage you care about. Each states the questions asked, the answers, the key tables and figures, what is *not* established, and the source notebooks.
3. Re-run a stage from its folder in `notebooks/`. Stages build on the caches from `00_caching`, so run those first.

## Running the notebooks

The notebooks need a GPU and were run in hosted GPU notebook environments. There is no pinned environment file yet. The main dependencies are PyTorch, Hugging Face `transformers`, and the usual scientific Python stack (numpy, pandas, scikit-learn, matplotlib).

## Conventions

- Paths inside notebooks may still point at the original hosted environments; adjust data and cache paths before re-running.
- Notebook folders are numbered by stage. Notebook contents were not changed when the repository was reorganised.
- Math in the reports is LaTeX and the diagrams are Mermaid.
