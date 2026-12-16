# REC — Rubric-Guided Evidence Consistency for Cross-Prompt Automated Essay Scoring

> **Language:** [简体中文](README.zh-CN.md) · **English**

**REC** is a rubric-conditioned multi-granularity framework for cross-prompt analytic essay scoring, independent evidence alignment, and selective revision-response evaluation.

<p align="center">
<img src="docs/images/framework.png" alt="Overview of the four-branch REC framework">
<br>
<em><b>Figure 1.</b> Overview of the rubric-guided evidence consistency (REC) framework.</em>
</p>

---

## Key Design

| Component | Description |
| --- | --- |
| **Prompt & Source Context** | Encodes task instructions (≤128 tokens), complete reading passages for source-dependent prompts **P3–P6** via overlapping 256/192 windows (all windows retained), and trait-specific rubrics (≤192 tokens) into prompt–trait queries `q_{pk}`. |
| **Four-Branch Representations** | Builds **sentence** (`h_i`, token mean pooling), **paragraph** (`g_j`, learnable attention over sentences), directed **adjacent-paragraph transition** (`d_j = GELU(W_d [g_j; g_{j+1}; g_{j+1} - g_j] + b_d)`), and **document** (`z_{document,k} = W_{doc} v_n`, attention over window `[CLS]` summaries) representations from shared RoBERTa-base overlapping windows. |
| **Sparse Evidence & Four-Branch Gate** | Applies **Sparsemax** matching over `{sentence, paragraph, transition}` while keeping the document branch out of sparse selection; fuses available branches via a trait-conditioned four-branch Softmax gate (masking absent/ablated branches before Softmax) before the `768 × 1536` trait-scoring head. |
| **Two-Stage D/S/U Revision Consistency** | Classifies revision-pair trait records into **D** (Direct target; hinge direction loss on `D*`), **S** (Stable; tolerance SmoothL1 loss on `S*`), and **U** (Uncertain / context-activated secondary coupling; unconstrained in Full REC). |
| **Unified Training Protocol** | Fixed AdamW `lr = 2e-5`, `lambda_d = 0.30`, `lambda_s = 0.10`, `SmoothL1 beta = 1.0`, 5 paired seeds (`12, 22, 32, 42, 52`), max 10 epochs (patience 2). A single checkpoint per fold and seed is selected strictly by source-validation **Prompt-macro QWK** and reused across static scoring, evidence ranking, gate weights, and revision-response evaluation. |

---

## Repository Layout

```text
rec/
  config.py                 dataclasses + YAML loader (lr=2e-5, ld=0.30, ls=0.10, unified QWK checkpoint)
  tokenization.py           sentence/paragraph splitting, overlapping 256/192 essay & source windows
  data/
    dataset.py              canonical schema, 90/10 original-essay ID split, D*/S*/U eligibility masks
    modifications.py        four edit families and two-stage candidate D/S/U edit–rubric mappings
  models/
    rec.py                  four-branch REC, Rubric-Pooled, and RoBERTa-MT architectures
    losses.py               original-essay score loss + five D/S/U consistency modes
    moose_adapter.py        D/S/U consistency objective wrapper for MOOSE + D/S/U
  evaluation/
    metrics.py              QWK, Normalized MAE, AP+, nDCG, D/S/U revision metrics, Bootstrap/t/Holm inference
  trainer.py                AdamW training, early stopping, unified source-val QWK checkpoint selection
  checkpoint.py             checkpoint loading helpers (eval mode by default)
scripts/
  prepare_data.py           convert raw prompt/essay files (incl. optional source_text) to canonical JSON
  audit_data.py             verify prompt counts, trait availability, and candidate unit statistics
  train.py                  8-fold leave-one-prompt CV training (all 10 core configs & 4 architecture ablations)
  evaluate.py               held-out static scoring evaluation (Prompt-macro QWK, Trait-macro QWK, NMAE)
  export_predictions.py     export long-format static predictions for paired cross-model inference
  statistical_analysis.py   paired prompt-level t-CI (df=7), bootstrap CI, exact sign-flip & Holm adjustment
  evidence_eval.py          24 trait–granularity AP+ / nDCG evaluation, gate weights, 10k bootstrap & Holm
  behavior_eval.py          continuous & discrete D/S/U revision-response evaluation + paired Bootstrap CI
config/asapp.yaml           default configuration matching the frozen manuscript protocol
tests/test_core.py          offline unit test suite (no HuggingFace download required)
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Data Availability

Third-party ASAP / ASAP++ raw essays are not redistributed in this repository and must be obtained under their original terms:
- **ASAP++ trait annotations**: <https://doi.org/10.63317/4pmfncubhk6c>
- **ASAP original essays**: <https://www.kaggle.com/competitions/asap-aes>

See [`data/README.md`](data/README.md) for the canonical prompt JSON, evidence annotation, and controlled revision-pair schemas.

---

## Training & Evaluation

**8-fold leave-one-prompt training (Full REC, unified source-val Prompt-macro QWK checkpoint):**

```bash
python scripts/train.py --config config/asapp.yaml     --data-dir data/asapp_plus --revision-pairs data/revision_pairs.json     --seed 12 --output-dir output/full_rec_s12
```

**Structural baselines, consistency contrasts, and architecture ablations:**

```bash
# Rubric-Pooled + D/S/U
python scripts/train.py --data-dir data/asapp_plus --revision-pairs data/revision_pairs.json --arch rubric_pooled

# Consistency contrasts: none | d_only | s_weight_matched | u_all_s
python scripts/train.py --data-dir data/asapp_plus --revision-pairs data/revision_pairs.json --consistency-mode u_all_s

# Architecture ablations: --no-paragraph | --no-transition | --no-document | --irrelevant-rubric
python scripts/train.py --data-dir data/asapp_plus --revision-pairs data/revision_pairs.json --no-transition
```

**Independent evidence ranking (24 trait–granularity combinations, AP+, nDCG, gate weights, Holm-adjusted inference):**

```bash
python scripts/evidence_eval.py --config config/asapp.yaml     --data-dir data/asapp_plus --checkpoint output/full_rec_s12/fold_P1/model.pt     --test-prompt P1 --annotations data/evidence_annotations.json --baseline roberta_direct
```

**Controlled D/S/U revision response (continuous & discrete Macro-F1, Change MAE, subgroup rates):**

```bash
python scripts/behavior_eval.py --config config/asapp.yaml     --data-dir data/asapp_plus --checkpoint output/full_rec_s12/fold_P1/model.pt     --test-prompt P1 --pairs data/revision_pairs.json
```

---

## Offline Verification

```bash
PYTHONPATH=. python3 tests/test_core.py
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
