# Data Layout

<div align="right">
<a href="../README.md">English README</a> &nbsp;|&nbsp; <a href="../README.zh-CN.md">中文 README</a>
</div>

REC does not redistribute third-party raw essays. Obtain the public datasets under their original terms and keep restricted material outside version control.

## Sources

- **ASAP++ trait annotations:** <https://doi.org/10.63317/4pmfncubhk6c>
- **ASAP original essays (Kaggle):** <https://www.kaggle.com/competitions/asap-aes>

## Canonical Prompt JSON

Place the eight canonical prompt files under `data/asapp_plus/`:

```text
data/asapp_plus/
  P1.json
  P2.json
  ...
  P8.json
```

Each file uses the following schema (with optional `source_text` for source-dependent prompts **P3–P6**):

```json
{
  "prompt_id": "P3",
  "prompt_text": "...",
  "source_text": "...",
  "traits": ["CT", "PA", "LNG", "NAR"],
  "valid_scores": {
    "CT": [0, 1, 2, 3],
    "PA": [0, 1, 2, 3],
    "LNG": [0, 1, 2, 3],
    "NAR": [0, 1, 2, 3]
  },
  "rubrics": {
    "CT": "...",
    "PA": "...",
    "LNG": "...",
    "NAR": "..."
  },
  "essays": [
    {"essay_id": "1", "text": "...", "scores": {"CT": 2, "PA": 3, "LNG": 2, "NAR": 2}}
  ]
}
```

Trait names are normalized to the eight cross-prompt constructs (`CT, ORG, WC, SF, CON, PA, LNG, NAR`). Single-prompt traits (`Style`, `Voice`) are excluded, and structurally unavailable traits are masked rather than zero-filled.

## Evidence Annotations (`evidence_annotations.json`)

Used by `scripts/evidence_eval.py` for independent 24 construct–granularity ranking evaluation (`AP+` with label `2` as direct evidence; `nDCG` over graded labels `{0, 1, 2}`):

```json
{
  "<essay_id>": {
    "<trait>": {
      "sentence": [0, 2, 1, ...],
      "paragraph": [2, 0, ...],
      "transition": [1, 2, ...]
    }
  }
}
```

## Controlled Revision Pairs (`revision_pairs.json`)

Used by `scripts/train.py` (source-prompt training split only) and `scripts/behavior_eval.py`:

```json
{
  "items": [
    {
      "pair_id": "P1_101_0",
      "prompt_id": "P1",
      "essay_id": "101",
      "revised_text": "...",
      "edit_family": "paragraph_order",
      "d_direction": -1,
      "dsu_labels": {"CT": "U", "ORG": "D", "WC": "S", "SF": "S", "CON": "S"},
      "human_deltas": {"CT": 0, "ORG": -1, "WC": 0, "SF": 0, "CON": 0}
    }
  ]
}
```

## Repository Hygiene

Do not commit raw third-party essays, pretrained checkpoints, or generated output directories.
