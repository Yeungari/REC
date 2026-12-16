"""Convert raw per-prompt essay files into the canonical dataset schema.

Expected raw layout under ``--raw-dir``::

    prompts.json        {"P1": {"prompt_text": "...",
                                "source_text": "...",   # optional (P3-P6)
                                "rubrics": {"content": "..."},
                                "valid_scores": {"content": [1, 2, ...]}}, ...}
    P1.json             [{"essay_id": "1", "text": "...", "content": 4,
                          "organization": 3, ...}, ...]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from rec.data.dataset import normalize_trait


def load_prompt_config(path: str) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, dict] = {}
    for pid, conf in raw.items():
        out[pid] = {
            "prompt_text": conf.get("prompt_text", ""),
            "source_text": conf.get("source_text", ""),
            "rubrics": {normalize_trait(k): v for k, v in conf.get("rubrics", {}).items()},
            "valid_scores": {
                normalize_trait(k): sorted(v)
                for k, v in conf.get("valid_scores", {}).items()
            },
            "traits": [normalize_trait(t) for t in conf.get("traits", [])],
        }
    return out


def load_raw_essays(raw_dir: str) -> Dict[str, List[dict]]:
    single = os.path.join(raw_dir, "essays.json")
    if os.path.exists(single):
        with open(single, "r", encoding="utf-8") as f:
            return json.load(f)
    out: Dict[str, List[dict]] = {}
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith(".json") or fname == "prompts.json":
            continue
        pid = fname[:-5]
        with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
            out[pid] = json.load(f)
    return out


def convert_essay(essay: dict) -> dict:
    scores: Dict[str, int] = {}
    text = essay.get("text") or essay.get("essay") or ""
    nested = essay.get("scores")
    if isinstance(nested, dict):
        for k, v in nested.items():
            try:
                scores[normalize_trait(k)] = int(v)
            except (TypeError, ValueError):
                continue
    for key, value in essay.items():
        if key in ("essay_id", "id", "text", "essay", "scores"):
            continue
        try:
            scores[normalize_trait(key)] = int(value)
        except (TypeError, ValueError):
            continue
    eid = str(essay.get("essay_id") or essay.get("id") or "")
    return {"essay_id": eid, "text": text, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    prompts = load_prompt_config(os.path.join(args.raw_dir, "prompts.json"))
    raw_essays = load_raw_essays(args.raw_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    for pid, conf in prompts.items():
        essays = raw_essays.get(pid, [])
        traits = conf["traits"] or sorted({t for e in essays for t in convert_essay(e)["scores"]})
        canonical = {
            "prompt_id": pid,
            "prompt_text": conf["prompt_text"],
            "source_text": conf["source_text"],
            "traits": traits,
            "valid_scores": conf["valid_scores"],
            "rubrics": conf["rubrics"],
            "essays": [convert_essay(e) for e in essays],
        }
        with open(os.path.join(args.out_dir, f"{pid}.json"), "w", encoding="utf-8") as f:
            json.dump(canonical, f, ensure_ascii=False, indent=1)
        print(f"{pid}: {len(essays)} essays, traits={traits}")


if __name__ == "__main__":
    main()
