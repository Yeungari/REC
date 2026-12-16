"""Report sample counts, trait availability, and sentence/paragraph/transition unit statistics."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from transformers import AutoTokenizer
from rec.config import Config
from rec.data.dataset import load_dataset
from rec.tokenization import EssayTokenizer


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/asapp.yaml")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--output", default=None)
    args = ap.parse_args(); cfg = Config.from_yaml(args.config); data = load_dataset(args.data_dir)
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    et = EssayTokenizer(tok, cfg.model.window_len, cfg.model.window_stride, cfg.model.max_windows,
                        cfg.model.max_sentences, cfg.model.max_paragraphs)
    union_traits = sorted({t for meta, _ in data.values() for t in meta.traits})
    report = {"prompts": {}, "total_essays": 0, "union_traits": union_traits}
    for pid, (meta, essays) in sorted(data.items()):
        c = Counter(); failures = []
        for e in essays:
            try:
                te = et.tokenize(e.text)
                c["windows"] += te.n_windows
                c["sentences"] += te.n_sentences
                c["paragraphs"] += te.n_paragraphs
                c["transitions"] += len(te.transition_pairs)
            except Exception as exc:
                failures.append({"essay_id": e.essay_id, "error": type(exc).__name__})
        n = len(essays); report["total_essays"] += n
        report["prompts"][pid] = {
            "n": n, "traits": meta.traits, "structurally_unavailable_traits": [t for t in union_traits if t not in meta.traits],
            "valid_scores": meta.valid_scores, "source_dependent": bool(meta.source_text),
            "unit_totals": dict(c),
            "unit_means": {k: (v/n if n else 0.0) for k,v in c.items()},
            "parse_failures": failures,
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f: json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__": main()
