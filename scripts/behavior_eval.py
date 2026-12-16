"""D/S/U controlled revision-response evaluation (continuous, discrete, and paired Bootstrap CI)."""
from __future__ import annotations

import argparse
from typing import Dict, List

from transformers import AutoTokenizer

from rec.checkpoint import load_model
from rec.config import Config
from rec.data.dataset import load_dataset, load_revision_pairs, normalized_step
from rec.data.modifications import get_dsu_mapping
from rec.evaluation.metrics import compute_dsu_metrics, stratified_paired_bootstrap_ci
from rec.tokenization import EssayTokenizer, encode_field
from rec.trainer import evaluate_revision_loader
from rec.utils import get_logger, set_seed


def build_eval_items(meta, essays, rev_pairs, et: EssayTokenizer, cfg: Config) -> List[dict]:
    essays_by_id = {e.essay_id: e for e in essays}
    prompt_ids, prompt_mask = encode_field(et.tokenizer, meta.prompt_text, cfg.model.max_prompt_len)
    source_tok = et.tokenize_source(meta.source_text)

    rubric_ids_list, rubric_mask_list = [], []
    for trait in meta.traits:
        rids, rmask = encode_field(et.tokenizer, meta.rubrics.get(trait, ""), cfg.model.max_rubric_len)
        rubric_ids_list.append(rids)
        rubric_mask_list.append(rmask)
    import torch

    pad_id = et.tokenizer.pad_token_id if et.tokenizer.pad_token_id is not None else 0
    max_r = max(r.shape[0] for r in rubric_ids_list)
    pad_ids = lambda t: torch.nn.functional.pad(t, (0, max_r - t.shape[0]), value=pad_id)
    pad_msk = lambda t: torch.nn.functional.pad(t, (0, max_r - t.shape[0]), value=False)
    rubric_ids = torch.stack([pad_ids(r) for r in rubric_ids_list])
    rubric_mask = torch.stack([pad_msk(m) for m in rubric_mask_list])

    items: List[dict] = []
    for (pid, eid), pair in sorted(rev_pairs.items()):
        if pid != meta.prompt_id or eid not in essays_by_id:
            continue
        essay = essays_by_id[eid]
        te_orig = et.tokenize(essay.text)
        te_rev = et.tokenize(pair.revised_text)
        dsu_map = pair.dsu_labels or get_dsu_mapping(pid, pair.edit_family, meta.traits)
        avail = torch.tensor([t in essay.scores for t in meta.traits], dtype=torch.bool)
        steps = torch.tensor(
            [normalized_step(meta.valid_scores[t]) for t in meta.traits], dtype=torch.float32
        )
        human_deltas_norm: Dict[str, float] = {}
        for t in meta.traits:
            lo, hi = min(meta.valid_scores[t]), max(meta.valid_scores[t])
            span = float(max(1, hi - lo))
            human_deltas_norm[t] = float(pair.human_deltas.get(t, 0.0)) / span

        items.append(
            {
                "pair_id": pair.pair_id,
                "essay_id": eid,
                "prompt_id": pid,
                "prompt_ids": prompt_ids,
                "prompt_mask": prompt_mask,
                "rubric_ids": rubric_ids,
                "rubric_mask": rubric_mask,
                "trait_mask": avail,
                "targets": torch.zeros(len(meta.traits)),
                "raw_scores": torch.zeros(len(meta.traits), dtype=torch.long),
                "step_sizes": steps,
                "trait_names": list(meta.traits),
                "essay": te_orig,
                "rev_essay": te_rev,
                "source_windows": source_tok[0] if source_tok is not None else None,
                "source_mask": source_tok[1] if source_tok is not None else None,
                "d_star_mask": torch.zeros(len(meta.traits), dtype=torch.bool),
                "s_star_mask": torch.zeros(len(meta.traits), dtype=torch.bool),
                "u_mask": torch.zeros(len(meta.traits), dtype=torch.bool),
                "d_directions": torch.zeros(len(meta.traits), dtype=torch.float32),
                "dsu_map": dsu_map,
                "human_deltas_norm": human_deltas_norm,
                "pad_token_id": pad_id,
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/asapp.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--compare-checkpoint", default=None)
    parser.add_argument("--test-prompt", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.device:
        cfg.device = args.device
    device = cfg.resolve_device()
    set_seed(cfg.seed)
    logger = get_logger("rec.behavior")

    data = load_dataset(cfg.data.data_dir)
    meta, essays = data[args.test_prompt]
    rev_pairs = load_revision_pairs(args.pairs)
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    et = EssayTokenizer(
        tokenizer=tok,
        window_len=cfg.model.window_len,
        window_stride=cfg.model.window_stride,
        max_windows=cfg.model.max_windows,
        max_sentences=cfg.model.max_sentences,
        max_paragraphs=cfg.model.max_paragraphs,
    )
    items = build_eval_items(meta, essays, rev_pairs, et, cfg)
    model = load_model(cfg, args.checkpoint, device)
    recs = evaluate_revision_loader(model, items, {args.test_prompt: meta}, device, cfg.train.batch_size)

    cont = compute_dsu_metrics(recs, discrete=False)
    disc = compute_dsu_metrics(recs, discrete=True)
    logger.info("Continuous D/S/U metrics: %s", {k: round(v, 3) for k, v in cont.items()})
    logger.info("Discrete   D/S/U metrics: %s", {k: round(v, 3) for k, v in disc.items()})

    if args.compare_checkpoint:
        base_model = load_model(cfg, args.compare_checkpoint, device)
        base_recs = evaluate_revision_loader(
            base_model, items, {args.test_prompt: meta}, device, cfg.train.batch_size
        )
        diff, lo, hi = stratified_paired_bootstrap_ci(
            recs, base_recs, lambda rs: compute_dsu_metrics(rs)["macro_f1"], cluster_key="pair_id"
        )
        logger.info("Macro-F1 diff vs compare: %+.3f 95%% CI [%+.3f, %+.3f]", diff, lo, hi)


if __name__ == "__main__":
    main()
