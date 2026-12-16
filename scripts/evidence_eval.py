"""Independent evidence ranking evaluation (AP+, nDCG, and gate weights) across 24 combinations.

Evaluates all 8 traits x 3 granularities (sentence, paragraph, transition) using
graded relevance labels ``{0, 1, 2}``, where ``2`` denotes direct positive
evidence for AP+ and all eligible lists (>=2 candidates; paragraphs >=2;
transitions require >=3 paragraphs) contribute to nDCG.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from rec.checkpoint import load_model
from rec.config import Config
from rec.data.dataset import RecDataset, collate, load_dataset
from rec.evaluation.metrics import (
    GRANULARITIES,
    average_precision_positive,
    holm_adjust,
    macro_ap_plus,
    ndcg_at_all,
    paired_label_swap_p,
    stratified_paired_bootstrap_ci,
)
from rec.models.rec import BRANCHES
from rec.tokenization import EssayTokenizer
from rec.trainer import _to_device
from rec.utils import get_logger, set_seed


def _encode_windowed_text(
    encoder, tokenizer, text: str, device: str, window_len: int = 256, stride: int = 192
) -> torch.Tensor:
    """Encode arbitrarily long query/candidate text without silently dropping rubric tail."""
    enc = tokenizer(text, add_special_tokens=False, truncation=False)
    ids = enc["input_ids"]
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else (tokenizer.cls_token_id or 0)
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else (tokenizer.sep_token_id or 2)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    if not ids:
        win = torch.tensor([[bos, eos]], dtype=torch.long, device=device)
        msk = torch.ones_like(win)
        with torch.no_grad():
            return F.normalize(encoder(input_ids=win, attention_mask=msk).last_hidden_state[:, 0], dim=-1).squeeze(0)

    starts = list(range(0, len(ids), stride))
    max_w = min(window_len, max(len(ids[s : s + window_len]) for s in starts)) + 2
    win_ids = torch.full((len(starts), max_w), pad, dtype=torch.long, device=device)
    win_msk = torch.zeros((len(starts), max_w), dtype=torch.long, device=device)
    for idx, s in enumerate(starts):
        seg = [bos] + ids[s : s + window_len] + [eos]
        win_ids[idx, : len(seg)] = torch.tensor(seg, dtype=torch.long, device=device)
        win_msk[idx, : len(seg)] = 1
    with torch.no_grad():
        out = encoder(input_ids=win_ids, attention_mask=win_msk).last_hidden_state[:, 0]
    return F.normalize(out.mean(dim=0), dim=-1)


def _cosine_direct_scores(
    encoder, tokenizer, query_text: str, candidates: List[str], device: str, max_len: int = 256
) -> List[float]:
    if not candidates:
        return []
    q_vec = _encode_windowed_text(encoder, tokenizer, query_text, device, window_len=max_len)
    c_vecs = torch.stack(
        [_encode_windowed_text(encoder, tokenizer, c, device, window_len=max_len) for c in candidates],
        dim=0,
    )
    sims = c_vecs @ q_vec
    return [float(x) for x in sims.cpu().tolist()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/asapp.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-prompt", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument(
        "--baseline", choices=["none", "roberta_direct", "mpnet_direct"], default="none"
    )
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--perm-draws", type=int, default=20000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.device:
        cfg.device = args.device
    device = cfg.resolve_device()
    set_seed(cfg.seed)
    logger = get_logger("rec.evidence")

    data = load_dataset(cfg.data.data_dir)
    meta, essays = data[args.test_prompt]
    with open(args.annotations, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    annotated_ids = set(annotations.keys())
    eval_essays = [e for e in essays if e.essay_id in annotated_ids]
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    et = EssayTokenizer(
        tokenizer=tok,
        window_len=cfg.model.window_len,
        window_stride=cfg.model.window_stride,
        max_windows=cfg.model.max_windows,
        max_sentences=cfg.model.max_sentences,
        max_paragraphs=cfg.model.max_paragraphs,
    )
    ds = RecDataset(
        [(meta, e) for e in eval_essays],
        et,
        cfg.model.max_prompt_len,
        cfg.model.max_rubric_len,
        is_source_train=False,
    )
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate)
    model = load_model(cfg, args.checkpoint, device, eval_mode=True)

    base_enc, base_tok = None, None
    if args.baseline == "roberta_direct":
        base_enc, base_tok = model.encoder, tok
    elif args.baseline == "mpnet_direct":
        mpnet_name = "sentence-transformers/all-mpnet-base-v2"
        base_tok = AutoTokenizer.from_pretrained(mpnet_name)
        base_enc = AutoModel.from_pretrained(mpnet_name).to(device).eval()

    ap_lists: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    base_ap_lists: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    ndcg_scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    gate_acc: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(batch, return_evidence=True)
            for e, eid in enumerate(batch.essay_ids):
                te = batch.essays[e]
                ann_essay = annotations.get(eid, {})
                for trait, ev in out.evidence[e].items():
                    gate_acc[trait].append(ev["gate_weights"])
                    ann_trait = ann_essay.get(trait, {})
                    trans_cands = [
                        f"{te.paragraph_texts[i]}\n\n{te.paragraph_texts[j]}"
                        for i, j in te.transition_pairs
                    ]
                    cand_map = {
                        "sentence": (ev["score_s"].tolist(), te.sentence_texts),
                        "paragraph": (ev["score_p"].tolist(), te.paragraph_texts),
                        "transition": (ev["score_t"].tolist(), trans_cands),
                    }
                    for gran in GRANULARITIES:
                        scores_list, cands = cand_map[gran]
                        rels = ann_trait.get(gran, [])
                        if len(scores_list) < 2 or len(rels) != len(scores_list):
                            continue
                        nd = ndcg_at_all(scores_list, rels)
                        if nd is not None:
                            ndcg_scores[(trait, gran)].append(nd)
                        ap = average_precision_positive(scores_list, rels)
                        if ap is not None:
                            ap_lists[(trait, gran)].append(
                                {"prompt_id": args.test_prompt, "essay_id": eid, "ap": ap}
                            )
                            if base_enc is not None:
                                q_txt = " ".join(
                                    x for x in (meta.prompt_text, meta.source_text, meta.rubrics.get(trait, "")) if x
                                )
                                b_scores = _cosine_direct_scores(base_enc, base_tok, q_txt, cands, device)
                                b_ap = average_precision_positive(b_scores, rels) or 0.0
                                base_ap_lists[(trait, gran)].append(
                                    {"prompt_id": args.test_prompt, "essay_id": eid, "ap": b_ap}
                                )

    combo_ap: Dict[Tuple[str, str], float] = {}
    keys_sorted = sorted(ap_lists.keys())
    raw_pvals: List[float] = []
    boot_stats: Dict[Tuple[str, str], Tuple[float, float, float]] = {}

    for key in keys_sorted:
        recs = ap_lists[key]
        combo_ap[key] = float(np.mean([r["ap"] for r in recs]))
        if base_ap_lists[key]:
            diff, lo, hi = stratified_paired_bootstrap_ci(
                recs,
                base_ap_lists[key],
                lambda xs: float(np.mean([x["ap"] for x in xs])),
                cluster_key="essay_id",
                n_draws=args.bootstrap_draws,
            )
            boot_stats[key] = (diff, lo, hi)
            p_raw = paired_label_swap_p(
                [r["ap"] for r in recs],
                [r["ap"] for r in base_ap_lists[key]],
                n_draws=args.perm_draws,
            )
            raw_pvals.append(p_raw)

    holm_pvals = holm_adjust(raw_pvals) if raw_pvals else []
    p_idx = 0
    for key in keys_sorted:
        trait, gran = key
        recs = ap_lists[key]
        mean_ap = combo_ap[key]
        mean_ndcg = float(np.mean(ndcg_scores[key])) if ndcg_scores[key] else 0.0
        msg = f"{trait} | {gran:10s} | n_pos={len(recs):3d} | AP+={mean_ap:.3f} | nDCG={mean_ndcg:.3f}"
        if key in boot_stats:
            diff, lo, hi = boot_stats[key]
            msg += f" | diff={diff:+.3f} [{lo:+.3f}, {hi:+.3f}] | p_holm={holm_pvals[p_idx]:.4f}"
            p_idx += 1
        logger.info(msg)

    logger.info("Macro AP+ = %.3f", macro_ap_plus(combo_ap))
    for trait, gw_list in sorted(gate_acc.items()):
        means = {b: float(np.mean([g[b] for g in gw_list])) for b in BRANCHES}
        logger.info("gate %s: %s", trait, {k: round(v, 3) for k, v in means.items()})


if __name__ == "__main__":
    main()
