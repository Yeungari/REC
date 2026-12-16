"""Dataset loading, 90/10 splits, D/S/U revision pairing, and collation for REC."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ..tokenization import EssayTokenizer, TokenizedEssay, encode_field, split_paragraphs
from .modifications import get_dsu_mapping

CROSS_PROMPT_TRAITS: Tuple[str, ...] = ("CT", "ORG", "WC", "SF", "CON", "PA", "LNG", "NAR")
_EXCLUDED_TRAITS = {"STYLE", "VOICE"}

TRAIT_ABBR = {
    "content": "CT",
    "ct": "CT",
    "organization": "ORG",
    "org": "ORG",
    "word choice": "WC",
    "wordchoice": "WC",
    "word choice (wc)": "WC",
    "wc": "WC",
    "sentence fluency": "SF",
    "sentencefluency": "SF",
    "sf": "SF",
    "conventions": "CON",
    "con": "CON",
    "prompt adherence": "PA",
    "promptadherence": "PA",
    "pa": "PA",
    "language": "LNG",
    "lng": "LNG",
    "narrativity": "NAR",
    "narrative": "NAR",
    "nar": "NAR",
}


def normalize_trait(name: str) -> str:
    key = name.strip().lower()
    return TRAIT_ABBR.get(key, key.upper())


@dataclass
class PromptMeta:
    prompt_id: str
    prompt_text: str
    traits: List[str]
    valid_scores: Dict[str, List[int]]
    rubrics: Dict[str, str]
    source_text: str = ""


@dataclass
class Essay:
    essay_id: str
    prompt_id: str
    text: str
    scores: Dict[str, int]


@dataclass
class RevisionPair:
    """Controlled revision record anchored to an original essay."""

    pair_id: str
    essay_id: str
    prompt_id: str
    revised_text: str
    edit_family: str
    d_direction: int                                 # -1 or +1
    dsu_labels: Dict[str, str] = field(default_factory=dict)
    human_deltas: Dict[str, float] = field(default_factory=dict)


@dataclass
class RecBatch:
    """Collated training or evaluation batch."""

    prompt_ids: torch.LongTensor
    prompt_mask: torch.BoolTensor
    rubric_ids: torch.LongTensor
    rubric_mask: torch.BoolTensor
    trait_mask: torch.BoolTensor
    trait_names: List[List[str]]
    targets: torch.Tensor
    raw_scores: torch.LongTensor
    step_sizes: torch.Tensor
    essays: List[TokenizedEssay]
    rev_essays: List[Optional[TokenizedEssay]]
    source_windows: List[Optional[torch.LongTensor]]
    source_masks: List[Optional[torch.BoolTensor]]
    d_star_mask: torch.BoolTensor
    s_star_mask: torch.BoolTensor
    u_mask: torch.BoolTensor
    d_directions: torch.Tensor
    essay_ids: List[str]
    prompt_ids_batch: List[str]


def load_prompt_file(path: str) -> Tuple[PromptMeta, List[Essay]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    traits = [
        normalize_trait(t) for t in raw["traits"]
        if normalize_trait(t) not in _EXCLUDED_TRAITS
    ]
    valid_scores = {
        normalize_trait(k): sorted(v)
        for k, v in raw["valid_scores"].items()
        if normalize_trait(k) not in _EXCLUDED_TRAITS
    }
    rubrics = {
        normalize_trait(k): v
        for k, v in raw["rubrics"].items()
        if normalize_trait(k) not in _EXCLUDED_TRAITS
    }
    meta = PromptMeta(
        prompt_id=raw["prompt_id"],
        prompt_text=raw["prompt_text"],
        traits=traits,
        valid_scores=valid_scores,
        rubrics=rubrics,
        source_text=raw.get("source_text", ""),
    )
    essays = []
    for e in raw["essays"]:
        scores = {
            normalize_trait(k): int(v)
            for k, v in e["scores"].items()
            if normalize_trait(k) not in _EXCLUDED_TRAITS
        }
        essays.append(
            Essay(
                essay_id=str(e["essay_id"]),
                prompt_id=meta.prompt_id,
                text=e["text"],
                scores=scores,
            )
        )
    return meta, essays


def load_dataset(data_dir: str) -> Dict[str, Tuple[PromptMeta, List[Essay]]]:
    out: Dict[str, Tuple[PromptMeta, List[Essay]]] = {}
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".json"):
            continue
        meta, essays = load_prompt_file(os.path.join(data_dir, fname))
        out[meta.prompt_id] = (meta, essays)
    return out


def load_revision_pairs(path: str) -> Dict[Tuple[str, str], RevisionPair]:
    """Load controlled revision pairs keyed by ``(prompt_id, essay_id)``."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw.get("items", raw) if isinstance(raw, dict) else raw
    out: Dict[Tuple[str, str], RevisionPair] = {}
    for idx, rec in enumerate(items):
        pid = str(rec["prompt_id"])
        eid = str(rec["essay_id"])
        dsu = {normalize_trait(k): str(v) for k, v in rec.get("dsu_labels", {}).items()}
        deltas = {normalize_trait(k): float(v) for k, v in rec.get("human_deltas", {}).items()}
        out[(pid, eid)] = RevisionPair(
            pair_id=str(rec.get("pair_id", f"{pid}_{eid}_{idx}")),
            essay_id=eid,
            prompt_id=pid,
            revised_text=rec["revised_text"],
            edit_family=rec.get("edit_family", "language_form"),
            d_direction=int(rec.get("d_direction", -1)),
            dsu_labels=dsu,
            human_deltas=deltas,
        )
    return out


def normalize_score(raw: float, valid_scores: Sequence[int]) -> float:
    lo, hi = min(valid_scores), max(valid_scores)
    if hi <= lo:
        return 0.5
    return (float(raw) - lo) / (hi - lo)


def normalized_step(valid_scores: Sequence[int]) -> float:
    """Normalized legal scoring step delta_m = 1 / (max Y_pk - min Y_pk)."""
    lo, hi = min(valid_scores), max(valid_scores)
    if hi <= lo:
        return 1.0
    return 1.0 / float(hi - lo)


def map_prediction(y: float, valid_scores: Sequence[int]) -> int:
    lo, hi = min(valid_scores), max(valid_scores)
    scaled = lo + y * (hi - lo)
    return int(min(valid_scores, key=lambda v: abs(v - scaled)))


def split_essays(
    essays: List[Essay], ratio: float = 0.9, seed: int = 12
) -> Tuple[List[Essay], List[Essay]]:
    """Deterministic 90%/10% split by original essay ID within a source prompt."""
    rng = random.Random(seed)
    unique_ids = sorted({e.essay_id for e in essays})
    rng.shuffle(unique_ids)
    n_val = max(1, int(round(len(unique_ids) * (1.0 - ratio)))) if len(unique_ids) > 1 else 0
    val_ids = set(unique_ids[:n_val])
    train_pool = [e for e in essays if e.essay_id not in val_ids]
    val_pool = [e for e in essays if e.essay_id in val_ids]
    return train_pool, val_pool


def leave_one_prompt_folds(prompt_ids: Sequence[str]) -> List[Tuple[str, List[str]]]:
    prompts = list(prompt_ids)
    return [(test, [p for p in prompts if p != test]) for test in prompts]


class RecDataset(Dataset):
    """Dataset returning originals and optional source-train revision pairs."""

    def __init__(
        self,
        items: Sequence[Tuple[PromptMeta, Essay]],
        tokenizer: EssayTokenizer,
        max_prompt_len: int = 128,
        max_rubric_len: int = 192,
        is_source_train: bool = True,
        revision_pairs: Optional[Dict[Tuple[str, str], RevisionPair]] = None,
        irrelevant_rubric: bool = False,
        seed: int = 12,
    ):
        self.items = list(items)
        self.tokenizer = tokenizer
        self.max_prompt_len = max_prompt_len
        self.max_rubric_len = max_rubric_len
        self.is_source_train = is_source_train
        self.revision_pairs = revision_pairs or {}
        self.irrelevant_rubric = irrelevant_rubric
        self.rng = random.Random(seed)

        self._prompt_cache: Dict[str, Tuple] = {}
        self._source_cache: Dict[str, Optional[Tuple[torch.LongTensor, torch.BoolTensor]]] = {}
        self._essay_cache: Dict[Tuple[str, str], TokenizedEssay] = {}

        # Precompute a rotated rubric table for the irrelevant-rubric ablation.
        self._all_rubrics = [
            (meta.prompt_id, t, text)
            for meta, _ in self.items
            for t, text in meta.rubrics.items()
            if text
        ]

    def __len__(self) -> int:
        return len(self.items)

    def _pick_irrelevant_rubric(self, pid: str, trait: str) -> str:
        candidates = [txt for p, t, txt in self._all_rubrics if t != trait or p != pid]
        if not candidates:
            return "Evaluate general text features unrelated to the target construct."
        return self.rng.choice(candidates)

    def _encode_prompt_meta(self, meta: PromptMeta):
        pid = meta.prompt_id
        if pid not in self._source_cache:
            self._source_cache[pid] = self.tokenizer.tokenize_source(meta.source_text)
        source_tok = self._source_cache[pid]

        if not self.irrelevant_rubric and pid in self._prompt_cache:
            return (*self._prompt_cache[pid], source_tok)

        prompt_ids, prompt_mask = encode_field(
            self.tokenizer.tokenizer, meta.prompt_text, self.max_prompt_len
        )
        rubric_ids_list, rubric_mask_list = [], []
        for trait in meta.traits:
            r_text = (
                self._pick_irrelevant_rubric(pid, trait)
                if self.irrelevant_rubric
                else meta.rubrics.get(trait, "")
            )
            rids, rmask = encode_field(self.tokenizer.tokenizer, r_text, self.max_rubric_len)
            rubric_ids_list.append(rids)
            rubric_mask_list.append(rmask)

        pad_id = (
            self.tokenizer.tokenizer.pad_token_id
            if self.tokenizer.tokenizer.pad_token_id is not None
            else 0
        )
        max_r = max(r.shape[0] for r in rubric_ids_list)
        pad_ids = lambda t: torch.nn.functional.pad(t, (0, max_r - t.shape[0]), value=pad_id)
        pad_msk = lambda t: torch.nn.functional.pad(t, (0, max_r - t.shape[0]), value=False)
        packed = (
            prompt_ids,
            prompt_mask,
            torch.stack([pad_ids(r) for r in rubric_ids_list]),
            torch.stack([pad_msk(m) for m in rubric_mask_list]),
        )
        if not self.irrelevant_rubric:
            self._prompt_cache[pid] = packed
        return (*packed, source_tok)

    def __getitem__(self, idx: int) -> dict:
        meta, essay = self.items[idx]
        prompt_ids, prompt_mask, rubric_ids, rubric_mask, source_tok = self._encode_prompt_meta(meta)

        ekey = (meta.prompt_id, essay.essay_id)
        te = self._essay_cache.get(ekey)
        if te is None:
            te = self.tokenizer.tokenize(essay.text)
            self._essay_cache[ekey] = te

        n_traits = len(meta.traits)
        avail_mask = torch.tensor([t in essay.scores for t in meta.traits], dtype=torch.bool)
        targets = torch.tensor(
            [
                normalize_score(essay.scores[t], meta.valid_scores[t]) if t in essay.scores else 0.0
                for t in meta.traits
            ],
            dtype=torch.float32,
        )
        raw_scores = torch.tensor(
            [essay.scores.get(t, 0) for t in meta.traits], dtype=torch.long
        )
        step_sizes = torch.tensor(
            [normalized_step(meta.valid_scores[t]) for t in meta.traits],
            dtype=torch.float32,
        )

        rev_essay: Optional[TokenizedEssay] = None
        d_star = torch.zeros(n_traits, dtype=torch.bool)
        s_star = torch.zeros(n_traits, dtype=torch.bool)
        u_mask = torch.zeros(n_traits, dtype=torch.bool)
        d_dirs = torch.zeros(n_traits, dtype=torch.float32)

        pair = self.revision_pairs.get(ekey) if self.is_source_train else None
        if pair is not None:
            rev_essay = self.tokenizer.tokenize(pair.revised_text)
            labels = pair.dsu_labels or get_dsu_mapping(
                meta.prompt_id, pair.edit_family, meta.traits
            )
            for ti, trait in enumerate(meta.traits):
                if not avail_mask[ti]:
                    continue
                grp = labels.get(trait, "S")
                delta = pair.human_deltas.get(trait)
                if grp == "D":
                    d_dirs[ti] = float(pair.d_direction)
                    if delta is not None and delta != 0.0 and (delta * pair.d_direction > 0):
                        d_star[ti] = True
                elif grp == "S":
                    if delta is not None and delta == 0.0:
                        s_star[ti] = True
                elif grp == "U":
                    u_mask[ti] = True

        return {
            "essay_id": essay.essay_id,
            "prompt_id": meta.prompt_id,
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "rubric_ids": rubric_ids,
            "rubric_mask": rubric_mask,
            "trait_mask": avail_mask,
            "targets": targets,
            "raw_scores": raw_scores,
            "step_sizes": step_sizes,
            "trait_names": list(meta.traits),
            "essay": te,
            "rev_essay": rev_essay,
            "source_windows": source_tok[0] if source_tok is not None else None,
            "source_mask": source_tok[1] if source_tok is not None else None,
            "d_star_mask": d_star,
            "s_star_mask": s_star,
            "u_mask": u_mask,
            "d_directions": d_dirs,
            "pad_token_id": (self.tokenizer.tokenizer.pad_token_id if self.tokenizer.tokenizer.pad_token_id is not None else 0),
        }


def build_candidate_pool(essays: List[Essay], n: int = 2000, seed: int = 12) -> List[str]:
    rng = random.Random(seed)
    pool: List[str] = []
    for e in essays:
        for par in split_paragraphs(e.text):
            if 30 <= len(par) <= 400:
                pool.append(par)
    rng.shuffle(pool)
    return pool[:n]


def collate(items: List[dict]) -> RecBatch:
    B = len(items)
    max_prompt = max(it["prompt_ids"].shape[0] for it in items)
    max_rubric = max(it["rubric_ids"].shape[1] for it in items)
    max_traits = max(it["rubric_ids"].shape[0] for it in items)

    pad_id = int(items[0].get("pad_token_id", 0)) if items else 0
    prompt_ids = torch.full((B, max_prompt), pad_id, dtype=torch.long)
    prompt_mask = torch.zeros(B, max_prompt, dtype=torch.bool)
    rubric_ids = torch.full((B, max_traits, max_rubric), pad_id, dtype=torch.long)
    rubric_mask = torch.zeros(B, max_traits, max_rubric, dtype=torch.bool)
    trait_mask = torch.zeros(B, max_traits, dtype=torch.bool)
    targets = torch.zeros(B, max_traits, dtype=torch.float32)
    raw_scores = torch.zeros(B, max_traits, dtype=torch.long)
    step_sizes = torch.ones(B, max_traits, dtype=torch.float32)
    d_star_mask = torch.zeros(B, max_traits, dtype=torch.bool)
    s_star_mask = torch.zeros(B, max_traits, dtype=torch.bool)
    u_mask = torch.zeros(B, max_traits, dtype=torch.bool)
    d_directions = torch.zeros(B, max_traits, dtype=torch.float32)

    essays: List[TokenizedEssay] = []
    rev_essays: List[Optional[TokenizedEssay]] = []
    source_windows: List[Optional[torch.LongTensor]] = []
    source_masks: List[Optional[torch.BoolTensor]] = []
    trait_names: List[List[str]] = []
    essay_ids: List[str] = []
    prompt_ids_batch: List[str] = []

    for b, it in enumerate(items):
        nt = it["rubric_ids"].shape[0]
        pl = it["prompt_ids"].shape[0]
        rl = it["rubric_ids"].shape[1]
        prompt_ids[b, :pl] = it["prompt_ids"]
        prompt_mask[b, :pl] = it["prompt_mask"]
        rubric_ids[b, :nt, :rl] = it["rubric_ids"]
        rubric_mask[b, :nt, :rl] = it["rubric_mask"]
        trait_mask[b, :nt] = it["trait_mask"]
        targets[b, :nt] = it["targets"]
        raw_scores[b, :nt] = it["raw_scores"]
        step_sizes[b, :nt] = it["step_sizes"]
        d_star_mask[b, :nt] = it["d_star_mask"]
        s_star_mask[b, :nt] = it["s_star_mask"]
        u_mask[b, :nt] = it["u_mask"]
        d_directions[b, :nt] = it["d_directions"]

        essays.append(it["essay"])
        rev_essays.append(it["rev_essay"])
        source_windows.append(it["source_windows"])
        source_masks.append(it["source_mask"])
        trait_names.append(it["trait_names"])
        essay_ids.append(it["essay_id"])
        prompt_ids_batch.append(it["prompt_id"])

    return RecBatch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        rubric_ids=rubric_ids,
        rubric_mask=rubric_mask,
        trait_mask=trait_mask,
        trait_names=trait_names,
        targets=targets,
        raw_scores=raw_scores,
        step_sizes=step_sizes,
        essays=essays,
        rev_essays=rev_essays,
        source_windows=source_windows,
        source_masks=source_masks,
        d_star_mask=d_star_mask,
        s_star_mask=s_star_mask,
        u_mask=u_mask,
        d_directions=d_directions,
        essay_ids=essay_ids,
        prompt_ids_batch=prompt_ids_batch,
    )
