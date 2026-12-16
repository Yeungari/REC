"""Scoring, evidence-ranking, D/S/U revision-response, and statistical metrics (Section 4.7)."""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TRAITS = ["CT", "ORG", "WC", "SF", "CON", "PA", "LNG", "NAR"]
GRANULARITIES = ["sentence", "paragraph", "transition"]


# --------------------------------------------------------------------------- #
# Static scoring metrics
# --------------------------------------------------------------------------- #
def quadratic_weighted_kappa(
    y_true: Sequence[int], y_pred: Sequence[int], levels: Sequence[int]
) -> float:
    levels = list(levels)
    n_levels = len(levels)
    index = {v: i for i, v in enumerate(levels)}
    n = len(y_true)
    o = np.zeros((n_levels, n_levels), dtype=float)
    for t, p in zip(y_true, y_pred):
        o[index[t], index[p]] += 1.0
    w = (np.arange(n_levels)[:, None] - np.arange(n_levels)[None, :]) ** 2
    hist_true = o.sum(axis=1)
    hist_pred = o.sum(axis=0)
    e = np.outer(hist_true, hist_pred) / max(n, 1)
    denom = (w * e).sum()
    if denom <= 0:
        return 0.0
    return float(1.0 - (w * o).sum() / denom)


def prompt_macro_qwk(per_prompt_trait: Dict[str, Dict[str, float]]) -> float:
    """Average QWK across available traits within each prompt, then equal-weight across prompts."""
    prompt_means = []
    for _, trait_map in sorted(per_prompt_trait.items()):
        if trait_map:
            prompt_means.append(float(np.mean(list(trait_map.values()))))
    return float(np.mean(prompt_means)) if prompt_means else 0.0


def trait_macro_qwk(
    per_prompt_trait: Dict[str, Dict[str, float]], traits: Sequence[str] = TRAITS
) -> float:
    by_trait: Dict[str, List[float]] = {t: [] for t in traits}
    for _, results in per_prompt_trait.items():
        for trait, q in results.items():
            if trait in by_trait:
                by_trait[trait].append(q)
    values = [float(np.mean(by_trait[t])) for t in traits if by_trait[t]]
    return float(np.mean(values)) if values else 0.0


def normalized_mae(y_true_norm: Sequence[float], y_pred_norm: Sequence[float]) -> float:
    if not y_true_norm:
        return 0.0
    a = np.asarray(y_true_norm, dtype=float)
    b = np.asarray(y_pred_norm, dtype=float)
    return float(np.mean(np.abs(a - b)))


# --------------------------------------------------------------------------- #
# Independent evidence ranking metrics (AP+ and nDCG)
# --------------------------------------------------------------------------- #
def average_precision_positive(
    scores: Sequence[float], relevance_labels: Sequence[int]
) -> Optional[float]:
    """Compute AP+ with ``label == 2`` as direct positive evidence.

    Returns ``None`` if the list has fewer than 2 candidates or contains no
    direct-evidence positive (``label == 2``).
    """
    if len(scores) < 2:
        return None
    binary = [1 if int(lbl) == 2 else 0 for lbl in relevance_labels]
    n_pos = sum(binary)
    if n_pos == 0:
        return None
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    hits = 0
    precisions = []
    for rank, idx in enumerate(order, start=1):
        if binary[int(idx)] == 1:
            hits += 1
            precisions.append(hits / float(rank))
    return float(np.mean(precisions))


def ndcg_at_all(
    scores: Sequence[float], relevance_labels: Sequence[int]
) -> Optional[float]:
    """Compute nDCG over graded relevance labels ``{0, 1, 2}``."""
    if len(scores) < 2:
        return None
    rels = np.asarray(relevance_labels, dtype=float)
    if np.all(rels <= 0):
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    gains = (2.0 ** rels[order] - 1.0)
    discounts = np.log2(np.arange(2, len(scores) + 2, dtype=float))
    dcg = float(np.sum(gains / discounts))
    ideal_order = np.argsort(-rels, kind="mergesort")
    ideal_gains = (2.0 ** rels[ideal_order] - 1.0)
    idcg = float(np.sum(ideal_gains / discounts))
    return dcg / idcg if idcg > 0 else 0.0


def macro_ap_plus(combo_ap_plus: Dict[Tuple[str, str], float]) -> float:
    """Equal-weight Macro AP+ over all 24 construct-granularity combinations."""
    vals = list(combo_ap_plus.values())
    return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------- #
# D/S/U controlled revision-response metrics
# --------------------------------------------------------------------------- #
def classify_change(delta: float, step_size: float) -> str:
    """Map continuous/discrete change to ``'improve' | 'stable' | 'decline'``."""
    thresh = 0.5 * step_size
    if delta >= thresh:
        return "improve"
    if delta <= -thresh:
        return "decline"
    return "stable"


def discretize_prediction(y_norm: float, valid_scores: Sequence[int]) -> float:
    """Map normalized prediction onto legal score grid and re-normalize to [0, 1]."""
    lo, hi = min(valid_scores), max(valid_scores)
    if hi <= lo:
        return 0.5
    scaled = lo + y_norm * (hi - lo)
    snapped = min(valid_scores, key=lambda v: abs(v - scaled))
    return (float(snapped) - lo) / float(hi - lo)


def revision_macro_f1(
    records: Sequence[dict], discrete: bool = False
) -> float:
    """Three-class Macro-F1 computed within each held-out prompt, averaged across prompts."""
    by_prompt: Dict[str, List[Tuple[str, str]]] = {}
    classes = ("improve", "stable", "decline")
    for r in records:
        pid = r["prompt_id"]
        step = float(r["step_size"])
        pred_orig = float(r["pred_orig_disc"] if discrete else r["pred_orig"])
        pred_rev = float(r["pred_rev_disc"] if discrete else r["pred_rev"])
        pred_cls = classify_change(pred_rev - pred_orig, step)
        gold_cls = classify_change(float(r["human_delta_norm"]), step)
        by_prompt.setdefault(pid, []).append((gold_cls, pred_cls))

    prompt_f1s = []
    for _, pairs in sorted(by_prompt.items()):
        f1s = []
        for cls in classes:
            tp = sum(1 for g, p in pairs if g == cls and p == cls)
            fp = sum(1 for g, p in pairs if g != cls and p == cls)
            fn = sum(1 for g, p in pairs if g == cls and p != cls)
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        prompt_f1s.append(float(np.mean(f1s)))
    return float(np.mean(prompt_f1s)) if prompt_f1s else 0.0


def change_mae(records: Sequence[dict], discrete: bool = False) -> float:
    if not records:
        return 0.0
    errs = []
    for r in records:
        pred_orig = float(r["pred_orig_disc"] if discrete else r["pred_orig"])
        pred_rev = float(r["pred_rev_disc"] if discrete else r["pred_rev"])
        errs.append(abs((pred_rev - pred_orig) - float(r["human_delta_norm"])))
    return float(np.mean(errs))


def compute_dsu_metrics(records: Sequence[dict], discrete: bool = False) -> Dict[str, float]:
    """Compute Macro-F1, Change MAE, and all five D/S/U subgroup rates."""
    d_nonzero, s_stable, s_nonzero, u_nonzero = [], [], [], []
    for r in records:
        step = float(r["step_size"])
        pred_orig = float(r["pred_orig_disc"] if discrete else r["pred_orig"])
        pred_rev = float(r["pred_rev_disc"] if discrete else r["pred_rev"])
        pred_delta = pred_rev - pred_orig
        pred_cls = classify_change(pred_delta, step)
        h_delta = float(r["human_delta_norm"])
        h_cls = classify_change(h_delta, step)
        grp = r["dsu"]

        if grp == "D" and h_delta != 0.0:
            d_nonzero.append((pred_cls, h_cls))
        elif grp == "S":
            if h_delta == 0.0:
                s_stable.append(pred_cls == "stable")
            else:
                s_nonzero.append((pred_cls, h_cls))
        elif grp == "U" and h_delta != 0.0:
            u_nonzero.append(pred_cls == "stable")

    return {
        "macro_f1": revision_macro_f1(records, discrete=discrete),
        "change_mae": change_mae(records, discrete=discrete),
        "d_direction_accuracy": (
            float(np.mean([p == h for p, h in d_nonzero])) if d_nonzero else 0.0
        ),
        "s_stable_recognition": float(np.mean(s_stable)) if s_stable else 0.0,
        "s_change_detection": (
            float(np.mean([p != "stable" for p, _ in s_nonzero])) if s_nonzero else 0.0
        ),
        "s_direction_consistent_change": (
            float(np.mean([p == h for p, h in s_nonzero])) if s_nonzero else 0.0
        ),
        "u_false_stability_rate": float(np.mean(u_nonzero)) if u_nonzero else 0.0,
    }


# --------------------------------------------------------------------------- #
# Paired statistical inference
# --------------------------------------------------------------------------- #
def paired_t_ci(diffs: Sequence[float]) -> Tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using Student-t critical value for df = n - 1."""
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return mean, mean, mean
    se = float(np.std(arr, ddof=1)) / math.sqrt(n)
    # Two-sided 95% t critical values for df = 1..15 (df=7 -> 2.3646)
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
    t_crit = t_table.get(n - 1, 1.96)
    return mean, mean - t_crit * se, mean + t_crit * se


def stratified_paired_bootstrap_ci(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    metric_fn: Callable[[Sequence[dict]], float],
    cluster_key: str = "pair_id",
    n_draws: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Prompt-stratified paired cluster Bootstrap 95% CI."""
    obs = metric_fn(records_a) - metric_fn(records_b)
    rng = np.random.default_rng(seed)

    # Group clusters within each prompt.
    clusters_a: Dict[str, Dict[str, List[dict]]] = {}
    clusters_b: Dict[str, Dict[str, List[dict]]] = {}
    for r in records_a:
        clusters_a.setdefault(r["prompt_id"], {}).setdefault(r[cluster_key], []).append(r)
    for r in records_b:
        clusters_b.setdefault(r["prompt_id"], {}).setdefault(r[cluster_key], []).append(r)

    prompts = sorted(clusters_a.keys())
    prompt_keys = {p: sorted(clusters_a[p].keys()) for p in prompts}

    boot_diffs = []
    for _ in range(n_draws):
        samp_a, samp_b = [], []
        for p in prompts:
            keys = prompt_keys[p]
            chosen = rng.choice(len(keys), size=len(keys), replace=True)
            for idx in chosen:
                k = keys[int(idx)]
                samp_a.extend(clusters_a[p][k])
                samp_b.extend(clusters_b[p][k])
        boot_diffs.append(metric_fn(samp_a) - metric_fn(samp_b))

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def difference_in_differences(
    full_rec: float, rec_no_cons: float, pooled_dsu: float, pooled_base: float
) -> float:
    """Two-factor interaction: (Full REC - REC-No consistency) - (Rubric-Pooled+DSU - Rubric-Pooled)."""
    return (full_rec - rec_no_cons) - (pooled_dsu - pooled_base)


def paired_label_swap_p(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_draws: int = 20000,
    seed: int = 42,
) -> float:
    """Two-sided paired label-swap (sign-flip) permutation p-value (Section 4.7)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diffs = a - b
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(diffs.mean()))
    if obs <= 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_draws, n))
    perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_draws + 1))


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm step-down multiple-comparison p-value adjustment."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(pvals[idx]))
        adj[idx] = min(1.0, running)
    return adj
