"""Paired static-scoring inference from long-format prediction rows."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
import numpy as np
from rec.evaluation.metrics import holm_adjust, paired_t_ci, prompt_macro_qwk, quadratic_weighted_kappa, trait_macro_qwk


def _qwk_from_rows(rows):
    groups, levels = defaultdict(list), {}
    for r in rows:
        key = (r["prompt_id"], r["trait"])
        groups[key].append((float(r["true_level"]), float(r["pred_level"])))
        levels[key] = [float(v) for v in r["levels"]]
    per = defaultdict(dict)
    for (p, t), pairs in groups.items():
        per[p][t] = quadratic_weighted_kappa([x for x, _ in pairs], [y for _, y in pairs], levels[(p, t)])
    return {p: dict(v) for p, v in per.items()}, trait_macro_qwk(per)


def _model_seed(rows, model, seed):
    return [r for r in rows if r["model"] == model and int(r["seed"]) == int(seed)]


def _mean_over_seeds(rows, model, seeds):
    vals, pers = [], []
    for s in seeds:
        per, macro = _qwk_from_rows(_model_seed(rows, model, s)); vals.append(macro); pers.append(per)
    return float(np.mean(vals)), pers


def _bootstrap_diff(rows, a, b, seeds, n_boot, rng):
    """Paired two-level bootstrap over prompts and essays.

    Prompt and essay resampling indices are shared by both models and all model
    seeds so that the comparison remains paired at every resampling level.
    """
    by = defaultdict(list)
    prompts = sorted({r["prompt_id"] for r in rows if r["model"] in {a, b}})
    for r in rows:
        if r["model"] in {a, b}: by[(r["model"], int(r["seed"]), r["prompt_id"])].append(r)
    paired_ids = {}
    for p in prompts:
        sets = [{r["essay_id"] for r in by[(model, int(seed), p)]} for model in (a, b) for seed in seeds]
        common = set.intersection(*sets) if sets else set()
        if not common: raise ValueError(f"No paired essays for prompt {p}")
        paired_ids[p] = sorted(common)
    dist = []
    for _ in range(n_boot):
        sampled_prompts = rng.choice(prompts, size=len(prompts), replace=True)
        sampled_units = []
        for j, p in enumerate(sampled_prompts):
            ids = paired_ids[p]; sampled_units.append((p, j, list(rng.choice(ids, size=len(ids), replace=True))))
        model_macros = {}
        for model in (a, b):
            seed_macros = []
            for seed in seeds:
                selected_all = []
                for p, j, samp_ids in sampled_units:
                    index = defaultdict(list)
                    for r in by[(model, int(seed), p)]:
                        if r["essay_id"] in paired_ids[p]: index[r["essay_id"]].append(r)
                    for k, eid in enumerate(samp_ids):
                        for rr in index[eid]:
                            x = dict(rr); x["prompt_id"] = f"{p}__boot{j}"; x["essay_id"] = f"{eid}__boot{k}"
                            selected_all.append(x)
                per, _ = _qwk_from_rows(selected_all); seed_macros.append(trait_macro_qwk(per))
            model_macros[model] = float(np.mean(seed_macros))
        dist.append(model_macros[a] - model_macros[b])
    return [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]


def _prompt_differences(rows, a, b, seeds):
    out = []; prompts = sorted({r["prompt_id"] for r in rows if r["model"] in {a, b}})
    for p in prompts:
        vals = {}
        for model in (a, b):
            ss = []
            for seed in seeds:
                per, _ = _qwk_from_rows([r for r in rows if r["model"] == model and int(r["seed"]) == int(seed) and r["prompt_id"] == p])
                q = list(per.get(p, {}).values()); ss.append(float(np.mean(q)) if q else 0.0)
            vals[model] = float(np.mean(ss))
        out.append(vals[a] - vals[b])
    return out


def exact_sign_flip_p(diffs):
    diffs = np.asarray(diffs, dtype=float); obs = abs(float(diffs.sum()))
    stats = [abs(float((diffs * np.asarray(signs)).sum())) for signs in itertools.product((-1.0, 1.0), repeat=len(diffs))]
    return sum(x >= obs - 1e-12 for x in stats) / len(stats)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i]); adj = [0.0] * len(pvals); running = 0.0; m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i]); adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--reference", default="REC")
    ap.add_argument("--compare", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    with open(args.predictions, "r", encoding="utf-8") as f: rows = json.load(f)["rows"]
    seeds = sorted({int(r["seed"]) for r in rows if r["model"] == args.reference})
    rng = np.random.default_rng(args.seed); results, raw_ps = [], []
    ref_point, _ = _mean_over_seeds(rows, args.reference, seeds)
    for other in args.compare:
        other_point, _ = _mean_over_seeds(rows, other, seeds)
        p_diffs = _prompt_differences(rows, args.reference, other, seeds)
        t_mean, t_lo, t_hi = paired_t_ci(p_diffs)
        ci = _bootstrap_diff(rows, args.reference, other, seeds, args.bootstrap, rng)
        p = exact_sign_flip_p(p_diffs); raw_ps.append(p)
        results.append({"reference": args.reference, "other": other,
                        "prompt_macro_diff": t_mean, "paired_t_95_ci": [t_lo, t_hi],
                        "reference_trait_macro_qwk": ref_point, "other_trait_macro_qwk": other_point,
                        "trait_macro_difference": ref_point - other_point,
                        "percentile_95_ci": ci, "sign_flip_p_raw": p})
    for r, padj in zip(results, holm(raw_ps)):
        r["sign_flip_p_holm"] = padj
    payload = {"seeds": seeds, "comparisons": results}
    print(json.dumps(payload, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__": main()
