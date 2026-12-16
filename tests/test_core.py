"""Comprehensive offline unit tests for the four-branch REC codebase (no downloads)."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from rec.config import Config, ModelConfig
from rec.data.dataset import (
    Essay,
    PromptMeta,
    RecDataset,
    collate,
    normalized_step,
    split_essays,
)
from rec.data.modifications import _strip_past, get_dsu_mapping
from rec.evaluation.metrics import (
    average_precision_positive,
    classify_change,
    compute_dsu_metrics,
    difference_in_differences,
    discretize_prediction,
    holm_adjust,
    macro_ap_plus,
    ndcg_at_all,
    paired_label_swap_p,
    paired_t_ci,
    prompt_macro_qwk,
    quadratic_weighted_kappa,
    stratified_paired_bootstrap_ci,
)
from rec.models.losses import compute_loss, d_direction_loss, tolerance_stability_loss
from rec.models.moose_adapter import MOOSEConsistencyWrapper
from rec.models.rec import RECModel, RecOutput, sparsemax
from rec.tokenization import EssayTokenizer
from rec.trainer import select_best_qwk_checkpoint


class _DummyRoBERTaTokenizer:
    """Mimics RoBERTa special token IDs (bos=0, pad=1, eos=2)."""

    bos_token_id = 0
    eos_token_id = 2
    cls_token_id = 0
    sep_token_id = 2
    pad_token_id = 1

    def __call__(self, text, return_offsets_mapping=False, truncation=False, max_length=512, add_special_tokens=True, return_tensors=None):
        words = text.split()
        if truncation and len(words) > max_length - 2:
            words = words[: max(1, max_length - 2)]
        core = [10 + (abs(hash(w)) % 900) for w in words]
        ids = ([0] + core + [2]) if add_special_tokens else core
        offsets = [(0, 0)]
        pos = 0
        for w in words:
            idx = text.find(w, pos)
            if idx < 0:
                idx = pos
            offsets.append((idx, idx + len(w)))
            pos = idx + len(w)
        offsets.append((0, 0))
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            }
        out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class _DummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 16, vocab_size: int = 1000, pad_token_id: int = 1):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, pad_token_id=pad_token_id)
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)

    def forward(self, input_ids, attention_mask=None):
        x = self.emb(input_ids.clamp(max=999))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return SimpleNamespace(last_hidden_state=x)


def test_config_matches_frozen_protocol():
    cfg = Config.from_yaml("config/asapp.yaml")
    assert cfg.train.lr == 2e-5
    assert cfg.train.lambda_d == 0.30
    assert cfg.train.lambda_s == 0.10
    assert cfg.train.smooth_l1_beta == 1.0
    assert cfg.train.checkpoint_selection == "qwk"
    assert cfg.seeds == [12, 22, 32, 42, 52]


def test_sparsemax():
    x = torch.tensor([[2.0, 1.0, 0.0, 0.5], [1.0, 3.0, 0.1, 0.2]])
    p = sparsemax(x, dim=-1)
    assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (p == 0).any()
    xt = x.t()
    p0 = sparsemax(xt, dim=0)
    assert torch.allclose(p0.sum(dim=0), torch.ones(2), atol=1e-5)
    for c in range(xt.shape[1]):
        assert torch.allclose(p0[:, c], sparsemax(xt[:, c]))


def test_dsu_mapping_and_two_stage_coupling():
    p1_traits = ["CT", "ORG", "WC", "SF", "CON"]
    p7_traits = ["CT", "ORG", "CON"]
    p3_traits = ["CT", "PA", "LNG", "NAR"]

    assert get_dsu_mapping("P1", "language_form", p1_traits, coupled=True) == {"CT": "S", "ORG": "S", "WC": "S", "SF": "U", "CON": "D"}
    assert get_dsu_mapping("P1", "language_form", p1_traits, coupled=False) == {"CT": "S", "ORG": "S", "WC": "S", "SF": "S", "CON": "D"}
    assert get_dsu_mapping("P7", "language_form", p7_traits, coupled=True) == {"CT": "S", "ORG": "U", "CON": "D"}
    assert get_dsu_mapping("P3", "paragraph_order", p3_traits, coupled=True) == {"CT": "S", "PA": "U", "LNG": "S", "NAR": "D"}
    assert get_dsu_mapping("P5", "irrelevant_content", p3_traits, coupled=True) == {"CT": "S", "PA": "D", "LNG": "S", "NAR": "U"}
    # Unactivated candidate secondary path must revert to S for irrelevant_content too
    assert get_dsu_mapping("P5", "irrelevant_content", p3_traits, coupled=False) == {"CT": "S", "PA": "D", "LNG": "S", "NAR": "S"}
    assert get_dsu_mapping("P1", "irrelevant_content", p1_traits, coupled=False) == {"CT": "D", "ORG": "S", "WC": "S", "SF": "S", "CON": "S"}

    # Verify _strip_past actually modifies past tense verbs
    import random
    changed = _strip_past("He walked to school.", random.Random(0))
    assert changed == "He walk to school."


def test_tokenization_padding_source_and_transitions():
    tok = _DummyRoBERTaTokenizer()
    et = EssayTokenizer(tok, window_len=6, window_stride=4, max_windows=None)
    essay_text = "First sentence here. Second sentence here.\n\nThird sentence now. Fourth sentence now.\n\nFifth sentence."
    te = et.tokenize(essay_text)
    assert te.n_paragraphs == 3
    assert te.transition_pairs == [(0, 1), (1, 2)]
    assert len(te.paragraph_texts) == 3
    assert te.n_windows >= 2
    # Padded positions must use pad_token_id=1 (RoBERTa), never bos=0
    padded_positions = te.windows[~te.window_mask]
    if padded_positions.numel() > 0:
        assert torch.all(padded_positions == tok.pad_token_id)

    src = et.tokenize_source(" ".join(f"tok{i}" for i in range(25)))
    assert src is not None and src[0].shape[0] > 2


def test_four_branch_rec_forward_and_ablations():
    torch.manual_seed(0)
    tok = _DummyRoBERTaTokenizer()
    et = EssayTokenizer(tok, window_len=8, window_stride=6, max_windows=None)

    meta_p3 = PromptMeta(
        prompt_id="P3",
        prompt_text="Explain the source passage.",
        source_text="Source evidence one. Source evidence two. Source evidence three.",
        traits=["CT", "PA", "LNG", "NAR"],
        valid_scores={t: [0, 1, 2, 3] for t in ["CT", "PA", "LNG", "NAR"]},
        rubrics={t: f"Rubric for {t}" for t in ["CT", "PA", "LNG", "NAR"]},
    )
    meta_p1 = PromptMeta(
        prompt_id="P1",
        prompt_text="Write a persuasive letter.",
        source_text="",
        traits=["CT", "ORG", "WC", "SF", "CON"],
        valid_scores={t: [1, 2, 3, 4, 5, 6] for t in ["CT", "ORG", "WC", "SF", "CON"]},
        rubrics={t: f"Rubric for {t}" for t in ["CT", "ORG", "WC", "SF", "CON"]},
    )
    e3 = Essay("e3", "P3", "Para one text.\n\nPara two text.\n\nPara three text.", {"CT": 2, "PA": 3, "LNG": 2, "NAR": 1})
    e1 = Essay("e1", "P1", "Single paragraph only essay text.", {"CT": 4, "ORG": 3, "WC": 4, "SF": 4, "CON": 5})

    ds = RecDataset([(meta_p3, e3), (meta_p1, e1)], et, is_source_train=False)
    batch = collate([ds[0], ds[1]])
    # Check collate padding uses pad_token_id=1
    assert torch.all(batch.prompt_ids[~batch.prompt_mask] == tok.pad_token_id)

    cfg = ModelConfig(arch="full_rec", evidence_dim=8, dropout=0.0)
    model = RECModel(cfg, encoder=_DummyEncoder(hidden_size=16))
    assert model.W_1.in_features == 32  # 2 * H (analogous to 768 x 1536)

    out = model(batch, return_evidence=True)
    assert out.scores.shape == (2, 5)
    gw0 = out.evidence[0]["CT"]["gate_weights"]
    assert abs(sum(gw0.values()) - 1.0) < 1e-5 and gw0["transition"] > 0.0
    gw1 = out.evidence[1]["CT"]["gate_weights"]
    assert abs(sum(gw1.values()) - 1.0) < 1e-5 and gw1["transition"] == 0.0

    # Document branch bypasses Sparsemax
    alpha_t_before = out.evidence[0]["CT"]["alpha_t"].clone()
    with torch.no_grad():
        model.W_doc.weight.add_(1.0)
    out2 = model(batch, return_evidence=True)
    assert torch.allclose(alpha_t_before, out2.evidence[0]["CT"]["alpha_t"])

    for ab_cfg in (
        ModelConfig(arch="full_rec", use_paragraph=False, evidence_dim=8, dropout=0.0),
        ModelConfig(arch="full_rec", use_transition=False, evidence_dim=8, dropout=0.0),
        ModelConfig(arch="full_rec", use_document=False, evidence_dim=8, dropout=0.0),
        ModelConfig(arch="rubric_pooled", evidence_dim=8, dropout=0.0),
        ModelConfig(arch="roberta_mt", evidence_dim=8, dropout=0.0),
    ):
        m = RECModel(ab_cfg, encoder=_DummyEncoder(hidden_size=16))
        res = m(batch, return_evidence=True)
        assert res.scores.shape == (2, 5)
        if ab_cfg.arch == "full_rec" and not ab_cfg.use_document:
            assert res.evidence[0]["CT"]["gate_weights"]["document"] == 0.0


def test_dsu_losses_and_moose_wrapper():
    orig = torch.tensor([[0.6, 0.5, 0.4, 0.5]])
    rev = torch.tensor([[0.4, 0.5, 0.55, 0.25]])
    targets = torch.tensor([[0.6, 0.5, 0.4, 0.5]])
    trait_mask = torch.ones_like(orig, dtype=torch.bool)
    d_star = torch.tensor([[True, False, False, False]])
    s_star = torch.tensor([[False, True, False, False]])
    u_mask = torch.tensor([[False, False, True, False]])
    d_dirs = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
    steps = torch.tensor([[0.2, 0.2, 0.2, 0.2]])

    l_d = d_direction_loss(orig, rev, d_star, d_dirs, steps)
    assert abs(float(l_d.item())) < 1e-6

    l_u = tolerance_stability_loss(orig, rev, u_mask, steps, beta=1.0)
    assert l_u.item() > 0.0

    full = compute_loss(orig, rev, targets, trait_mask, d_star, s_star, u_mask, d_dirs, steps, 0.30, 0.10, "full_rec")
    none = compute_loss(orig, rev, targets, trait_mask, d_star, s_star, u_mask, d_dirs, steps, 0.30, 0.10, "none")
    u_all = compute_loss(orig, rev, targets, trait_mask, d_star, s_star, u_mask, d_dirs, steps, 0.30, 0.10, "u_all_s")
    s_wm = compute_loss(orig, rev, targets, trait_mask, d_star, s_star, u_mask, d_dirs, steps, 0.30, 0.10, "s_weight_matched")
    assert u_all.total.item() > s_wm.total.item()
    assert abs(full.score.item() - none.total.item()) < 1e-6

    empty = torch.zeros_like(d_star)
    z = compute_loss(orig, rev, targets, trait_mask, empty, empty, empty, d_dirs, steps, 0.30, 0.10, "full_rec")
    assert not torch.isnan(z.total)

    wrapper = MOOSEConsistencyWrapper(nn.Identity(), lambda_d=0.30, lambda_s=0.10)
    fake_out = RecOutput(scores=orig, rev_scores=rev)
    fake_batch = SimpleNamespace(
        targets=targets, trait_mask=trait_mask, d_star_mask=d_star,
        s_star_mask=s_star, u_mask=u_mask, d_directions=d_dirs, step_sizes=steps,
    )
    assert torch.allclose(wrapper.compute_objective(fake_out, fake_batch).total, full.total)


def test_evidence_and_revision_metrics():
    scores = [0.9, 0.5, 0.2]
    rels = [2, 1, 0]
    assert average_precision_positive(scores, rels) == 1.0
    assert average_precision_positive([0.5, 0.2], [1, 0]) is None
    assert ndcg_at_all(scores, rels) == 1.0
    assert abs(macro_ap_plus({("CT", "sentence"): 0.5, ("ORG", "transition"): 0.7}) - 0.6) < 1e-6

    # Holm adjustment & paired label-swap p-value
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-6 and abs(adj[2] - 0.06) < 1e-6 and abs(adj[1] - 0.06) < 1e-6
    p_eq = paired_label_swap_p([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], n_draws=200)
    assert p_eq == 1.0

    assert normalized_step([1, 2, 3, 4, 5, 6]) == 0.2
    assert classify_change(0.11, 0.2) == "improve"
    assert classify_change(-0.10, 0.2) == "decline"
    assert classify_change(0.05, 0.2) == "stable"
    assert abs(discretize_prediction(0.58, [1, 2, 3, 4, 5, 6]) - 0.6) < 1e-6

    recs = [
        {"pair_id": "p1", "prompt_id": "P1", "dsu": "D", "step_size": 0.2, "pred_orig": 0.6, "pred_rev": 0.4, "pred_orig_disc": 0.6, "pred_rev_disc": 0.4, "human_delta_norm": -0.2},
        {"pair_id": "p1", "prompt_id": "P1", "dsu": "S", "step_size": 0.2, "pred_orig": 0.6, "pred_rev": 0.6, "pred_orig_disc": 0.6, "pred_rev_disc": 0.6, "human_delta_norm": 0.0},
        {"pair_id": "p2", "prompt_id": "P1", "dsu": "U", "step_size": 0.2, "pred_orig": 0.6, "pred_rev": 0.4, "pred_orig_disc": 0.6, "pred_rev_disc": 0.4, "human_delta_norm": -0.2},
        {"pair_id": "p3", "prompt_id": "P1", "dsu": "S", "step_size": 0.2, "pred_orig": 0.4, "pred_rev": 0.6, "pred_orig_disc": 0.4, "pred_rev_disc": 0.6, "human_delta_norm": 0.2},
    ]
    m = compute_dsu_metrics(recs)
    assert m["d_direction_accuracy"] == 1.0 and m["s_stable_recognition"] == 1.0
    assert m["s_change_detection"] == 1.0 and m["s_direction_consistent_change"] == 1.0
    assert m["u_false_stability_rate"] == 0.0 and m["macro_f1"] == 1.0

    diff, lo, hi = stratified_paired_bootstrap_ci(
        recs, recs, lambda r: compute_dsu_metrics(r)["macro_f1"], cluster_key="pair_id", n_draws=50
    )
    assert diff == 0.0 and lo == 0.0 and hi == 0.0
    mean_t, t_lo, t_hi = paired_t_ci([0.02] * 8)
    assert abs(mean_t - 0.02) < 1e-6 and t_lo <= mean_t <= t_hi
    # Frozen manuscript DID check: (0.670 - 0.573) - (0.631 - 0.552) = +0.018
    assert abs(difference_in_differences(0.670, 0.573, 0.631, 0.552) - 0.018) < 1e-6


def test_splits_and_unified_qwk_selection():
    essays = [Essay(str(i), "P1", "Text.", {"CT": 4}) for i in range(20)]
    tr, val = split_essays(essays, ratio=0.9, seed=12)
    assert len(tr) == 18 and len(val) == 2
    assert set(e.essay_id for e in tr).isdisjoint(e.essay_id for e in val)

    # Tie-break prefers earlier epoch (epoch 0 over epoch 2 at equal QWK 0.610)
    history = [
        (0, 0.610, {"ep": 0}),
        (1, 0.595, {"ep": 1}),
        (2, 0.610, {"ep": 2}),
    ]
    ep, qwk, state = select_best_qwk_checkpoint(history)
    assert ep == 0 and qwk == 0.610 and state == {"ep": 0}
    assert prompt_macro_qwk({"P1": {"CT": 0.6}, "P2": {"CT": 0.8}}) == 0.7
    assert abs(quadratic_weighted_kappa([1, 2, 3], [1, 2, 3], [1, 2, 3]) - 1.0) < 1e-6


if __name__ == "__main__":
    for fn in (
        test_config_matches_frozen_protocol,
        test_sparsemax,
        test_dsu_mapping_and_two_stage_coupling,
        test_tokenization_padding_source_and_transitions,
        test_four_branch_rec_forward_and_ablations,
        test_dsu_losses_and_moose_wrapper,
        test_evidence_and_revision_metrics,
        test_splits_and_unified_qwk_selection,
    ):
        fn()
        print(f"ok - {fn.__name__}")
    print("\nAll core checks passed.")
