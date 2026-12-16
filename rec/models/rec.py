"""The four-branch Rubric-Guided Evidence Consistency (REC) model and baselines.

Implements Section 4.2 of the manuscript:

1. Prompt & source context encoding:
   ``s_p = sum_r alpha_{pr} u_{pr}`` (attention over all source windows for
   source-dependent prompts P3-P6; zero otherwise),
   ``p_p = tanh(W_p [t_p; s_p] + b_p)``,
   ``q_{pk} = tanh(W_q [p_p; r_{pk}] + b_q)``.

2. Four essay representation branches over shared RoBERTa-base windows:
   * sentence branch ``h_i`` (mean-pooled across overlapping windows),
   * paragraph branch ``g_j`` (attention over sentences within a paragraph),
   * transition branch ``d_j = GELU(W_d [g_j; g_{j+1}; g_{j+1} - g_j] + b_d)``,
   * document branch ``z_{document,k} = W_{doc} v_n`` (bypasses Sparsemax).

3. Rubric-guided Sparsemax matching over ``{sentence, paragraph, transition}``,
   construct-conditioned four-branch gating (masking missing/ablated branches
   before Softmax), and the ``[z_k; q_{pk}]`` trait-scoring head.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..data.dataset import CROSS_PROMPT_TRAITS
from ..tokenization import TokenizedEssay

BRANCHES: Tuple[str, ...] = ("sentence", "paragraph", "transition", "document")
SPARSE_BRANCHES: Tuple[str, ...] = ("sentence", "paragraph", "transition")


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax projection (Martins & Astudillo, 2016)."""
    dim = dim % logits.dim()
    z = logits - logits.max(dim=dim, keepdim=True).values
    z_sorted, _ = z.sort(dim=dim, descending=True)
    z_cumsum = z_sorted.cumsum(dim=dim)
    size = z.size(dim)
    k = torch.arange(1, size + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = size
    k = k.view(shape)
    z_check = 1.0 + k * z_sorted > z_cumsum
    k_z = z_check.sum(dim=dim, keepdim=True).clamp(max=size)
    k_shifted = (k_z - 1).clamp(min=0)
    taus = (z_cumsum.gather(dim, k_shifted) - 1.0) / k_z
    return torch.clamp(z - taus, min=0.0)


class Sparsemax(nn.Module):
    def forward(self, logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return sparsemax(logits, dim)


@dataclass
class RecOutput:
    """Output of a REC forward pass."""

    scores: torch.Tensor
    rev_scores: torch.Tensor
    evidence: List[Dict[str, dict]] = field(default_factory=list)


class RECModel(nn.Module):
    """Four-branch rubric-guided evidence consistency scoring model."""

    def __init__(self, model_cfg, encoder: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = model_cfg
        self.arch = getattr(model_cfg, "arch", "full_rec")
        if encoder is not None:
            self.encoder = encoder
        else:
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(model_cfg.encoder_name)
        H = self.encoder.config.hidden_size
        self.hidden = H
        d = model_cfg.evidence_dim

        # Source-window attention & prompt-rubric query construction.
        self.W_src = nn.Linear(H, H, bias=True)
        self.v_src = nn.Parameter(torch.empty(H))
        self.W_p = nn.Linear(2 * H, H, bias=True)
        self.W_q = nn.Linear(2 * H, H, bias=True)

        # Paragraph, transition, and document representations.
        self.W_beta = nn.Linear(H, H, bias=True)
        self.v_beta = nn.Parameter(torch.empty(H))
        self.W_d = nn.Linear(3 * H, H, bias=True)
        self.W_v = nn.Linear(H, H, bias=True)
        self.v_doc = nn.Parameter(torch.empty(H))
        self.W_doc = nn.Linear(H, H, bias=False)

        # Additive attention matching heads for the three structural branches.
        self.match_h = nn.ModuleDict({b: nn.Linear(H, d, bias=True) for b in SPARSE_BRANCHES})
        self.match_q = nn.ModuleDict({b: nn.Linear(H, d, bias=False) for b in SPARSE_BRANCHES})
        self.match_v = nn.ParameterDict({b: nn.Parameter(torch.empty(d)) for b in SPARSE_BRANCHES})

        # Construct-conditioned four-branch gate.
        self.W_gate_z = nn.Linear(H, d, bias=True)
        self.W_gate_q = nn.Linear(H, d, bias=False)
        self.v_gamma = nn.Parameter(torch.empty(d))

        # Single-pooled baseline query-attention head (for Rubric-Pooled).
        self.W_pool_h = nn.Linear(H, d, bias=True)
        self.W_pool_q = nn.Linear(H, d, bias=False)
        self.v_pool = nn.Parameter(torch.empty(d))

        # Multi-task baseline head without rubric queries (for RoBERTa-MT).
        self.mt_head = nn.Sequential(
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, len(CROSS_PROMPT_TRAITS)),
        )
        self._trait_to_mt_idx = {t: i for i, t in enumerate(CROSS_PROMPT_TRAITS)}

        # Trait-scoring head: dim(W_1) = H x 2H (768 x 1536 for RoBERTa-base).
        self.W_1 = nn.Linear(2 * H, H, bias=True)
        self.W_2 = nn.Linear(H, 1, bias=True)

        self.dropout = nn.Dropout(model_cfg.dropout)
        self._init_extra()

    def _init_extra(self) -> None:
        for param in (self.v_src, self.v_beta, self.v_doc, self.v_gamma, self.v_pool):
            nn.init.normal_(param, mean=0.0, std=0.02)
        for p in self.match_v.values():
            nn.init.normal_(p, mean=0.0, std=0.02)

    def _encode_seq(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask.long())
        return out.last_hidden_state

    def _encode_prompt_context(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        source_windows: List[Optional[torch.LongTensor]],
        source_masks: List[Optional[torch.BoolTensor]],
    ) -> torch.Tensor:
        """Return ``p_p = tanh(W_p [t_p; s_p] + b_p)`` of shape ``[B, H]``."""
        t_vecs = self._encode_seq(prompt_ids, prompt_mask)[:, 0]  # [B, H]
        device = t_vecs.device
        s_list: List[torch.Tensor] = []
        for b, (sw, sm) in enumerate(zip(source_windows, source_masks)):
            if sw is None or sm is None:
                s_list.append(torch.zeros(self.hidden, device=device, dtype=t_vecs.dtype))
            else:
                u = self._encode_seq(sw.to(device), sm.to(device))[:, 0]  # [R_p, H]
                att = torch.softmax(torch.tanh(self.W_src(u)) @ self.v_src, dim=0)
                s_list.append((att.unsqueeze(-1) * u).sum(dim=0))
        s_vecs = torch.stack(s_list, dim=0)
        return torch.tanh(self.W_p(torch.cat([t_vecs, s_vecs], dim=-1)))

    def _encode_rubrics(
        self, rubric_ids: torch.Tensor, rubric_mask: torch.Tensor
    ) -> torch.Tensor:
        B, T, R = rubric_ids.shape
        flat_ids = rubric_ids.reshape(B * T, R)
        flat_mask = rubric_mask.reshape(B * T, R)
        vecs = self._encode_seq(flat_ids, flat_mask)[:, 0]
        return vecs.reshape(B, T, self.hidden)

    def _sentence_repr(self, states: torch.Tensor, essay: TokenizedEssay) -> torch.Tensor:
        """Pool overlapping token states per sentence -> ``[n_sent, H]``."""
        n_w, L, H = states.shape
        flat = states.reshape(n_w * L, H)
        inst_flat = essay.inst_flat.to(flat.device)
        inst_sent = essay.inst_sent.to(flat.device)
        if inst_flat.numel() == 0:
            return states[:, 0, :].mean(dim=0, keepdim=True)
        vals = flat.index_select(0, inst_flat)
        sums = torch.zeros(essay.n_sentences, H, device=flat.device, dtype=flat.dtype).index_add_(
            0, inst_sent, vals
        )
        counts = torch.bincount(inst_sent, minlength=essay.n_sentences).clamp(min=1).to(flat.dtype)
        return sums / counts.unsqueeze(-1)

    def _paragraph_repr(self, h: torch.Tensor, essay: TokenizedEssay) -> torch.Tensor:
        """Attention over sentences inside each paragraph -> ``[n_par, H]``."""
        g_list: List[torch.Tensor] = []
        for sent_ids in essay.paragraph_sentences:
            sent_ids = [s for s in sent_ids if s < essay.n_sentences]
            if not sent_ids:
                continue
            hs = h[torch.tensor(sent_ids, device=h.device)]
            att = torch.softmax(torch.tanh(self.W_beta(hs)) @ self.v_beta, dim=0)
            g_list.append((att.unsqueeze(-1) * hs).sum(dim=0))
        if not g_list:
            return torch.zeros(0, self.hidden, device=h.device, dtype=h.dtype)
        return torch.stack(g_list, dim=0)

    def _transition_repr(self, g: torch.Tensor) -> torch.Tensor:
        """Directed adjacent-paragraph transitions ``d_j = GELU(W_d [g_j; g_{j+1}; g_{j+1}-g_j])``."""
        if g.shape[0] < 2:
            return torch.zeros(0, self.hidden, device=g.device, dtype=g.dtype)
        g_prev = g[:-1]
        g_next = g[1:]
        cat = torch.cat([g_prev, g_next, g_next - g_prev], dim=-1)
        return F.gelu(self.W_d(cat))

    def _document_repr(self, states: torch.Tensor) -> torch.Tensor:
        """Attention over window summaries -> ``v_n`` of shape ``[H]``."""
        c = states[:, 0, :]  # [n_w, H]
        att = torch.softmax(torch.tanh(self.W_v(c)) @ self.v_doc, dim=0)
        return (att.unsqueeze(-1) * c).sum(dim=0)

    def _sparse_match(
        self, branch: str, cand: torch.Tensor, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``e_{bck}``, ``alpha_{bck} = Sparsemax(e_{bck})``, and ``z_{bk}``."""
        # cand: [C, H], q: [V, H]
        proj_h = self.match_h[branch](cand).unsqueeze(1)   # [C, 1, d]
        proj_q = self.match_q[branch](q).unsqueeze(0)      # [1, V, d]
        logits = torch.tanh(proj_h + proj_q) @ self.match_v[branch]  # [C, V]
        alpha = sparsemax(logits, dim=0)                   # [C, V]
        z_bk = alpha.t() @ cand                            # [V, H]
        return z_bk, alpha, logits

    def _score_item(
        self,
        essay: Optional[TokenizedEssay],
        p_vec: torch.Tensor,
        rubric_vecs: torch.Tensor,
        trait_mask: torch.Tensor,
        trait_names: List[str],
        states_pool: Dict[int, torch.Tensor],
        return_evidence: bool = False,
    ) -> Dict:
        T, H = rubric_vecs.shape
        scores = torch.zeros(T, device=rubric_vecs.device, dtype=rubric_vecs.dtype)
        evid: Dict[str, dict] = {}
        if essay is None:
            return {"scores": scores, "evidence": evid}

        states = states_pool[id(essay)]
        valid = torch.nonzero(trait_mask, as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return {"scores": scores, "evidence": evid}

        v_n = self._document_repr(states)  # [H]

        if self.arch == "roberta_mt":
            mt_logits = self.mt_head(self.dropout(v_n))
            for vi in valid.tolist():
                tname = trait_names[vi]
                idx = self._trait_to_mt_idx[tname]
                scores[vi] = torch.sigmoid(mt_logits[idx]).to(scores.dtype)
            return {"scores": scores, "evidence": evid}

        rk = rubric_vecs[valid]                                       # [V, H]
        p_exp = p_vec.unsqueeze(0).expand(valid.numel(), H)           # [V, H]
        q = torch.tanh(self.W_q(torch.cat([p_exp, rk], dim=-1)))      # [V, H]

        if self.arch == "rubric_pooled":
            c = states[:, 0, :]                                       # [n_w, H]
            att_logits = torch.tanh(
                self.W_pool_h(c).unsqueeze(1) + self.W_pool_q(q).unsqueeze(0)
            ) @ self.v_pool                                           # [n_w, V]
            att = torch.softmax(att_logits, dim=0)
            z_k = att.t() @ c                                         # [V, H]
            inp = torch.cat([self.dropout(z_k), q], dim=-1)           # [V, 2H]
            logits = self.W_2(F.gelu(self.W_1(inp))).squeeze(-1)
            scores[valid] = torch.sigmoid(logits).to(scores.dtype)
            return {"scores": scores, "evidence": evid}

        # Full REC (and architecture ablations via use_paragraph / use_transition / use_document).
        h = self._sentence_repr(states, essay)                        # [n_sent, H]
        g = self._paragraph_repr(h, essay)                            # [n_par, H]
        d_repr = self._transition_repr(g)                             # [max(0, n_par-1), H]
        z_doc = self.W_doc(v_n).unsqueeze(0).expand(valid.numel(), H) # [V, H]

        z_sent, alpha_s, score_s = self._sparse_match("sentence", h, q)
        if g.shape[0] > 0:
            z_par, alpha_p, score_p = self._sparse_match("paragraph", g, q)
        else:
            z_par = torch.zeros_like(z_sent)
            alpha_p = torch.zeros(0, valid.numel(), device=h.device)
            score_p = torch.zeros(0, valid.numel(), device=h.device)

        if d_repr.shape[0] > 0:
            z_trans, alpha_t, score_t = self._sparse_match("transition", d_repr, q)
        else:
            z_trans = torch.zeros_like(z_sent)
            alpha_t = torch.zeros(0, valid.numel(), device=h.device)
            score_t = torch.zeros(0, valid.numel(), device=h.device)

        z_branches = torch.stack([z_sent, z_par, z_trans, z_doc], dim=1)  # [V, 4, H]
        gate_logits = (
            torch.tanh(self.W_gate_z(z_branches) + self.W_gate_q(q).unsqueeze(1))
            @ self.v_gamma
        )  # [V, 4]

        avail = torch.tensor(
            [
                True,
                bool(getattr(self.cfg, "use_paragraph", True) and g.shape[0] > 0),
                bool(getattr(self.cfg, "use_transition", True) and d_repr.shape[0] > 0),
                bool(getattr(self.cfg, "use_document", True)),
            ],
            device=h.device,
            dtype=torch.bool,
        ).unsqueeze(0).expand(valid.numel(), 4)
        gate_logits = gate_logits.masked_fill(~avail, float("-inf"))
        gamma = torch.softmax(gate_logits, dim=-1)                    # [V, 4]
        z_k = (gamma.unsqueeze(-1) * z_branches).sum(dim=1)           # [V, H]

        inp = torch.cat([self.dropout(z_k), q], dim=-1)               # [V, 2H]
        logits = self.W_2(F.gelu(self.W_1(inp))).squeeze(-1)          # [V]
        scores[valid] = torch.sigmoid(logits).to(scores.dtype)

        if return_evidence:
            for vi, idx in enumerate(valid.tolist()):
                evid[trait_names[idx]] = {
                    "alpha_s": alpha_s[:, vi].detach().cpu(),
                    "alpha_p": alpha_p[:, vi].detach().cpu(),
                    "alpha_t": alpha_t[:, vi].detach().cpu(),
                    "score_s": score_s[:, vi].detach().cpu(),
                    "score_p": score_p[:, vi].detach().cpu(),
                    "score_t": score_t[:, vi].detach().cpu(),
                    "gate_weights": {
                        b: float(gamma[vi, bi].item())
                        for bi, b in enumerate(BRANCHES)
                    },
                    "n_sentences": essay.n_sentences,
                    "n_paragraphs": essay.n_paragraphs,
                    "n_transitions": d_repr.shape[0],
                }
        return {"scores": scores, "evidence": evid}

    def forward(self, batch, return_evidence: bool = False) -> RecOutput:
        device = next(self.parameters()).device
        prompt_ids = batch.prompt_ids.to(device)
        prompt_mask = batch.prompt_mask.to(device)
        rubric_ids = batch.rubric_ids.to(device)
        rubric_mask = batch.rubric_mask.to(device)
        trait_mask = batch.trait_mask.to(device)

        p_vecs = self._encode_prompt_context(
            prompt_ids, prompt_mask, batch.source_windows, batch.source_masks
        )
        rubric_vecs = self._encode_rubrics(rubric_ids, rubric_mask)

        present: List[TokenizedEssay] = list(batch.essays)
        for rev in batch.rev_essays:
            if rev is not None:
                present.append(rev)

        states_pool: Dict[int, torch.Tensor] = {}
        if present:
            pad_id = getattr(self.encoder.config, "pad_token_id", 0)
            if pad_id is None:
                pad_id = 0
            max_len = max(e.windows.shape[1] for e in present)
            win_ids = torch.cat(
                [F.pad(e.windows, (0, max_len - e.windows.shape[1]), value=pad_id) for e in present],
                dim=0,
            ).to(device)
            win_mask = torch.cat(
                [F.pad(e.window_mask, (0, max_len - e.window_mask.shape[1]), value=False) for e in present],
                dim=0,
            ).to(device)
            enc_states = self._encode_seq(win_ids, win_mask)
            offset = 0
            for e in present:
                n = e.n_windows
                w_len = e.windows.shape[1]
                states_pool[id(e)] = enc_states[offset : offset + n, :w_len, :]
                offset += n

        B = len(batch.essays)
        T = rubric_vecs.shape[1]
        scores = torch.zeros(B, T, device=device, dtype=p_vecs.dtype)
        rev_scores = torch.zeros(B, T, device=device, dtype=p_vecs.dtype)
        evidence: List[Dict[str, dict]] = []

        for b in range(B):
            orig_res = self._score_item(
                batch.essays[b], p_vecs[b], rubric_vecs[b], trait_mask[b],
                batch.trait_names[b], states_pool, return_evidence=return_evidence,
            )
            scores[b] = orig_res["scores"]
            if batch.rev_essays[b] is not None:
                rev_res = self._score_item(
                    batch.rev_essays[b], p_vecs[b], rubric_vecs[b], trait_mask[b],
                    batch.trait_names[b], states_pool, return_evidence=False,
                )
                rev_scores[b] = rev_res["scores"]
            evidence.append(orig_res["evidence"] if return_evidence else {})

        return RecOutput(scores=scores, rev_scores=rev_scores, evidence=evidence)
