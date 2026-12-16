"""Text segmentation and windowed encoding utilities for REC.

An essay is segmented into non-empty paragraphs and natural sentences, then
encoded with overlapping windows of ``window_len`` content tokens (default 256)
and stride ``window_stride`` (default 192).  Source passages (for source-dependent
prompts P3-P6) are likewise segmented into overlapping 256/192 windows with all
windows retained.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

_ABBR = (
    r"e\.g|i\.e|etc|al|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|No|no|"
    r"Inc|Co|Ltd|Corp|Fig|Eq|Sec|min|max|approx|pp|ed|trans|cf"
)

_ABBR_RE = re.compile(rf"\b(?:{_ABBR})\.")
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[{-])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> List[str]:
    """Split a paragraph into sentences with abbreviation and decimal guards."""
    text = text.strip().replace("\n", " ")
    if not text:
        return []
    protected = _ABBR_RE.sub(lambda m: m.group(0).replace(".", "\x00"), text)
    protected = _DECIMAL_RE.sub(lambda m: m.group(1) + "\x00" + m.group(2), protected)
    parts = _SENT_RE.split(protected)
    sentences = [p.replace("\x00", ".").strip() for p in parts]
    return [s for s in sentences if s]


def split_sentences_spacy(text: str, nlp) -> List[str]:
    """Sentence splitting with spaCy when a spaCy pipeline is supplied."""
    text = text.strip().replace("\n", " ")
    if not text:
        return []
    return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]


def split_paragraphs(text: str) -> List[str]:
    """Split text into non-empty paragraphs (blank lines, else non-empty lines)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in _PARAGRAPH_RE.split(text)]
    blocks = [b for b in blocks if b]
    if len(blocks) > 1:
        return blocks
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return lines if lines else ([text.strip()] if text.strip() else [])


def _content_offsets(enc) -> Tuple[Sequence[int], Sequence[Tuple[int, int]]]:
    """Strip leading and trailing special tokens from a fast-tokenizer output."""
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    return ids[1:-1], offsets[1:-1]


@dataclass
class TokenizedEssay:
    """Tokenized essay and structural index mappings across three granularities."""

    token_ids: torch.LongTensor              # [L] full content token ids
    n_windows: int
    windows: torch.LongTensor                # [n_windows, padded_window_len]
    window_mask: torch.BoolTensor            # [n_windows, padded_window_len]
    inst_flat: torch.LongTensor              # [n_inst] flat positions in window tensor
    inst_sent: torch.LongTensor              # [n_inst] sentence index of each instance
    n_sentences: int
    n_paragraphs: int
    sentence_texts: List[str] = field(default_factory=list)
    paragraph_texts: List[str] = field(default_factory=list)
    paragraph_sentences: List[List[int]] = field(default_factory=list)
    transition_pairs: List[Tuple[int, int]] = field(default_factory=list)


class EssayTokenizer:
    """Segment essays/sources and construct overlapping windows for the encoder."""

    def __init__(
        self,
        tokenizer,
        window_len: int = 256,
        window_stride: int = 192,
        max_windows: Optional[int] = None,
        max_sentences: int = 128,
        max_paragraphs: int = 32,
        sentence_splitter: str = "regex",
        spacy_model=None,
    ):
        self.tokenizer = tokenizer
        self.window_len = window_len
        self.padded_len = window_len + 2
        self.stride = window_stride
        self.max_windows = max_windows
        self.max_sentences = max_sentences
        self.max_paragraphs = max_paragraphs
        self.sentence_splitter = sentence_splitter
        self.spacy_model = spacy_model

    def split_essay(self, text: str) -> Tuple[List[str], List[str], List[List[int]]]:
        """Return (sentence_texts, paragraph_texts, paragraph_sentences)."""
        paragraphs = split_paragraphs(text)[: self.max_paragraphs]
        sentences: List[str] = []
        paragraph_texts: List[str] = []
        paragraph_sentences: List[List[int]] = []
        for para in paragraphs:
            if self.sentence_splitter == "spacy" and self.spacy_model is not None:
                sents = split_sentences_spacy(para, self.spacy_model)
            else:
                sents = split_sentences(para)
            if not sents:
                continue
            remaining = self.max_sentences - len(sentences)
            if remaining <= 0:
                break
            kept = sents[:remaining]
            idx = list(range(len(sentences), len(sentences) + len(kept)))
            paragraph_sentences.append(idx)
            paragraph_texts.append(" ".join(kept))
            sentences.extend(kept)
        return sentences, paragraph_texts, paragraph_sentences

    def _window_starts(self, n_tokens: int) -> List[int]:
        if n_tokens <= 0:
            return [0]
        starts = list(range(0, n_tokens, self.stride))
        if self.max_windows is None or self.max_windows <= 0 or len(starts) <= self.max_windows:
            return starts
        first, last = starts[0], starts[-1]
        middle = starts[1:-1]
        k = max(0, self.max_windows - 2)
        positions = np.linspace(0, len(middle) - 1, k).round().astype(int)
        chosen = sorted({middle[int(i)] for i in positions})
        return [first] + chosen + [last]

    def _pack_windows(
        self, content_ids: Sequence[int], starts: Sequence[int]
    ) -> Tuple[torch.LongTensor, torch.BoolTensor]:
        bos = self.tokenizer.bos_token_id
        eos = self.tokenizer.eos_token_id
        if bos is None:
            bos = self.tokenizer.cls_token_id or 0
        if eos is None:
            eos = self.tokenizer.sep_token_id or 2
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        n_windows = max(1, len(starts))
        window_tensor = torch.full((n_windows, self.padded_len), pad_id, dtype=torch.long)
        window_mask = torch.zeros(n_windows, self.padded_len, dtype=torch.bool)
        for w, s in enumerate(starts):
            seg = list(content_ids[s : s + self.window_len])
            win = [bos] + seg + [eos]
            window_tensor[w, : len(win)] = torch.tensor(win, dtype=torch.long)
            window_mask[w, : len(win)] = True
        return window_tensor, window_mask

    def tokenize_source(
        self, source_text: str
    ) -> Optional[Tuple[torch.LongTensor, torch.BoolTensor]]:
        """Tokenize a full source passage (P3-P6) retaining all overlapping windows."""
        if not source_text or not source_text.strip():
            return None
        enc = self.tokenizer(
            source_text.strip(),
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=True,
        )
        content_ids, _ = _content_offsets(enc)
        starts = list(range(0, max(1, len(content_ids)), self.stride))
        return self._pack_windows(content_ids, starts)

    def tokenize(self, text: str) -> TokenizedEssay:
        sentence_texts, paragraph_texts, paragraph_sentences = self.split_essay(text)
        if not sentence_texts:
            fallback = text.strip() or " "
            sentence_texts = [fallback]
            paragraph_texts = [fallback]
            paragraph_sentences = [[0]]

        char_spans: List[Tuple[int, int]] = []
        tokens_out: List[str] = []
        pos = 0
        for s in sentence_texts:
            if tokens_out:
                tokens_out.append(" ")
                pos += 1
            tokens_out.append(s)
            char_spans.append((pos, pos + len(s)))
            pos += len(s)

        norm_text = "".join(tokens_out)
        enc = self.tokenizer(
            norm_text,
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=True,
        )
        content_ids, content_offsets = _content_offsets(enc)

        def find_span(cs: int, ce: int) -> Tuple[int, int]:
            starts_char = [o[0] for o in content_offsets]
            ts = int(np.searchsorted(starts_char, cs, side="left"))
            te = int(np.searchsorted(starts_char, ce, side="left"))
            te = min(te, len(content_ids))
            return ts, te

        sentence_spans = [find_span(cs, ce) for cs, ce in char_spans]
        starts = self._window_starts(len(content_ids))
        window_tensor, window_mask = self._pack_windows(content_ids, starts)

        inst_flat_list: List[int] = []
        inst_sent_list: List[int] = []
        for w, s in enumerate(starts):
            for i, (ts, te) in enumerate(sentence_spans):
                lo = max(ts, s)
                hi = min(te, s + self.window_len)
                for t in range(lo, hi):
                    inst_flat_list.append(w * self.padded_len + (t - s) + 1)
                    inst_sent_list.append(i)

        n_par = len(paragraph_sentences)
        transition_pairs = [(j, j + 1) for j in range(max(0, n_par - 1))]

        return TokenizedEssay(
            token_ids=torch.tensor(content_ids, dtype=torch.long),
            n_windows=window_tensor.shape[0],
            windows=window_tensor,
            window_mask=window_mask,
            inst_flat=torch.tensor(inst_flat_list, dtype=torch.long),
            inst_sent=torch.tensor(inst_sent_list, dtype=torch.long),
            n_sentences=len(sentence_texts),
            n_paragraphs=n_par,
            sentence_texts=sentence_texts,
            paragraph_texts=paragraph_texts,
            paragraph_sentences=paragraph_sentences,
            transition_pairs=transition_pairs,
        )


def encode_field(tokenizer, text: str, max_len: int) -> Tuple[torch.LongTensor, torch.BoolTensor]:
    """Encode a short field (task instruction or trait rubric) with truncation."""
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
        return_tensors="pt",
    )
    return enc["input_ids"][0], enc["attention_mask"][0].bool()
