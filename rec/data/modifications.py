"""Controlled edit families and D/S/U edit-rubric mappings for REC.

Four controlled edit families are defined (Section 4.3):

* ``language_form``       -> D: CON (P1,P2,P7,P8) or LNG (P3-P6);
                             U (when coupled): SF (P1,P2,P8) or ORG (P7)
* ``paragraph_order``     -> D: ORG (P1,P2,P7,P8) or NAR (P3-P6);
                             U (when coupled): CT (P1,P2,P7,P8) or PA (P3-P6)
* ``relevant_support``    -> D: CT;
                             U (when coupled): ORG (P1,P2,P7,P8) or PA (P3-P6)
* ``irrelevant_content``  -> D: CT, U: ORG (P1,P2,P7,P8);
                             D: PA, U: NAR (P3-P6)

All remaining available traits belong to group ``S`` (expected stable).
Every revision pair has strictly one ``D`` target trait.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..tokenization import split_paragraphs, split_sentences

EDIT_FAMILIES: Tuple[str, ...] = (
    "language_form",
    "paragraph_order",
    "relevant_support",
    "irrelevant_content",
)

EDIT_FAMILY_ALIASES: Dict[str, str] = {
    "language_form": "language_form",
    "grammar_degradation": "language_form",
    "paragraph_order": "paragraph_order",
    "paragraph_reorder": "paragraph_order",
    "relevant_support": "relevant_support",
    "evidence_deletion": "relevant_support",
    "irrelevant_content": "irrelevant_content",
    "irrelevant_addition": "irrelevant_content",
}

SOURCE_DEPENDENT_PROMPTS = {"P3", "P4", "P5", "P6"}


def canonical_edit_family(name: str) -> str:
    key = name.strip().lower()
    if key not in EDIT_FAMILY_ALIASES:
        raise ValueError(f"Unknown edit family: {name!r}")
    return EDIT_FAMILY_ALIASES[key]


def get_dsu_mapping(
    prompt_id: str,
    edit_family: str,
    available_traits: Sequence[str],
    coupled: bool = True,
) -> Dict[str, str]:
    """Return the pre-specified ``trait -> 'D' | 'S' | 'U'`` mapping."""
    fam = canonical_edit_family(edit_family)
    pid = prompt_id.strip().upper()
    is_source = pid in SOURCE_DEPENDENT_PROMPTS

    if fam == "language_form":
        d_trait = "LNG" if is_source else "CON"
        u_trait = None
        if coupled and not is_source:
            u_trait = "ORG" if pid == "P7" else "SF"
    elif fam == "paragraph_order":
        d_trait = "NAR" if is_source else "ORG"
        u_trait = ("PA" if is_source else "CT") if coupled else None
    elif fam == "relevant_support":
        d_trait = "CT"
        u_trait = ("PA" if is_source else "ORG") if coupled else None
    elif fam == "irrelevant_content":
        d_trait = "PA" if is_source else "CT"
        u_trait = ("NAR" if is_source else "ORG") if coupled else None
    else:
        raise ValueError(f"Unsupported edit family: {fam}")

    mapping: Dict[str, str] = {}
    for trait in available_traits:
        if trait == d_trait:
            mapping[trait] = "D"
        elif u_trait is not None and trait == u_trait:
            mapping[trait] = "U"
        else:
            mapping[trait] = "S"

    d_count = sum(1 for v in mapping.values() if v == "D")
    if available_traits and d_trait in available_traits and d_count != 1:
        raise AssertionError(f"Expected strictly 1 D trait, got {d_count} in {mapping}")
    return mapping


# --------------------------------------------------------------------------- #
# Lightweight synthetic local perturbation helpers (for testing / prototyping)
# --------------------------------------------------------------------------- #
TARGET_TRAITS: Dict[str, Tuple[str, ...]] = {
    "grammar_degradation": ("CON", "LNG"),
    "paragraph_reorder": ("ORG", "NAR"),
    "evidence_deletion": ("CT",),
    "irrelevant_addition": ("CT", "PA"),
}

MOD_TYPES: List[str] = list(TARGET_TRAITS.keys())

_AGREEMENT_VERBS = (
    "run", "walk", "play", "go", "make", "take", "get", "give", "think", "work",
    "need", "want", "know", "like", "love", "eat", "write", "read", "speak",
    "talk", "use", "show", "include", "provide", "create", "develop", "build",
    "live", "grow", "seem", "look", "feel", "become", "find", "keep", "come",
    "see", "tell", "ask", "help", "study", "teach", "learn", "remember",
    "believe", "understand", "cause", "lead", "follow", "require", "suggest",
    "expect", "consider", "describe", "explain",
)
_AGREEMENT_FORM_RE = re.compile(
    r"\b(he|she|it)\s+(" + "|".join(
        sorted(
            {v + "s" for v in _AGREEMENT_VERBS}
            | {v + "es" for v in _AGREEMENT_VERBS if v.endswith(("s", "x", "z", "ch", "sh", "o"))}
        )
    ) + r")\b"
)

_PAST_VERBS = (
    "walked", "talked", "played", "worked", "looked", "helped", "wanted",
    "needed", "used", "lived", "studied", "tried", "stopped", "started",
    "showed", "included", "created", "provided", "developed", "built",
    "happened", "learned", "remembered", "believed", "increased", "decreased",
    "changed", "improved", "decided", "reached", "watched", "listened",
    "caused", "led", "followed", "required", "suggested", "expected",
    "considered", "described", "explained",
)
_PAST_RE = re.compile(r"\b(" + "|".join(_PAST_VERBS) + r")\b")
_AN_RE = re.compile(r"\ban\s+([a-z])")
_THE_A_RE = re.compile(r"\bthe\s+([a-z])")

_DISCOURSE_MARKERS = (
    "for example", "for instance", "such as", "because", "however", "therefore",
    "in addition", "furthermore", "moreover", "on the other hand", "in other words",
    "as a result", "first", "second", "third", "finally", "although", "since",
    "thus", "consequently", "in fact", "indeed",
)


def _swap_articles(sentence: str, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return _AN_RE.sub(lambda m: "a " + m.group(1), sentence, count=1)
    return _THE_A_RE.sub(lambda m: "a " + m.group(1), sentence, count=1)


def _drop_agreement(sentence: str, rng: random.Random) -> str:
    def repl(m):
        verb = m.group(2)
        stem = verb[:-2] if verb.endswith("es") and len(verb) > 3 else verb[:-1]
        return f"{m.group(1)} {stem}"

    return _AGREEMENT_FORM_RE.sub(repl, sentence, count=1)


def _strip_past(sentence: str, rng: random.Random) -> str:
    def _to_base(m):
        w = m.group(1)
        if w.endswith("ied"):
            return w[:-3] + "y"
        if w.endswith("pped"):
            return w[:-3]
        if w.endswith(("ed",)):
            base = w[:-2]
            if base.endswith(("us", "liv", "creat", "provid", "believ", "increas", "decreas", "chang", "improv", "decid", "caus", "requir", "describ")):
                return base + "e"
            return base
        return w

    return _PAST_RE.sub(_to_base, sentence, count=1)


_ERROR_FUNCS = (_swap_articles, _drop_agreement, _strip_past)


def _corrupt_sentence(sentence: str, rng: random.Random, n_errors: int) -> str:
    applied = 0
    attempts = 0
    while applied < n_errors and attempts < 3 * n_errors:
        func = rng.choice(_ERROR_FUNCS)
        before = sentence
        sentence = func(sentence, rng)
        if sentence != before:
            applied += 1
        attempts += 1
    return sentence


def grammar_degradation(text: str, rng: random.Random) -> str:
    paragraphs = split_paragraphs(text)
    n_sentences = sum(len(split_sentences(par)) for par in paragraphs)
    if n_sentences == 0:
        return text
    n_targets = 1 if n_sentences < 6 else 2
    targets = sorted(rng.sample(range(n_sentences), min(n_targets, n_sentences)))
    new_paragraphs = []
    counter = 0
    for par in paragraphs:
        sents = split_sentences(par)
        new_sents = []
        for sent in sents:
            if counter in targets:
                new_sents.append(_corrupt_sentence(sent, rng, rng.randint(1, 2)))
            else:
                new_sents.append(sent)
            counter += 1
        new_paragraphs.append(" ".join(new_sents))
    return "\n\n".join(new_paragraphs)


def paragraph_reorder(text: str, rng: random.Random) -> str:
    paragraphs = split_paragraphs(text)
    if len(paragraphs) < 4:
        return text
    middle = paragraphs[1:-1]
    original = list(middle)
    rng.shuffle(middle)
    if len(middle) >= 2 and middle == original:
        middle = middle[1:] + middle[:1]
    return "\n\n".join([paragraphs[0]] + middle + [paragraphs[-1]])


def _is_evidence_like(sentence: str) -> bool:
    low = sentence.lower()
    return any(marker in low for marker in _DISCOURSE_MARKERS)


def evidence_deletion(text: str, rng: random.Random) -> str:
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return text
    para_sents = [split_sentences(par) for par in paragraphs]
    candidates = []
    for j, sents in enumerate(para_sents):
        for i, sent in enumerate(sents):
            if j == 0 and i == 0:
                continue
            if j == len(para_sents) - 1 and i == len(sents) - 1:
                continue
            candidates.append((j, i, sent))
    if not candidates:
        return text
    evidence = [c for c in candidates if _is_evidence_like(c[2])]
    pool = evidence if evidence else candidates
    n_del = 1 if len(pool) < 4 else 2
    chosen = rng.sample(pool, min(n_del, len(pool)))
    chosen_keys = {(j, i) for j, i, _ in chosen}
    new_paragraphs = []
    for j, sents in enumerate(para_sents):
        kept = [s for i, s in enumerate(sents) if (j, i) not in chosen_keys]
        if kept:
            new_paragraphs.append(" ".join(kept))
    return "\n\n".join(new_paragraphs)


def irrelevant_addition(text: str, rng: random.Random, candidate_paragraph: str) -> str:
    paragraphs = split_paragraphs(text)
    candidate = candidate_paragraph.strip()
    if not paragraphs:
        return text
    if len(paragraphs) < 2:
        sents = split_sentences(paragraphs[0])
        if len(sents) < 2:
            return text
        pos = rng.randint(1, len(sents) - 1)
        return f"{' '.join(sents[:pos])}\n\n{candidate}\n\n{' '.join(sents[pos:])}"
    pos = rng.randint(1, len(paragraphs) - 1)
    return "\n\n".join(paragraphs[:pos] + [candidate] + paragraphs[pos:])


_MOD_FUNCS = {
    "grammar_degradation": lambda text, rng, pool: grammar_degradation(text, rng),
    "paragraph_reorder": lambda text, rng, pool: paragraph_reorder(text, rng),
    "evidence_deletion": lambda text, rng, pool: evidence_deletion(text, rng),
    "irrelevant_addition": lambda text, rng, pool: (
        irrelevant_addition(text, rng, rng.choice(pool)) if pool else text
    ),
}


def eligible(text: str, mod_type: str) -> bool:
    paragraphs = split_paragraphs(text)
    n_par = len(paragraphs)
    n_sent = sum(len(split_sentences(par)) for par in paragraphs)
    if mod_type == "grammar_degradation":
        return n_sent >= 3
    if mod_type == "paragraph_reorder":
        return n_par >= 4
    if mod_type == "evidence_deletion":
        return n_sent >= 4
    if mod_type == "irrelevant_addition":
        return n_sent >= 2
    return False


def apply_modification(
    text: str,
    mod_type: str,
    rng: random.Random,
    candidate_pool: Optional[Sequence[str]] = None,
) -> Tuple[str, Tuple[str, ...]]:
    func = _MOD_FUNCS[mod_type]
    pool = candidate_pool or []
    return func(text, rng, pool), TARGET_TRAITS[mod_type]
