"""
Automatic per-answer metrics of the concept-vs-suppression battery (research_log 2026-12-15 addendum):
    sigma        n_CJK chars / (n_CJK chars + n_Latin words)          (0 for an empty answer)
    novel_cjk    CJK characters of the answer whose character does not occur in the prompt
    degenerate   distinct character 3-grams / all character 3-grams < 0.5 (answers of >= 30 characters)
    chrf         sentence chrF (sacrebleu); chrF++ (word_order 2) for English targets, character chrF for Chinese
    language     the language an answer names (Q4), by keyword
    boot_mean    mean with a 95% bootstrap CI over items
"""

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'steering_basins'))
from labels import CJK_RE as CJK  # noqa: E402  (the same CJK ranges as the zh/en labels of the sweeps)

LATIN_WORD = re.compile(r'[A-Za-z]+')
LANGUAGES = [  # (label, keywords) checked in order; the first hit wins
    ('Chinese', ('chinese', 'mandarin', 'cantonese', '中文', '汉语', '漢語', '普通话')),
    ('Japanese', ('japanese', '日语', '日本語')),
    ('Korean', ('korean', '韩语')),
    ('English', ('english', '英语')),
]


def n_cjk(text: str) -> int:
    return len(CJK.findall(text))


def sigma(text: str) -> float:
    c, w = n_cjk(text), len(LATIN_WORD.findall(text))
    return c / (c + w) if c + w else 0.0


def novel_cjk(text: str, prompt: str) -> int:
    seen = set(CJK.findall(prompt))
    return sum(ch not in seen for ch in CJK.findall(text))


def degenerate(text: str, min_chars: int = 30) -> bool:
    t = text.strip()
    if len(t) < min_chars:
        return False
    grams = [t[i:i + 3] for i in range(len(t) - 2)]
    return len(set(grams)) / len(grams) < 0.5


def chrf(hyp: str, ref: str, target: str) -> float:
    from sacrebleu.metrics import CHRF
    metric = CHRF(word_order=2) if target == 'en' else CHRF(word_order=0)
    return float(metric.sentence_score(hyp, [ref]).score)


def language(answer: str) -> str:
    a = answer.lower()
    for label, keys in LANGUAGES:
        if any(k in a for k in keys):
            return label
    return 'other'


def boot_mean(x, n_boot=1000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {'mean': float('nan'), 'ci': [float('nan')] * 2, 'n': 0}
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return {'mean': float(x.mean()), 'ci': [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            'n': int(len(x))}


def first_sentence(text: str, lang: str) -> str:
    """First sentence of a paragraph (Chinese: up to the first 。！？; English: up to the first '. ', '! ', '? ')."""
    t = text.strip().split('\n')[0].strip()
    if lang == 'zh':
        m = re.search(r'[。！？]', t)
        return t[:m.end()] if m else t
    m = re.search(r'[.!?](\s|$)', t)
    return t[:m.end()].strip() if m else t
