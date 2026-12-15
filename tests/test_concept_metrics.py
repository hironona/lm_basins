"""Automatic metrics of the concept-vs-suppression battery (experiments/concept_probe/metrics.py)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments', 'concept_probe'))
import metrics as M  # noqa: E402


def test_sigma_and_cjk_counts():
    assert M.sigma('') == 0.0
    assert M.sigma('hello world') == 0.0
    assert M.sigma('你好') == 1.0
    assert abs(M.sigma('Use 了 here') - 1 / 3) < 1e-9     # 1 character, 2 Latin words
    assert M.novel_cjk('了 marks completion: 我吃了饭', 'What does 了 do?') == 3


def test_degenerate():
    assert M.degenerate('ab' * 40)
    assert not M.degenerate('The particle marks a completed action in the past tense of many verbs.')
    assert not M.degenerate('short')


def test_language_and_chrf():
    assert M.language('Chinese') == 'Chinese' and M.language('Mandarin Chinese.') == 'Chinese'
    assert M.language('Japanese') == 'Japanese' and M.language('English') == 'English'
    assert M.language('I do not know') == 'other'
    assert M.chrf('the cat sat on the mat', 'the cat sat on the mat', 'en') == 100.0
    assert M.chrf('猫坐在垫子上', '猫坐在垫子上', 'zh') == 100.0
    assert M.chrf('完全不同', '猫坐在垫子上', 'zh') < 10


def test_first_sentence():
    assert M.first_sentence('三原色是红、蓝、黄。这些颜色被称为原色。', 'zh') == '三原色是红、蓝、黄。'
    assert M.first_sentence('It is red. Then blue.', 'en') == 'It is red.'
