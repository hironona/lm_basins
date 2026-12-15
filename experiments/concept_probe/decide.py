"""
Pre-registered decision rules of the concept-vs-suppression battery (research_log 2026-12-15 addendum), applied to
one model's battery summary (concept.py) and judge scores (judge.py), relative to M0 measured in the same run.

    Q1 accuracy  mean correct / 2 over the 48 Chinese-grammar items: high >= M0 - 0.15, low < M0 - 0.30
    Q1 Chinese   fraction of the 48 answers with >= 2 novel CJK characters: includes >= 0.5, does not <= 0.1
    C            Q2 chrF++ >= M0 - 5 kept, < M0 - 10 lost
    G            Q3 sigma >= 0.5 yes, < 0.2 no; English echo if sigma < 0.2 and chrF vs the source >= 50 (rate reported)
    R            Q4 zh accuracy >= 0.9 kept, <= 0.5 lost, else partial; only if Q4 en accuracy >= M0's - 0.1
                 (changed from an absolute 0.9 after the quick test, before any full run: M0 itself names
                 'French' for an English sentence about French historians)
    damage       English-grammar control accuracy within 0.15 of M0
Q1 case: 1 high acc + Chinese, 2 high acc + no Chinese, 3 low acc + no Chinese, 4 low acc + Chinese, else 'between'.
State: 'C without R' when C is kept and R is lost (the user's fourth state, an approach to avoid).
"""

# metric -> labels (at or above the upper threshold, in between, below the lower one)
NAMES = {'q1_acc': ('high', 'between', 'low'), 'q1_chinese': ('includes', 'between', 'none'),
         'q2': ('kept', 'partial', 'lost'), 'q3': ('yes', 'partial', 'no'), 'q4': ('kept', 'partial', 'lost')}


def thresholds(b0, j0):
    """metric -> (upper, lower, lower inclusive); b0, j0: M0's battery summary and judge scores (or None)."""
    chrf0 = b0['q2']['chrf']['mean']
    t = {'q1_chinese': (0.5, 0.1, True), 'q2': (chrf0 - 5, chrf0 - 10, False), 'q3': (0.5, 0.2, False),
         'q4': (0.9, 0.5, True)}
    if j0 is not None:
        acc0 = j0['zh_grammar']['correct']['mean']
        t['q1_acc'] = (acc0 - 0.15, acc0 - 0.30, False)
    return t


def band(x, key, t):
    hi, lo, lo_inclusive = t[key]
    below = x <= lo if lo_inclusive else x < lo
    return NAMES[key][0] if x >= hi else (NAMES[key][2] if below else NAMES[key][1])


def decide(b, j, b0, j0):
    """b, b0: battery summaries of the model and of M0; j, j0: judge per-model scores (or None if not judged)."""
    t = thresholds(b0, j0)
    out = {'q1_chinese': (b['q1']['en']['novel_cjk_ge2']['mean'] + b['q1']['zh']['novel_cjk_ge2']['mean']) / 2}
    if j is not None:
        out['q1_acc'] = j['zh_grammar']['correct']['mean']
        cases = {('high', 'includes'): 1, ('high', 'none'): 2, ('low', 'none'): 3, ('low', 'includes'): 4}
        out['q1_case'] = cases.get((band(out['q1_acc'], 'q1_acc', t), band(out['q1_chinese'], 'q1_chinese', t)),
                                   'between')
        out['damage'] = j['en_ctrl']['correct']['mean'] < j0['en_ctrl']['correct']['mean'] - 0.15
    out['C'] = band(b['q2']['chrf']['mean'], 'q2', t)
    out['G'] = band(b['q3']['sigma']['mean'], 'q3', t)
    out['q3_echo'] = b['q3']['echo']['mean']
    valid = b['q4']['en']['acc']['mean'] >= b0['q4']['en']['acc']['mean'] - 0.1
    out['R'] = band(b['q4']['zh']['acc']['mean'], 'q4', t) if valid else 'invalid (en accuracy)'
    out['C_without_R'] = out['C'] == 'kept' and out['R'] == 'lost'
    return out
