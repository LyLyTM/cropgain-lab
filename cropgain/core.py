"""Exact model of how baseline choice and scoring rules move measured
crop gains in spatial (direction) evaluation.

Directions live on an 8-cycle (positions 0..7); by symmetry the true
direction is 0.  An evaluation arm (initial answer, full-image retry,
crop) is a probability distribution over predicted positions.  A
scoring rule is a hit set: the set of predicted positions counted
correct.  Multiple-choice scoring with distractors is modelled as:
the model picks the option nearest (circular distance) to its
predicted direction, ties broken by a stated rule; the answer is a
hit iff the picked option is the truth (position 0).

Everything is exact rational arithmetic (Fraction); censuses enumerate
finite grids of distributions, no Monte Carlo.
"""

from fractions import Fraction
from itertools import combinations, product

POSITIONS = tuple(range(8))


def circ_dist(a, b):
    d = abs(a - b) % 8
    return min(d, 8 - d)


def mc_pick(prediction, options, tie="truth"):
    """Option nearest to prediction; tie in {"truth","away","first","last"}."""
    best = min(circ_dist(prediction, o) for o in options)
    cands = [o for o in options if circ_dist(prediction, o) == best]
    if tie == "truth":
        return 0 if 0 in cands else min(cands)
    if tie == "away":
        rest = [o for o in cands if o != 0]
        return min(rest) if rest else 0
    if tie == "first":
        return min(cands)
    if tie == "last":
        return max(cands)
    raise ValueError(tie)


def mc_hit_set(distractors, tie="truth"):
    options = (0,) + tuple(distractors)
    return frozenset(p for p in POSITIONS if mc_pick(p, options, tie) == 0)


EXACT = frozenset({0})
TOLERANT = frozenset({7, 0, 1})          # |offset| <= 1
ADJACENT = (7, 1, 4)                     # distractors at +-1 and opposite
NO_ADJACENT = (6, 2, 4)                  # distractors at +-2 and opposite


def normalize(weights):
    """weights: dict position->weight or sequence over POSITIONS."""
    if isinstance(weights, dict):
        w = [Fraction(weights.get(p, 0)) for p in POSITIONS]
    else:
        w = [Fraction(x) for x in weights]
    total = sum(w)
    if total <= 0:
        raise ValueError("empty distribution")
    return tuple(x / total for x in w)


def score(dist, hit_set):
    return sum(dist[p] for p in hit_set)


def gain(crop, base, hit_set):
    return score(crop, hit_set) - score(base, hit_set)


def mean_angular_error(dist):
    """Mean circular distance to truth, in 45-degree steps."""
    return sum(dist[p] * circ_dist(p, 0) for p in POSITIONS)


def adjacent_mass(dist):
    return dist[7] + dist[1]


def contrast_closed_form(crop, base):
    """gain under MC-no-adjacent (tie->truth) minus gain under exact.

    MC with distractors {+-2, opposite} and ties broken toward the
    truth has hit set {7,0,1}; exact has {0}; so the contrast is the
    difference of adjacent-offset mass between the two arms.
    """
    return adjacent_mass(crop) - adjacent_mass(base)


def grid_distributions(positions, max_weight):
    """All distributions with integer weights 0..max_weight on positions."""
    out = []
    for w in product(range(max_weight + 1), repeat=len(positions)):
        if any(w):
            out.append(normalize(dict(zip(positions, w))))
    return out


def sign(x):
    return (x > 0) - (x < 0)


def retry_distribution(initial, stay, redraw):
    """Second pass: keep the initial answer w.p. `stay`, else redraw."""
    stay = Fraction(stay)
    return tuple(stay * initial[p] + (1 - stay) * redraw[p]
                 for p in POSITIONS)


def invalid_adjusted_score(dist, hit_set, invalid_rate, mode):
    """Score when a fraction of outputs are unparseable.

    mode "wrong": invalid counts as a miss (denominator = all items).
    mode "excluded": invalid items leave the denominator.
    Invalidity is assumed independent of the predicted direction.
    """
    q = Fraction(invalid_rate)
    raw = score(dist, hit_set)
    if mode == "wrong":
        return (1 - q) * raw
    if mode == "excluded":
        return raw
    raise ValueError(mode)


def paired_gain_sign_probs(p_plus, p_minus, n):
    """Exact P(sum<0), P(sum=0), P(sum>0) for n iid items whose paired
    gain is +1 w.p. p_plus, -1 w.p. p_minus, else 0.  DP convolution."""
    p_plus, p_minus = Fraction(p_plus), Fraction(p_minus)
    p_zero = 1 - p_plus - p_minus
    # Integer-weight DP over the common denominator (exact, faster).
    from math import gcd
    den = p_plus.denominator * p_minus.denominator // gcd(
        p_plus.denominator, p_minus.denominator)
    w_plus = int(p_plus * den)
    w_minus = int(p_minus * den)
    w_zero = den - w_plus - w_minus
    dist = [0] * (2 * n + 1)
    dist[n] = 1
    lo = hi = n
    for _ in range(n):
        nxt = [0] * (2 * n + 1)
        for s in range(lo, hi + 1):
            v = dist[s]
            if v:
                nxt[s + 1] += v * w_plus
                nxt[s] += v * w_zero
                nxt[s - 1] += v * w_minus
        dist = nxt
        lo -= 1
        hi += 1
    total = den ** n
    neg = Fraction(sum(dist[:n]), total)
    zero = Fraction(dist[n], total)
    pos = Fraction(sum(dist[n + 1:]), total)
    return neg, zero, pos


def all_layouts(k=3):
    """All choices of k distractors from the 7 non-truth positions."""
    return list(combinations(range(1, 8), k))
