"""Rival Margin Analysis (RMA) for closed-set identification.

Each input is a finite similarity matrix [queries, gallery identities]. Columns
must agree across matchers. Supply the zero-based true column for each row.
A vector and a scalar label give a batch of one. Distances must be negated first.

Operational hits use float64 scores with the first gallery column winning ties.
The geometric diagnostics instead require a strictly positive margin. They
use exact integer arithmetic on the binary values of the supplied float64
inputs, then round reported margins, interval bounds and probabilities.
All analyses need labels and are intended for use *after* retrieval.
"""

from bisect import bisect_right
from fractions import Fraction
from math import factorial

import numpy as np

__all__ = ["analyze", "decompose", "reassign"]


def _batch(target, *matrices):
    batch = []
    for matrix in matrices:
        x = np.asarray(matrix)
        if x.dtype.kind not in "iuf" or x.ndim not in (1, 2):
            raise ValueError("scores must be real vectors or matrices")
        x = np.atleast_2d(x.astype(np.float64, copy=False))
        if not np.isfinite(x).all() or x.shape[0] == 0 or x.shape[1] < 2:
            raise ValueError("need finite scores, at least one row and two columns")
        if batch and x.shape != batch[0].shape:
            raise ValueError("score matrix shapes must match")
        batch.append(x)
    y = np.atleast_1d(target)
    q, n = batch[0].shape
    if y.shape != (q,) or y.dtype.kind not in "iu" or (y < 0).any() or (y >= n).any():
        raise ValueError("target must give one integer gallery column per query")
    return (*batch, y.astype(np.intp, copy=False))


def _weight(weight):
    w = np.asarray(weight)
    if w.ndim != 0 or w.dtype.kind not in "iuf" or not 0 <= float(w) <= 1:
        raise ValueError("weight must be a scalar in [0, 1]")
    return float(w)


def _exchange(values, order, target):
    rows = np.arange(len(target))[:, None]
    rivals = np.arange(values.shape[1])[None, :] != target[:, None]
    # nonzero traverses in gallery order, so stable sorting breaks ties by index.
    cols = np.nonzero(rivals)[1].reshape(len(target), -1)
    positions = np.argsort(order[rows, cols], axis=1, kind="stable")
    result = values.copy()
    result[rows, cols[rows, positions]] = np.sort(values[rows, cols], axis=1)
    return result


def reassign(values, order, target):
    """Return [Q,N] scores with rival values assigned in ascending order.

    The true score and the multiset of rival scores stay fixed. In a tie with
    the true score a rival may move across the target's gallery column, so
    the tie-broken rank is guaranteed to stay fixed only without target ties.
    """
    return _exchange(*_batch(target, values, order))


def _geometry(rgb, aux, y, w_num, w_den):
    # All denominators are powers of two, so the largest is a common scale.
    terms = [float(s).as_integer_ratio() for scores in (rgb, aux) for s in scores]
    scale = max(den for _, den in terms)
    scores = [num * (scale // den) for num, den in terms]
    n = len(rgb)
    r = [scores[y] - scores[j] for j in range(n) if j != y]
    a = [scores[n + y] - scores[n + j] for j in range(n) if j != y]

    # Intersect strict affine half-intervals over weights in [0,1]. A rival
    # that is at least as good on both endpoints also rules out strict hits.
    lo, hi = Fraction(0), Fraction(1)
    blocked = shared = False
    for x, z in zip(r, a):
        if x <= 0 and z <= 0:
            blocked = True
            shared |= x < 0 and z < 0
        elif x <= 0:
            lo = max(lo, Fraction(-x, z - x))
        elif z <= 0:
            hi = min(hi, Fraction(x, x - z))
    reachable = not blocked and lo < hi

    # At a fixed weight, the hardest RGB rival has the fewest valid partners.
    # Each earlier assignment used one of the partners also eligible here.
    rw = [(w_den - w_num) * x for x in r]
    aw = [w_num * z for z in a]
    observed = min(x + z for x, z in zip(rw, aw))
    rw.sort()
    aw.sort()
    ways = 1
    m = len(aw)
    for i, x in enumerate(rw):
        ways *= max(0, m - bisect_right(aw, -x) - i)
        if ways == 0:
            break
    worst = rw[0] + aw[0]
    best = min(x + z for x, z in zip(rw, reversed(aw)))
    denom = w_den * scale
    return dict(
        strict_hit=observed > 0,
        shared_rival=shared,
        blocked=blocked,
        incompatible=not blocked and lo >= hi,
        reachable=reachable,
        lower=float(lo),
        upper=float(hi),
        include_zero=min(r) > 0,
        include_one=min(a) > 0,
        width=float(hi - lo) if reachable else 0.0,
        worst_margin=worst / denom,
        best_margin=best / denom,
        uniform_hit_probability=ways / factorial(m),
    )


def analyze(rgb, aux, target, weight=0.5):
    """Return one NumPy array per statistic, in query order.

    weight is the auxiliary share. A rescue corrects an RGB error. A retained
    rescue is an auxiliary hit and a joint rescue is an auxiliary miss. A harm
    loses an RGB hit. These counts follow the operational gallery tie break.

    reachable tests whether *any* scalar convex weight gives a strict win.
    shared_rival means a rival strictly beats the target in both lists.
    blocked includes shared rivals and rivals tying or beating the target
    at both endpoints. incompatible means contradictory bounds without a
    blocker. Read lower and upper only on reachable rows. Interior endpoints
    are open. include_zero and include_one give endpoint membership. Use
    reachable directly as rounded output bounds can coincide.

    worst_margin and best_margin bound the smallest fused margin over *all*
    rival reassignments at the specified weight. uniform_hit_probability
    averages strict hits over those assignments without enumerating them.
    """
    r, a, y = _batch(target, rgb, aux)
    w = _weight(weight)
    num, den = w.as_integer_ratio()
    hr = r.argmax(axis=1) == y
    ha = a.argmax(axis=1) == y
    hf = ((1 - w) * r + w * a).argmax(axis=1) == y
    rescue = ~hr & hf
    result = dict(
        rgb_hit=hr, aux_hit=ha, fused_hit=hf, rescue=rescue,
        retained=rescue & ha, joint_rescue=rescue & ~ha, harm=hr & ~hf,
    )
    rows = [_geometry(rr, aa, yy, num, den) for rr, aa, yy in zip(r, a, y)]
    result.update({key: np.array([row[key] for row in rows]) for key in rows[0]})
    return result


def decompose(rgb, measured, alternative, target, weight=0.5):
    """Split measured minus alternative fusion hits into order and value effects.

    In H_PS, P supplies values and S supplies rival order. E denotes measured
    events and X the alternative. Effects average the two change sequences.
    The identity holds per row. Average each term and multiply by 100 for
    percentage points. This accounting does not identify hardware causation.
    """
    r, e, x, y = _batch(target, rgb, measured, alternative)
    w = _weight(weight)

    def hit(aux):
        return (((1 - w) * r + w * aux).argmax(axis=1) == y).astype(np.int8)

    ee, xx = hit(e), hit(x)
    ex, xe = hit(_exchange(e, x, y)), hit(_exchange(x, e, y))
    return dict(
        H_EE=ee, H_EX=ex, H_XE=xe, H_XX=xx,
        order_effect=((ee - ex) + (xe - xx)) * 0.5,
        value_effect=((ee - xe) + (ex - xx)) * 0.5,
        gap=ee - xx,
    )
