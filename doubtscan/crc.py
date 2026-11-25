"""Conformal risk control on the false-negative rate (Angelopoulos et al., 2022).

A shortlist for one scan is {finding k : score[k] >= t}. Lowering t can only
add findings, so the loss (share of true findings missed) never increases as t
falls. That monotonicity is what the guarantee needs.
"""
import numpy as np

GRID = np.linspace(1.0, 0.0, 1001)  # cutoffs, strict -> lenient


def fnr_loss(S, Y, t):
    """Per-scan share of true findings missed. Only meaningful where Y.sum(1) > 0."""
    pos = Y.sum(1)
    hit = ((S >= t) & (Y == 1)).sum(1)
    return 1.0 - hit / np.maximum(pos, 1)


def calibrate(S, Y, alpha):
    """Largest cutoff t with (sum(loss) + B) / (n + 1) <= alpha, B = 1.

    Uses only scans that have at least one true finding, so the budget reads as
    "share of true findings missed".
    """
    keep = Y.sum(1) > 0
    S, Y = S[keep], Y[keep]
    n = len(S)
    lo, hi = 0, len(GRID) - 1  # GRID[hi] = 0.0 is the fallback: list everything
    while lo < hi:  # condition is monotone in the index, so binary search works
        mid = (lo + hi) // 2
        if (fnr_loss(S, Y, GRID[mid]).sum() + 1.0) / (n + 1) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return float(GRID[lo])


def evaluate(S, Y, t):
    """Miss rate, triage split and per-finding miss rates at cutoff t."""
    pred = S >= t
    size = pred.sum(1)
    has = Y.sum(1) > 0
    loss = fnr_loss(S, Y, t)
    auto = size <= 1
    per = []
    for k in range(Y.shape[1]):
        pk = Y[:, k] == 1
        n = int(pk.sum())
        per.append({"n": n, "miss": float(1 - pred[pk, k].mean()) if n else None})
    return {
        "t": t,
        "miss": float(loss[has].mean()) if has.any() else 0.0,
        "auto": float(auto.mean()),
        "flagged": float((~auto).mean()),
        "auto_miss": float(loss[has & auto].mean()) if (has & auto).any() else 0.0,
        "mean_size": float(size.mean()),
        "per_finding": per,
    }
