import numpy as np
from doubtscan import crc, synth


def test_guarantee_holds_iid():
    alpha, misses = 0.10, []
    for seed in range(200):
        S, Y = synth.make(1500, "A", seed)
        t = crc.calibrate(S[:700], Y[:700], alpha)
        misses.append(crc.evaluate(S[700:], Y[700:], t)["miss"])
    assert np.mean(misses) <= alpha + 0.01


def test_shift_breaks_it_and_recal_fixes_it():
    alpha = 0.10
    SA, YA = synth.make(3000, "A", 1)
    SB, YB = synth.make(4000, "B", 2)
    t = crc.calibrate(SA, YA, alpha)
    assert crc.evaluate(SB, YB, t)["miss"] > alpha + 0.05
    t2 = crc.calibrate(SB[:300], YB[:300], alpha)
    assert abs(crc.evaluate(SB[300:], YB[300:], t2)["miss"] - alpha) < 0.05


def test_stricter_budget_never_raises_cutoff():
    S, Y = synth.make(2000, "A", 3)
    ts = [crc.calibrate(S, Y, a) for a in (0.30, 0.20, 0.10, 0.05)]
    assert ts == sorted(ts, reverse=True)
