"""Calibrate -> test -> shift -> recalibrate. Writes web/data.js for the dashboard.

  python -m doubtscan.experiment --demo
  python -m doubtscan.experiment --cal data/vindr_train.npz --test data/vindr_test.npz --shift data/padchest.npz
"""
import argparse, json
import numpy as np
from . import crc, synth

ALPHAS = [0.05, 0.10, 0.15, 0.20]
RECAL_SIZES = [25, 50, 100, 200, 400, 800]


def load(path):
    z = np.load(path, allow_pickle=True)
    return z["S"].astype(float), z["Y"].astype(float), list(z["ids"]), list(z["labels"])


def demo():
    out = []
    for n, site, seed in [(4000, "A", 1), (2000, "A", 2), (3000, "B", 3)]:
        S, Y = synth.make(n, site, seed)
        out.append((S, Y, [f"{site}{seed}-{i:04d}" for i in range(n)], synth.LABELS))
    return out


def usable_columns(sets, min_pos=5):
    """Keep findings that every set scores and annotates, with enough positives to say anything."""
    ok = np.ones(len(sets[0][3]), bool)
    for S, Y, _, _ in sets:
        ok &= ~np.isnan(S).any(0) & ~np.isnan(Y).all(0) & (np.nan_to_num(Y).sum(0) >= min_pos)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cal"), ap.add_argument("--test"), ap.add_argument("--shift")
    ap.add_argument("--out", default="web/data.js")
    ap.add_argument("--cap", type=int, default=3000, help="max scans per set sent to the dashboard")
    a = ap.parse_args()
    sets = demo() if a.demo else [load(a.cal), load(a.test), load(a.shift)]
    ok = usable_columns(sets)
    labels = [l for l, k in zip(sets[0][3], ok) if k]
    rng = np.random.default_rng(0)
    cal, test, shift = [(S[:, ok], np.nan_to_num(Y[:, ok]).astype(int), ids) for S, Y, ids, _ in sets]
    perm = rng.permutation(len(shift[0]))  # shuffle the new hospital: first m scans = recal sample
    shift = (shift[0][perm], shift[1][perm], [shift[2][i] for i in perm])

    print(f"{len(labels)} findings: {', '.join(labels)}\n")
    print("alpha | VinDr test | new hospital (no fix) | new hospital (recal m=200) | auto-resolved")
    for al in ALPHAS:
        t = crc.calibrate(cal[0], cal[1], al)
        r_test = crc.evaluate(test[0], test[1], t)
        r_shift = crc.evaluate(shift[0], shift[1], t)
        rec = []
        for seed in range(30):
            p = np.random.default_rng(seed).permutation(len(shift[0]))
            tr, ev = p[:200], p[200:]
            t2 = crc.calibrate(shift[0][tr], shift[1][tr], al)
            rec.append(crc.evaluate(shift[0][ev], shift[1][ev], t2))
        print(f"{al:.2f}  | {r_test['miss']:.3f}      | {r_shift['miss']:.3f}                 "
              f"| {np.mean([x['miss'] for x in rec]):.3f}                      | {np.mean([x['auto'] for x in rec]):.2f}")

    al = 0.10  # labeled scans a new hospital needs, at a 10% budget
    need = None
    for m in RECAL_SIZES:
        ms = []
        for seed in range(60):
            p = np.random.default_rng(seed).permutation(len(shift[0]))
            t2 = crc.calibrate(shift[0][p[:m]], shift[1][p[:m]], al)
            ms.append(crc.evaluate(shift[0][p[m:]], shift[1][p[m:]], t2)["miss"])
        p90 = np.percentile(ms, 90)
        print(f"m={m:4d}: mean miss {np.mean(ms):.3f}  (90th pct of 60 draws {p90:.3f})")
        if need is None and p90 <= al + 0.05:
            need = m
    print(f"\nlabeled scans needed at a 10% budget (90% of draws within 5 points of it): {need}")

    def pack(d):
        n = min(a.cap, len(d[0]))
        return {"S": np.round(d[0][:n], 3).tolist(), "Y": d[1][:n].tolist(), "ids": d[2][:n]}

    data = {"labels": labels, "cal": pack(cal), "test": pack(test), "shift": pack(shift),
            "report": {"need10": need, "demo": a.demo}}
    with open(a.out, "w") as f:
        f.write("window.DATA=" + json.dumps(data, separators=(",", ":")) + ";")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
