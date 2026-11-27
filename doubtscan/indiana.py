"""Score the Kaggle Indiana University chest X-ray set (the "new hospital") with the NIH-only DenseNet-121.

One frontal scan per report. Findings come from the report's curated MeSH/Problems tags,
matched onto the same 9 findings and order as doubtscan.vinbig.

  python -m doubtscan.indiana --root /kaggle/input/datasets/raddar/chest-xrays-indiana-university \
      --out /kaggle/working/indiana.npz
"""
import argparse, re
import numpy as np
import pandas as pd
from .vinbig import FINDINGS, WEIGHTS

PATTERNS = {
    "Atelectasis": r"atelecta",
    "Cardiomegaly": r"cardiomegaly",
    "Consolidation": r"consolidat",
    "Infiltration": r"infiltrat",
    "Effusion": r"effusion",
    "Pleural_Thickening": r"pleur\w*[^;]*thick|thick\w*[^;]*pleur",
    "Pneumothorax": r"pneumothorax",
    "Fibrosis": r"fibrosis",
    "Nodule/Mass": r"nodule|\bmass\b",
}


def build_labels(reports_csv, uids):
    rep = pd.read_csv(reports_csv).set_index("uid")
    text = (rep["MeSH"].fillna("") + ";" + rep["Problems"].fillna("")).str.lower()
    Y = np.zeros((len(uids), len(FINDINGS)), int)
    for i, u in enumerate(uids):
        t = text.get(u, "")
        for k, (name, _) in enumerate(FINDINGS):
            Y[i, k] = int(re.search(PATTERNS[name], t) is not None)
    return Y


def load_png(path):
    import cv2
    a = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5))  # same preprocessing as vinbig.load_dicom
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255
    h, w = a.shape
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    a = cv2.resize(a[y:y + s, x:x + s], (224, 224), interpolation=cv2.INTER_AREA)
    a = (2 * (np.clip(a, 0, 255) / 255.0) - 1.0) * 1024
    return a[None].astype(np.float32)


def main():
    import torch
    import torchxrayvision as xrv
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="indiana.npz")
    ap.add_argument("--n", type=int, default=0, help="limit scans (0 = all frontal)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    proj = pd.read_csv(f"{a.root}/indiana_projections.csv")
    proj = proj[proj["projection"] == "Frontal"].drop_duplicates("uid")
    if a.n:
        proj = proj.sample(n=min(a.n, len(proj)), random_state=0)
    uids, files = proj["uid"].values, proj["filename"].values
    Y = build_labels(f"{a.root}/indiana_reports.csv", uids)
    print(f"{len(uids)} frontal scans; scans with a finding: {int((Y.sum(1) > 0).sum())}")
    for k, (name, _) in enumerate(FINDINGS):
        print(f"  {name:20s} positives: {int(Y[:, k].sum())}")

    class DS(torch.utils.data.Dataset):
        def __len__(s): return len(uids)
        def __getitem__(s, i):
            return torch.from_numpy(load_png(f"{a.root}/images/images_normalized/{files[i]}"))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.models.DenseNet(weights=WEIGHTS).to(dev).eval()
    P = list(model.pathologies)
    loader = torch.utils.data.DataLoader(DS(), batch_size=a.batch, num_workers=a.workers)
    out = []
    with torch.no_grad():
        for b, x in enumerate(loader):
            out.append(model(x.to(dev)).cpu().numpy())
            if b % 10 == 0:
                print(f"{min((b + 1) * a.batch, len(uids))}/{len(uids)}", flush=True)
    out = np.concatenate(out)
    if np.nanmin(out) < 0 or np.nanmax(out) > 1:
        out = 1 / (1 + np.exp(-out))
    cols = [np.maximum(out[:, P.index("Nodule")], out[:, P.index("Mass")]) if n == "Nodule/Mass"
            else out[:, P.index(n)] for n, _ in FINDINGS]
    np.savez(a.out, S=np.stack(cols, 1), Y=Y, ids=np.array([f"indiana-{u}" for u in uids]),
             labels=np.array([n for n, _ in FINDINGS]))
    print("saved", a.out)


if __name__ == "__main__":
    main()
