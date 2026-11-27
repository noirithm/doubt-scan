"""Score the Kaggle VinBigData CXR competition train set with the NIH-only DenseNet-121.

15,000 DICOMs, each read by 3 radiologists (rad_id), 14 finding classes + "No finding".
The competition's test DICOMs have no public labels, so we split train ourselves.

  python -m doubtscan.vinbig --root /kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection \
      --out-dir /kaggle/working --n 4500
Writes vinbig_cal.npz (2/3 of the scans) and vinbig_test.npz (1/3).
"""
import argparse
import numpy as np
import pandas as pd

WEIGHTS = "densenet121-res224-nih"
# (our finding name, competition class_name). Nodule/Mass is one class in the competition.
FINDINGS = [("Atelectasis", "Atelectasis"), ("Cardiomegaly", "Cardiomegaly"),
            ("Consolidation", "Consolidation"), ("Infiltration", "Infiltration"),
            ("Effusion", "Pleural effusion"), ("Pleural_Thickening", "Pleural thickening"),
            ("Pneumothorax", "Pneumothorax"), ("Fibrosis", "Pulmonary fibrosis"),
            ("Nodule/Mass", "Nodule/Mass")]


def build_labels(train_csv, image_ids, min_votes=2):
    """Image-level label = marked by at least `min_votes` of the 3 radiologists."""
    df = pd.read_csv(train_csv)
    df = df[df["class_name"] != "No finding"]
    votes = df.groupby(["image_id", "class_name"])["rad_id"].nunique().unstack(fill_value=0)
    votes = votes.reindex(index=image_ids, columns=[c for _, c in FINDINGS], fill_value=0)
    return (votes.values >= min_votes).astype(int)


def load_dicom(path):
    import cv2, pydicom
    ds = pydicom.dcmread(path)
    a = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = a.max() - a
    lo, hi = np.percentile(a, (0.5, 99.5))
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255
    h, w = a.shape
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2  # center square crop, as TorchXRayVision does
    a = cv2.resize(a[y:y + s, x:x + s], (224, 224), interpolation=cv2.INTER_AREA)
    a = (2 * (np.clip(a, 0, 255) / 255.0) - 1.0) * 1024  # same [-1024, 1024] scale xrv uses
    return a[None].astype(np.float32)


def main():
    import torch
    import torchxrayvision as xrv
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--n", type=int, default=4500, help="scans to score (random, seed 0)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    ids_all = pd.read_csv(f"{a.root}/train.csv")["image_id"].unique()
    ids = np.random.default_rng(0).permutation(ids_all)[: a.n]
    Y = build_labels(f"{a.root}/train.csv", ids)

    class DS(torch.utils.data.Dataset):
        def __len__(s): return len(ids)
        def __getitem__(s, i): return torch.from_numpy(load_dicom(f"{a.root}/train/{ids[i]}.dicom"))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.models.DenseNet(weights=WEIGHTS).to(dev).eval()
    P = list(model.pathologies)
    loader = torch.utils.data.DataLoader(DS(), batch_size=a.batch, num_workers=a.workers)
    out = []
    with torch.no_grad():
        for b, x in enumerate(loader):
            out.append(model(x.to(dev)).cpu().numpy())
            if b % 10 == 0:
                print(f"{min((b + 1) * a.batch, len(ids))}/{len(ids)}", flush=True)
    out = np.concatenate(out)
    if np.nanmin(out) < 0 or np.nanmax(out) > 1:
        out = 1 / (1 + np.exp(-out))
    cols = []
    for name, _ in FINDINGS:
        cols.append(np.maximum(out[:, P.index("Nodule")], out[:, P.index("Mass")]) if name == "Nodule/Mass"
                    else out[:, P.index(name)])
    S = np.stack(cols, 1)
    labels = np.array([n for n, _ in FINDINGS])
    k = int(len(ids) * 2 / 3)
    for tag, sl in (("cal", slice(0, k)), ("test", slice(k, None))):
        np.savez(f"{a.out_dir}/vinbig_{tag}.npz", S=S[sl], Y=Y[sl],
                 ids=np.array([f"{tag}-{i}" for i in ids[sl]]), labels=labels)
        print(tag, S[sl].shape, "scans with a finding:", int((Y[sl].sum(1) > 0).sum()))


if __name__ == "__main__":
    main()
