"""Score a chest X-ray dataset with the NIH-only DenseNet-121, used unchanged.

  python -m doubtscan.extract --dataset vindr --name vindr-train \
      --imgpath D/train --csv D/image_labels_train.csv --out data/vindr_train.npz
  python -m doubtscan.extract --dataset padchest --name padchest --physician-only \
      --imgpath P/images --csv P/PADCHEST_chest_x_ray_images_labels_160K.csv --out data/padchest.npz
"""
import argparse
import numpy as np
import torch, torchvision
import torchxrayvision as xrv

WEIGHTS = "densenet121-res224-nih"  # single-source weights: VinDr and PadChest are unseen


def add_args(ap):
    ap.add_argument("--dataset", choices=["vindr", "padchest"], required=True)
    ap.add_argument("--name", required=True, help="prefix for scan ids, e.g. vindr-test")
    ap.add_argument("--imgpath", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--physician-only", action="store_true", help="PadChest: keep radiologist-labeled rows")
    return ap


def load_dataset(a, model):
    tf = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    csv = a.csv
    if a.physician_only:  # PadChest's manually annotated part (MethodLabel == "Physician")
        import pandas as pd
        df = pd.read_csv(csv, low_memory=False)
        df = df[df["MethodLabel"] == "Physician"]
        csv = f"/tmp/{a.name}_physician.csv"
        df.to_csv(csv, index=False)
    if a.dataset == "vindr":
        d = xrv.datasets.VinDr_Dataset(imgpath=a.imgpath, csvpath=csv, transform=tf)
    else:
        d = xrv.datasets.PC_Dataset(imgpath=a.imgpath, csvpath=csv, views=["PA"],
                                    unique_patients=False, transform=tf)
    xrv.datasets.relabel_dataset(model.pathologies, d)  # line dataset labels up with the model's
    return d


def main():
    ap = add_args(argparse.ArgumentParser())
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.models.DenseNet(weights=WEIGHTS).to(dev).eval()
    d = load_dataset(a, model)
    idx = np.arange(len(d))
    if a.limit:
        idx = np.sort(np.random.default_rng(0).permutation(len(d))[: a.limit])
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(d, idx), batch_size=a.batch, num_workers=2)
    S, Y = [], []
    with torch.no_grad():
        for b, batch in enumerate(loader):
            S.append(model(batch["img"].to(dev)).cpu().numpy())
            Y.append(batch["lab"].numpy())
            if b % 20 == 0:
                print(f"{min((b + 1) * a.batch, len(idx))}/{len(idx)}", flush=True)
    S, Y = np.concatenate(S), np.concatenate(Y)
    if np.nanmin(S) < 0 or np.nanmax(S) > 1:  # make sure scores are probabilities
        S = 1 / (1 + np.exp(-S))
    ids = np.array([f"{a.name}-{i}" for i in idx])
    np.savez(a.out, S=S, Y=Y, ids=ids, labels=np.array(model.pathologies))
    print("saved", a.out, S.shape)


if __name__ == "__main__":
    main()
