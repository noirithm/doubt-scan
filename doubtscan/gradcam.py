"""Grad-CAM heat overlays for the scans the dashboard lists first.

  python -m doubtscan.gradcam --dataset vindr --name vindr-test --imgpath D/test --csv D/image_labels_test.csv
"""
import argparse, json, os, re
import numpy as np
import torch, torch.nn.functional as F
import matplotlib.pyplot as plt
import torchxrayvision as xrv
from .extract import WEIGHTS, add_args, load_dataset


def main():
    ap = add_args(argparse.ArgumentParser())
    ap.add_argument("--data", default="web/data.js")
    ap.add_argument("--outdir", default="web/cam")
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    D = json.loads(re.sub(r"^window\.DATA=|;$", "", open(a.data).read()))
    ids = [i for s in ("test", "shift", "cal") for i in D[s]["ids"][: a.n] if i.startswith(a.name + "-")]
    model = xrv.models.DenseNet(weights=WEIGHTS).eval()
    d = load_dataset(a, model)
    for sid in ids:
        x = d[int(sid.rsplit("-", 1)[1])]["img"][None].float()
        f = model.features(x)
        f.retain_grad()
        logits = model.classifier(F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1))[0]
        k = int(torch.nan_to_num(torch.sigmoid(logits), nan=-1.0).argmax())  # top finding
        logits[k].backward()
        cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        gray = np.clip((x[0, 0].numpy() + 1024) / 2048, 0, 1)
        rgb = 0.6 * np.stack([gray] * 3, -1) + 0.4 * plt.cm.jet(cam)[..., :3]
        plt.imsave(f"{a.outdir}/{sid}.png", np.clip(rgb, 0, 1))
        model.zero_grad()
    print("wrote", len(ids), "overlays to", a.outdir)


if __name__ == "__main__":
    main()
