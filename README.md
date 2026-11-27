# Doubt Scan
Conformal risk control around an unchanged chest X-ray model (TorchXRayVision DenseNet-121, NIH weights).

    python -m pytest -q
    python -m doubtscan.experiment --demo        # synthetic, runs anywhere
    xdg-open web/index.html

Real data: extract scores (`python -m doubtscan.extract ...`), then
`python -m doubtscan.experiment --cal ... --test ... --shift ...`, then `python -m doubtscan.gradcam ...`.
