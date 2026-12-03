"""train.py - train one CNN branch on synthetic data and compare it with a predict-zero baseline.

Run:  python train.py        (requires CUDA-enabled PyTorch and an NVIDIA GPU)
Ratio < 1.0 for a target means the model beats always predicting 0 for that target.
"""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from branches import SideNet, TopNet, evaluate, train_epoch
from generator import LinkConfig, PairedLinks, sample_theta, targets

VIEW = "side"        # "side" or "top"
QUICK = True         # coarse images (0.04 mm/px) for fast runs; False = full resolution
N_TRAIN, N_VAL = 1500, 100
EPOCHS, BATCH, LR = 15, 8, 1e-3
TRAIN_DEFECT_RATE = 0.5   # more defects while training; validation keeps the default 25%


def cache(ds, name):
    """Render once and keep in memory: each index always gives the same image anyway."""
    t = time.time()
    print(f"rendering {len(ds)} {name} samples ...", flush=True)
    xs, ys = zip(*[ds[i] for i in range(len(ds))])
    print(f"  done in {time.time() - t:.0f} s", flush=True)
    return TensorDataset(torch.stack(xs), torch.stack(ys))


def baseline(n, seed, view, cfg):
    """Mean absolute error of always predicting 0, on the same validation links."""
    k = 0 if view == "side" else 1
    Y = np.stack([targets(sample_theta(np.random.default_rng([seed, i]), cfg))[k] for i in range(n)])
    return np.abs(Y).mean(0)


def training_device():
    """Require CUDA so training cannot silently fall back to the CPU."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable in this Python environment.\n"
            f"Installed PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}\n"
            "From the repository root, install the CUDA dependencies using:\n"
            r"  .\.venv\Scripts\python.exe -m pip install -r CUDA_ENABLED\requirements-gpu.txt"
        )
    dev = torch.device("cuda:0")
    print(f"Training device: {torch.cuda.get_device_name(dev)} "
          f"(CUDA {torch.version.cuda}, PyTorch {torch.__version__})", flush=True)
    return dev


if __name__ == "__main__":
    dev = training_device()
    cfg = LinkConfig(px_mm=0.04, side_hw=(192, 304), top_hw=(208, 304)) if QUICK else LinkConfig()
    tr = DataLoader(cache(PairedLinks(N_TRAIN, seed=0, view=VIEW, cfg=cfg, defect_rate=TRAIN_DEFECT_RATE),
                          "train"), batch_size=BATCH, shuffle=True, pin_memory=True)
    va = DataLoader(cache(PairedLinks(N_VAL, seed=1000, view=VIEW, cfg=cfg), "validation"),
                    batch_size=BATCH, pin_memory=True)

    model = (SideNet() if VIEW == "side" else TopNet()).to(dev)
    base = dict(zip(model.targets, baseline(N_VAL, 1000, VIEW, cfg)))
    print("predict-zero baseline:", {k: round(float(v), 3) for k, v in base.items()}, flush=True)

    opt = torch.optim.AdamW(model.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = float("inf")
    for ep in range(EPOCHS):
        t = time.time()
        loss = train_epoch(model, tr, opt, dev)
        sched.step()
        mae = evaluate(model, va, dev)
        ratio = {k: mae[k] / base[k] for k in mae}
        mean_ratio = float(np.mean(list(ratio.values())))
        print(f"epoch {ep:2d}  loss {loss:6.3f}  {time.time() - t:4.0f}s  mean ratio {mean_ratio:.2f}  | " +
              "  ".join(f"{k.replace('_mm', '').replace('_deg', '')} {mae[k]:.3f} ({ratio[k]:.2f}x)" for k in mae),
              flush=True)
        if mean_ratio < best:
            best = mean_ratio
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                       f"{VIEW}_branch.pt")
    print(f"best mean ratio {best:.2f}; weights saved to {VIEW}_branch.pt")