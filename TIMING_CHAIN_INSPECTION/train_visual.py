"""Train the crop classifier from reviewed real-image arrays, split by lot/group.

NPZ fields: crops float32 [N,1,128,128] in 0..1; contexts float32
[N,5] one-hot; labels float32 [N,5] multi-label 0/1; groups [N] lot IDs.
No sample images or labels are bundled with this prototype.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from labels import CONTEXTS, DEFECTS
from visual_model import MicroGaugeVisual


def load_arrays(path: Path):
    with np.load(path, allow_pickle=False) as data:
        crops = np.asarray(data["crops"], dtype=np.float32)
        contexts = np.asarray(data["contexts"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.float32)
        groups = np.asarray(data["groups"]).astype(str)
    n = len(crops)
    if (crops.shape != (n, 1, 128, 128)
            or contexts.shape != (n, len(CONTEXTS))
            or labels.shape != (n, len(DEFECTS))
            or groups.shape != (n,)):
        raise ValueError("Expected crops [N,1,128,128], contexts [N,5], labels [N,5], groups [N]")
    if n < 2 or len(np.unique(groups)) < 2:
        raise ValueError("At least two production groups/lots are required")
    if not all(np.isfinite(a).all() for a in (crops, contexts, labels)):
        raise ValueError("Training arrays contain NaN or infinity")
    if not ((0 <= crops).all() and (crops <= 1).all()
            and np.isin(labels, [0, 1]).all()
            and np.isin(contexts, [0, 1]).all()
            and (contexts.sum(axis=1) == 1).all()):
        raise ValueError("Crops must be 0..1; labels binary; contexts one-hot")
    return crops, contexts, labels, groups


def split_by_group(groups: np.ndarray, seed: int = 17):
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_val = max(1, int(round(0.2 * len(unique))))
    validation = np.isin(groups, unique[:n_val])
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Reviewed crop dataset NPZ")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    crops, contexts, labels, groups = load_arrays(args.data)
    train_ids, val_ids = split_by_group(groups)
    tensors = [torch.from_numpy(x) for x in (crops, contexts, labels)]
    make_loader = lambda ids, shuffle: DataLoader(
        TensorDataset(*(t[ids] for t in tensors)), batch_size=args.batch_size, shuffle=shuffle)
    train_loader, val_loader = make_loader(train_ids, True), make_loader(val_ids, False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MicroGaugeVisual().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for image, context, target in train_loader:
            image, context, target = (x.to(device) for x in (image, context, target))
            loss = loss_fn(model(image, context), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for image, context, target in val_loader:
                image, context, target = (x.to(device) for x in (image, context, target))
                total += loss_fn(model(image, context), target).item() * len(image)
                count += len(image)
        val_loss = total / count
        print(f"epoch {epoch + 1}: validation BCE {val_loss:.5f}", flush=True)
        if val_loss < best:
            best = val_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "defects": DEFECTS, "contexts": CONTEXTS,
                        "training_groups": sorted(str(g) for g in set(groups[train_ids])),
                        "validation_groups": sorted(str(g) for g in set(groups[val_ids])),
                        "validation_bce": float(best)}, args.output)
    print(json.dumps({"checkpoint": str(args.output), "validation_bce": best,
                      "training_groups": sorted(set(groups[train_ids])),
                      "validation_groups": sorted(set(groups[val_ids]))}))


if __name__ == "__main__":
    main()
