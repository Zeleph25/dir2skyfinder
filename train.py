"""Train paired temperature regression heads on cached image embeddings."""
import argparse
import copy
import csv
import hashlib
import json
import pickle
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dir_methods import FDS, bins_for, loss_weights
from split import SPLITS, default_seeds, partition


VIEWS = ("full", "sky", "ground")
METHODS = ("plain", "sqrt_inv", "lds", "fds", "both")
HIDDEN = 128


def load_view(rows, folder, view):
    """Align features by (camera, filename) even for interleaved manifest rows."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["camera"]].append(i)
    x = np.empty((len(rows), 512), dtype=np.float32)
    for camera, positions in groups.items():
        with np.load(folder / f"{camera}.npz") as data:
            names = data["name"].tolist()
            index = {name: i for i, name in enumerate(names)}
            if len(index) != len(names):
                raise ValueError(f"Duplicate file in camera {camera}")
            selected = [index[rows[i]["filename"]] for i in positions]
            x[positions] = data[view][selected]
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite {view} features")
    return torch.from_numpy(x)


class Predictor(nn.Module):
    """Predict °C from frozen 512-dimensional image embeddings."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(512))
        self.register_buffer("spread", torch.ones(512))
        self.register_buffer("target_mean", torch.tensor(0.))
        self.register_buffer("target_std", torch.tensor(1.))
        self.hidden = nn.Sequential(nn.Linear(512, HIDDEN), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(HIDDEN, 1))

    def encode(self, x):
        return self.hidden((x.float() - self.center) / self.spread)

    def forward(self, x, fds=None, bins=None):
        h = self.encode(x)
        if self.training and fds is not None:
            h = fds(h, bins)
        return self.head(h).flatten() * self.target_std + self.target_mean


def load_predictor(path):
    """Load a .pt model, including all normalizers. No labels needed."""
    model = Predictor()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.eval()


def fit(x, y, val_x, val_y, method, seed, args):
    torch.manual_seed(seed)
    model = Predictor()
    model.center = x.mean(0)
    model.spread = x.std(0, correction=0).clamp_min(1e-3)
    model.target_mean = y.mean()
    model.target_std = y.std(correction=0).clamp_min(1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    bins = bins_for(y)
    weights = loss_weights(bins, method)
    fds = FDS(bins, HIDDEN) if method in ("fds", "both") else None

    val_bins = bins_for(val_y)
    val_weights = val_bins.bincount()[val_bins].float().reciprocal()
    val_weights /= val_weights.sum()
    best, state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i in torch.randperm(len(y)).split(args.batch_size):
            pred = model(x.index_select(0, i), fds, bins[i])
            loss = ((pred - y[i]).abs() * weights[i]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = (model(val_x) - val_y).abs()
            macro = error.dot(val_weights).item()
            if not np.isfinite(macro):
                raise FloatingPointError("Non-finite validation MAE")
            # FDS first changes training in epoch 2. Selecting from epoch
            # args.min_epoch for every method keeps FDS runs from returning
            # a checkpoint that never used it.
            if epoch >= args.min_epoch:
                if macro < best:
                    best = macro
                    state = copy.deepcopy(model.state_dict())
                    metrics = dict(best_epoch=epoch, val_mae=error.mean().item(), val_macro=best)
                elif epoch - metrics["best_epoch"] >= args.patience:
                    break
            if fds is not None and epoch < args.epochs:
                fds.update(model.encode(x), bins, first=epoch == 1)
    model.load_state_dict(state)
    # A best epoch at the cap means the schedule was too short to judge the run.
    metrics["at_cap"] = metrics["best_epoch"] == args.epochs
    return model, metrics


def finished(path, signature, index):
    # A restarted job may find an interrupted or stale checkpoint pair.
    try:
        with np.load(path) as result:
            pred = result["pred"]
            if (result["signature"].item() != signature
                    or not np.array_equal(result["index"], index)
                    or pred.shape != index.shape or not np.isfinite(pred).all()):
                return False
        checkpoint = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        return checkpoint["signature"] == signature
    except (OSError, KeyError, ValueError, RuntimeError, EOFError,
            zipfile.BadZipFile, pickle.UnpicklingError):
        return False


def save(path, model, signature, **arrays):
    # Publish the predictions last so interrupted runs can be resumed.
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "signature": signature}, tmp)
    tmp.replace(path.with_suffix(".pt"))
    with tmp.open("wb") as f:
        np.savez(f, signature=signature, **arrays)
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--features", type=Path, default=Path("data/features"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="Override the default seeds (10 held-out weeks, 5 per unseen fold)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-epoch", type=int, default=2,
                        help="First epoch eligible for checkpoint selection")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.threads, args.patience, args.min_epoch) <= 0:
        parser.error("Epoch, batch, thread and patience values must be positive")
    if args.min_epoch > args.epochs:
        parser.error("--min-epoch cannot exceed --epochs")
    torch.set_num_threads(args.threads)
    args.runs.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    y = torch.tensor([float(row["temp_c"]) for row in rows])
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite target")
    code = Path(__file__).read_bytes() + Path(__file__).with_name("dir_methods.py").read_bytes()
    config = dict(epochs=args.epochs, batch_size=args.batch_size, patience=args.patience,
                  min_epoch=args.min_epoch,
                  code=hashlib.sha256(code).hexdigest(),
                  manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    for view in args.views:
        features = load_view(rows, args.features, view)
        config["features"] = hashlib.sha256(features.numpy()).hexdigest()
        for split in args.splits:
            subset = partition(rows, split)
            train, val, test = (np.flatnonzero(subset == s) for s in ("train", "val", "test"))
            if min(len(train), len(val), len(test)) == 0:
                raise ValueError(f"Empty partition for {split}")
            inputs = features[train], y[train], features[val], y[val]
            for seed in args.seeds or default_seeds(split):
                for method in args.methods:
                    path = args.runs / f"{split}_{view}_{method}_{seed}.npz"
                    signature = json.dumps(dict(config, run=path.stem), sort_keys=True)
                    if not args.overwrite and finished(path, signature, test):
                        print(f"{path.stem} already complete", flush=True)
                        continue
                    start = time.monotonic()
                    model, stats = fit(*inputs, method, seed, args)
                    with torch.no_grad():
                        pred = model(features[test]).numpy()
                    if not np.isfinite(pred).all():
                        raise FloatingPointError(f"Non-finite predictions in {path}")
                    save(path, model, signature, index=test, pred=pred, **stats)
                    cap = " AT CAP" if stats["at_cap"] else ""
                    print(f"{path.stem} epoch={stats['best_epoch']}{cap} "
                          f"val_macro={stats['val_macro']:.3f} "
                          f"val_mae={stats['val_mae']:.3f} "
                          f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
