"""Evaluate aligned test predictions. All errors and differences are in °C.

Held-out weeks ("seen") use one calendar partition. Unseen sites ("unseen")
pool the six site folds, so every frame of every site is predicted once by a
model that never saw its site.

Summary values average metrics over seeds, with sample SD. Bias is prediction
minus target. Macro MAE gives each occupied 1 °C test bin the same weight;
macro MAE (10+) keeps only bins with at least ten test frames. Bins are
half-open intervals [b, b + 1), including below zero.

Paired deltas are candidate minus reference (negative favors the candidate).
Each bootstrap draw resamples whole test sites and, independently, seeds, both
with replacement, using the same sites and seeds for both methods. Intervals
therefore include retraining noise as well as site variation. Macro MAE uses
the bins present in that draw. Three comparisons are primary; the rest are
exploratory and their intervals are not adjusted for multiplicity.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from split import FOLDS, default_seeds, partition, site


SPLITS = ("seen", "unseen")
VIEWS = ("full", "sky", "ground")
METHODS = ("plain", "sqrt_inv", "lds", "fds", "both")
# (candidate, reference, primary). Primary comparisons were fixed before the runs.
PAIRS = [
    (("full", "both"), ("full", "plain"), True),
    (("full", "lds"), ("full", "sqrt_inv"), True),
    (("full", "both"), ("full", "lds"), True),
    (("full", "sqrt_inv"), ("full", "plain"), False),
    (("full", "lds"), ("full", "plain"), False),
    (("full", "fds"), ("full", "plain"), False),
    (("sky", "plain"), ("full", "plain"), False),
    (("ground", "plain"), ("full", "plain"), False),
    (("sky", "both"), ("full", "both"), False),
    (("ground", "both"), ("full", "both"), False),
]
MIN_BIN = 10


def load_prediction(path, index):
    with np.load(path) as run:
        pred = run["pred"]
        if not np.array_equal(index, run["index"]):
            raise ValueError(f"Test row mismatch in {path}")
        if pred.shape != index.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions in {path}")
        return pred


def score(errors, target, bins):
    """Compute metrics for each seed before averaging. Never ensemble predictions."""
    absolute = np.abs(errors)
    sizes = np.bincount(bins)
    supported = sizes[bins] >= MIN_BIN
    by_bin = np.array([np.bincount(bins, e) / sizes for e in absolute])
    stats = {
        "mae": absolute.mean(axis=1),
        "macro_mae": by_bin.mean(axis=1),
        "macro_mae_10": by_bin[:, sizes >= MIN_BIN].mean(axis=1) if supported.any() else None,
    }
    for label, mask in (("cold_mae", target < 0), ("hot_mae", target >= 30)):
        stats[label] = absolute[:, mask].mean(axis=1) if mask.any() else None
    stats["rmse"] = np.sqrt((errors ** 2).mean(axis=1))
    stats["bias"] = errors.mean(axis=1)
    result = {}
    for name, values in stats.items():
        result[name] = values.mean() if values is not None else ""
        result[name + "_std"] = values.std(ddof=1) if values is not None and len(values) > 1 else ""
    return result


def paired_deltas(diff, clusters, bins, draws, labels=None):
    """Bootstrap seed-by-frame error differences over sites and seeds.

    diff has shape (seeds, frames): |error of candidate| - |error of reference|.
    """
    diff = np.atleast_2d(diff)
    ns = diff.shape[0]
    nc, nb = clusters.max() + 1, bins.max() + 1
    groups = clusters * nb + bins
    counts = np.bincount(groups, minlength=nc * nb).reshape(nc, nb).astype(float)
    totals = np.stack([np.bincount(groups, weights=d, minlength=nc * nb) for d in diff])
    totals = totals.reshape(ns, nc, nb)
    # Row zero is the observed test set. Reuse the same draws for every pair.
    rng = np.random.default_rng(42)
    site_w = np.vstack([np.ones(nc), rng.multinomial(nc, np.full(nc, 1 / nc), size=draws)])
    seed_w = np.vstack([np.ones(ns), rng.multinomial(ns, np.full(ns, 1 / ns), size=draws)]) / ns
    n = site_w @ counts
    s = np.einsum("ds,dc,scb->db", seed_w, site_w, totals, optimize=True)
    by_bin = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
    metrics = {
        "mae": s.sum(axis=1) / n.sum(axis=1),
        "macro_mae": by_bin.sum(axis=1) / (n > 0).sum(axis=1),
    }
    if labels is None:
        labels = np.arange(nb)
    for label, keep in (("cold_mae", labels < 0), ("hot_mae", labels >= 30)):
        if keep.any():
            den = n[:, keep].sum(axis=1)
            ok = den > 0
            if ok[0] and ok.sum() > 1:
                metrics[label] = np.where(ok, s[:, keep].sum(axis=1) / np.where(ok, den, 1), np.nan)
    for metric, values in metrics.items():
        rest = values[1:][np.isfinite(values[1:])]
        lo, hi = np.percentile(rest, [2.5, 97.5])
        yield dict(metric=metric, delta=values[0], ci_low=lo, ci_high=hi, draws=len(rest))


def time_features(utc, longitude):
    """Day of year and local solar hour, both as angles."""
    day = np.array([t.timetuple().tm_yday for t in utc]) / 365.25
    hour = (np.array([t.hour + t.minute / 60 for t in utc]) + longitude / 15) % 24 / 24
    return day, hour


def metadata_model(features, train, test, target, categorical=None):
    """A reference that uses no pixels: fixed settings, never tuned."""
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.06,
                                          categorical_features=categorical, random_state=0)
    return model.fit(features[train], target[train]).predict(features[test])


def lookup_median(keys, train, test, target):
    """Median of training labels sharing all keys, backing off one key at a time."""
    pred = np.full(test.sum(), np.median(target[train]))
    for depth in range(1, len(keys) + 1):
        table = {}
        cols = list(zip(*[k[train] for k in keys[:depth]]))
        for key, value in zip(cols, target[train]):
            table.setdefault(key, []).append(value)
        medians = {k: np.median(v) for k, v in table.items() if len(v) >= 3}
        found = [medians.get(k) for k in zip(*[k[test] for k in keys[:depth]])]
        pred = np.array([p if f is None else f for p, f in zip(pred, found)])
    return pred


def baselines(split, rows, temp, camera, lat, lon, utc):
    """Predictions that use no image, for the frames tested in each partition."""
    out = {}
    day, hour = time_features(utc, lon)
    month = np.array([t.month for t in utc])
    for part in ([split] if split == "seen" else [f"unseen{f}" for f in range(FOLDS)]):
        assignment = partition(rows, part)
        train, test = assignment == "train", assignment == "test"
        pieces = {"global_median": np.full(test.sum(), np.median(temp[train]))}
        if split == "seen":
            pieces["camera_median"] = lookup_median([camera], train, test, temp)
            pieces["camera_month_median"] = lookup_median([camera, month], train, test, temp)
            codes = np.unique(camera, return_inverse=True)[1]
            x = np.c_[codes, np.sin(2 * np.pi * day), np.cos(2 * np.pi * day),
                      np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)]
            pieces["metadata_model"] = metadata_model(x, train, test, temp, [0])
        else:
            # Shift southern-hemisphere seasons by six months.
            south = lat < 0
            season = np.where(south, (month + 5) % 12 + 1, month)
            pieces["season_median"] = lookup_median([season], train, test, temp)
            angle = 2 * np.pi * (day + 0.5 * south)
            x = np.c_[np.abs(lat), np.sin(angle), np.cos(angle),
                      np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)]
            pieces["metadata_model"] = metadata_model(x, train, test, temp)
        for name, values in pieces.items():
            out.setdefault(name, np.empty(len(rows)))[test] = values
    return out


def test_index(rows, split):
    """Rows scored for a split, and the run partitions that predict them."""
    if split == "seen":
        return np.flatnonzero(partition(rows, "seen") == "test"), ["seen"]
    parts = [f"unseen{f}" for f in range(FOLDS)]
    index = np.sort(np.concatenate([np.flatnonzero(partition(rows, p) == "test") for p in parts]))
    if len(index) != len(rows):
        raise ValueError("Every frame must be tested in exactly one unseen fold")
    return index, parts


def load_split(args, rows, split, view, method, index, parts):
    """Seed-by-frame predictions over the scored rows."""
    seeds = args.seeds or default_seeds(split)
    pred = np.empty((len(seeds), len(rows)))
    for part in parts:
        rows_in = np.flatnonzero(partition(rows, part) == "test")
        for i, seed in enumerate(seeds):
            path = args.runs / f"{part}_{view}_{method}_{seed}.npz"
            pred[i, rows_in] = load_prediction(path, rows_in)
    return pred[:, index]


def evaluate_split(args, rows, split, temp, camera, lat, lon, utc, tables):
    index, parts = test_index(rows, split)
    target = temp[index]
    degrees = np.floor(temp).astype(int)
    labels, bins = np.unique(degrees[index], return_inverse=True)
    ids, cameras = np.unique(camera[index], return_inverse=True)
    sites = np.array([site(c) for c in camera])
    _, clusters = np.unique(sites[index], return_inverse=True)
    if split == "seen":
        train = partition(rows, "seen") == "train"
        if not set(ids) <= set(camera[train]):
            raise ValueError("Seen split has a camera without training labels")
        n_train = train.sum()
    else:
        for part in parts:
            assignment = partition(rows, part)
            if set(sites[assignment == "test"]) & set(sites[assignment != "test"]):
                raise ValueError(f"{part} shares a site between test and training")
        train = np.zeros(len(rows), bool)
        n_train = round(np.mean([(partition(rows, p) == "train").sum() for p in parts]))
    counts = dict(n_train=n_train, n_test=len(index), n_cameras=len(ids), n_sites=clusters.max() + 1,
                  n_bins=len(labels), n_bins_10=(np.bincount(bins) >= MIN_BIN).sum(),
                  n_cold=(target < 0).sum(), n_hot=(target >= 30).sum())
    groups = [("bin", degrees, labels, bins), ("camera", camera, ids, cameras)]
    absolute = {}

    def record(view, method, predictions):
        key = dict(split=split, view=view, method=method)
        errors = predictions - target
        tables["summary"].append(dict(**key, seeds=len(errors), **counts, **score(errors, target, bins)))
        mae = np.abs(errors).mean(axis=0)
        bias = errors.mean(axis=0)
        absolute[view, method] = np.abs(errors)
        for kind, values, names, codes in groups:
            n_train_by = Counter(values[train])
            n_test = np.bincount(codes)
            mean_abs = np.bincount(codes, mae) / n_test
            mean_bias = np.bincount(codes, bias) / n_test
            for i, name in enumerate(names):
                tables[kind + "s"].append({
                    **key, kind: name, "n_train": n_train_by[name] if split == "seen" else "",
                    "n_test": n_test[i], "mae": mean_abs[i], "bias": mean_bias[i],
                })
        if split == "unseen":
            fold = np.array([int(r["fold"]) for r in rows])[index]
            for f in range(FOLDS):
                keep = fold == f
                e = np.abs(errors[:, keep])
                tables["folds"].append(dict(**key, fold=f, n_test=keep.sum(),
                                            n_sites=len(set(sites[index][keep])),
                                            mae=e.mean(), mae_std=e.mean(axis=1).std(ddof=1)
                                            if len(e) > 1 else ""))

    for name, values in baselines(split, rows, temp, camera, lat, lon, utc).items():
        record("none", name, values[index][None, :])

    for view in args.views:
        for method in args.methods:
            record(view, method, load_split(args, rows, split, view, method, index, parts))

    for candidate, ref, primary in PAIRS:
        if candidate in absolute and ref in absolute:
            diff = absolute[candidate] - absolute[ref]
            for row in paired_deltas(diff, clusters, bins, args.draws, labels):
                tables["deltas"].append(dict(split=split, view=candidate[0], method=candidate[1],
                                             ref_view=ref[0], ref_method=ref[1],
                                             primary=primary, **row))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the default seeds")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.draws < 1 or (args.seeds and len(set(args.seeds)) != len(args.seeds)):
        parser.error("Need positive bootstrap draws and distinct seeds")
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    temp = np.array([float(r["temp_c"]) for r in rows])
    camera = np.array([r["camera"] for r in rows])
    lat = np.array([float(r["latitude"]) for r in rows])
    lon = np.array([float(r["longitude"]) for r in rows])
    utc = [datetime.fromisoformat(r["utc"]) for r in rows]
    if not np.isfinite(temp).all():
        raise ValueError("Non-finite target")
    tables = {k: [] for k in ("summary", "bins", "cameras", "deltas", "folds")}
    for split in args.splits:
        evaluate_split(args, rows, split, temp, camera, lat, lon, utc, tables)
    args.output.mkdir(parents=True, exist_ok=True)
    empty = ["split", "view", "method", "ref_view", "ref_method", "primary", "metric",
             "delta", "ci_low", "ci_high", "draws"]
    for name, records in tables.items():
        if not records and name != "deltas":
            continue
        with (args.output / (name + ".csv")).open("w", newline="") as f:
            columns = list(records[0]) if records else empty
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for r in records:
                writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in r.items()})


if __name__ == "__main__":
    main()
