"""Run the complete grid once all paired feature caches have been built."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from download import cameras, DATA
from split import SPLITS, MAX_GAP, partition, site

RESULTS = Path("results")
RUNS = Path("runs")


def check_inputs():
    missing = []
    for c, n in cameras().items():
        cache = DATA / "features" / f"{c}.npz"
        z = DATA / "zips" / f"{c}.zip"
        if not z.exists() or z.stat().st_size != n or (c != "10917" and not cache.exists()):
            missing.append(c)
    return missing


def check_splits(rows):
    """Abort on any calendar buffer, site leakage or untimely label before fitting models."""
    if any(float(r["gap_min"]) > MAX_GAP.total_seconds() / 60 for r in rows):
        raise ValueError("A label lies outside the report gap")
    days = {part: set() for part in ("train", "val", "test")}
    for row, part in zip(rows, partition(rows, "seen")):
        if part in days:
            days[part].add(datetime.fromisoformat(row["utc"]).date().toordinal())
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if not days[a] or not days[b]:
            raise ValueError("An evaluation split is empty")
        if any(day + lag in days[b] for day in days[a] for lag in range(-2, 3)):
            raise ValueError("Calendar overlap")
    sites = [site(r["camera"]) for r in rows]
    tested = []
    for split in SPLITS[1:]:
        groups = {part: set() for part in ("train", "val", "test")}
        for s, part in zip(sites, partition(rows, split)):
            groups[part].add(s)
        if not all(groups.values()):
            raise ValueError(f"{split} has an empty partition")
        if groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"]:
            raise ValueError(f"Geographic overlap in {split}")
        tested += sorted(groups["test"])
    if sorted(tested) != sorted(set(sites)):
        raise ValueError("Each site must be tested in exactly one unseen fold")


def summarize(rows):
    """Export an auditable per-run table and the immutable test membership hash."""
    manifest = DATA / "splits.csv"
    signature = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (RESULTS / "manifest.sha256").write_text(f"{signature}  {manifest}\n")
    shutil.copyfile(DATA / "audit.json", RESULTS / "audit.json")
    y = np.array([float(r["temp_c"]) for r in rows])
    with (RESULTS / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "best_epoch", "at_cap", "val_mae", "val_macro", "test_mae", "test_macro"])
        for path in sorted(RUNS.glob("*.npz")):
            with np.load(path) as run:
                if json.loads(str(run["signature"]))["manifest"] != signature:
                    raise ValueError(f"Stale run: {path}")
                target = y[run["index"]]
                errors = abs(target - run["pred"])
                _, b = np.unique(np.floor(target), return_inverse=True)
                macro = (np.bincount(b, errors) / np.bincount(b)).mean()
                values = [run["val_mae"], run["val_macro"], errors.mean(), macro]
                writer.writerow([path.stem, int(run["best_epoch"]), int(run["at_cap"]),
                                 *[f"{x:.6f}" for x in values]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for extract.py --watch")
    args = parser.parse_args()
    while missing := check_inputs():
        if not args.wait:
            raise SystemExit(f"Missing camera inputs: {missing}")
        time.sleep(30)
    subprocess.run([sys.executable, "split.py"], check=True)
    with (DATA / "splits.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    check_splits(rows)
    subprocess.run([sys.executable, "train.py"], check=True)
    subprocess.run([sys.executable, "evaluate.py"], check=True)
    subprocess.run([sys.executable, "diagnostics.py"], check=True)
    summarize(rows)
    subprocess.run([sys.executable, "report_numbers.py"], check=True)
    print("Run grid complete.", flush=True)


if __name__ == "__main__":
    main()
