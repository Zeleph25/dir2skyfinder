"""Checks of the label timing and example predictions. No model selection."""
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from download import cameras
from evaluate import load_prediction
from split import CLOCK_OFFSET_H, SPLITS, capture_time, default_seeds, parse_report, partition

RESULTS = Path("results")
DATA = Path("data")
EXAMPLES = ("20120203_063953.jpg", "20120331_124032.jpg",
            "20120608_083953.jpg", "20120820_124037.jpg")


def write(name, records):
    with (RESULTS / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def solar_elevation(t, lat, lon):
    """Approximate solar elevation in degrees for UTC datetimes."""
    day = np.array([x.timetuple().tm_yday for x in t])
    hour = np.array([x.hour + x.minute / 60 for x in t])
    g = 2 * np.pi * (day - 1 + hour / 24) / 365
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g)
           + .000907 * np.sin(2 * g))
    eq = 229.18 * (7.5e-5 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g)
                   - .040849 * np.sin(2 * g))
    angle = np.radians((hour * 60 + eq + 4 * lon) / 4 - 180)
    lat = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(angle)))


def read_metadata():
    listed = set(cameras())
    with (DATA / "complete_table_with_mcr.csv").open(newline="") as f:
        return [r for r in csv.DictReader(f) if r["CamId"] in listed]


def clock_check(meta):
    """Which clock offset makes each camera's dark frames fall at night?

    Uses the release's image-derived night score (daylight score where night
    is constant) and the solar elevation at the filename time shifted by each
    whole-hour offset. split.py applies the offsets recorded in CLOCK_OFFSET_H.
    """
    out = []
    for cam in sorted({r["CamId"] for r in meta}, key=int):
        rows = [r for r in meta if r["CamId"] == cam]
        lat, lon = float(rows[0]["Latitude"]), float(rows[0]["Longitude"])
        shot = [datetime.strptime(r["Filename"][:15], "%Y%m%d_%H%M%S") for r in rows]
        night = np.array([float(r["night"] or "nan") for r in rows])
        score, sign, name = night, -1, "night"
        if np.nanstd(night) == 0:
            score, sign, name = np.array([float(r["daylight"] or "nan") for r in rows]), 1, "daylight"
        ok = np.isfinite(score)
        corr = {}
        for hours in range(-12, 13):
            up = solar_elevation([t - timedelta(hours=hours) for t in shot], lat, lon) > 0
            corr[hours] = sign * np.corrcoef(score[ok], up[ok])[0, 1]
        best = max(corr, key=corr.get)
        out.append(dict(camera=cam, score=name, corr_utc=round(corr[0], 3), best_offset_h=best,
                        corr_best=round(corr[best], 3), applied_offset_h=CLOCK_OFFSET_H.get(cam, 0)))
    write("clock.csv", out)


def timing(meta):
    """How far each release label's own report lies from the capture time."""
    gaps, west = [], []
    for r in meta:
        temp = float(r["TempM"] or "nan")
        if not math.isfinite(temp) or temp == -9999:
            continue
        shot = capture_time(r["CamId"], r["Filename"])
        observed, _ = parse_report(r["Metar"], shot)
        if observed is None:
            continue
        gaps.append(abs((observed - shot).total_seconds()) / 3600)
        west.append(float(r["Longitude"]) < -60)
    gaps, west = np.array(gaps), np.array(west)
    out = []
    for name, keep in (("all", np.ones_like(west)), ("west of 60W", west), ("east of 60W", ~west)):
        g = gaps[keep]
        out.append(dict(group=name, labels=len(g), **{f"over_{h}h": round((g > h).mean(), 4)
                                                      for h in (1, 1.5, 3, 12)}))
    write("timing.csv", out)


def support(rows):
    """Test frames whose 1 °C bin has no training frame in their partition."""
    degrees = np.floor([float(r["temp_c"]) for r in rows]).astype(int)
    out = []
    for split in SPLITS:
        part = partition(rows, split)
        missing = sorted(set(degrees[part == "test"]) - set(degrees[part == "train"]))
        frames = int(np.isin(degrees[part == "test"], missing).sum())
        out.append(dict(split=split, bins_without_training=len(missing), frames=frames,
                        bins=" ".join(map(str, missing))))
    write("support.csv", out)


def examples(rows):
    """Mean predictions for four frames of unseen camera 7211 (illustrated report only)."""
    fold = next(int(r["fold"]) for r in rows if r["camera"] == "7211")
    part = f"unseen{fold}"
    idx = np.flatnonzero(partition(rows, part) == "test")
    out = []
    for method in ("plain", "both"):
        preds = np.stack([load_prediction(Path(f"runs/{part}_full_{method}_{s}.npz"), idx)
                          for s in default_seeds(part)])
        for i, j in enumerate(idx):
            r = rows[j]
            if r["camera"] == "7211" and r["filename"] in EXAMPLES:
                out.append(dict(camera=r["camera"], filename=r["filename"], method=method,
                                label=float(r["temp_c"]), mean_prediction=round(preds[:, i].mean(), 4)))
    write("examples.csv", out)


def main():
    with (DATA / "splits.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    meta = read_metadata()
    clock_check(meta)
    timing(meta)
    support(rows)
    examples(rows)


if __name__ == "__main__":
    main()
