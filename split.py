"""Join SkyFinder frames to timely station reports and build two independent evaluations."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from download import cameras


# A site is a group of cameras within 15 km of each other or sharing one weather
# station (3396 and 4679 both report ETHN, 47 km apart). Sites are held out whole.
NEIGHBORS = {"5021": "5020", "3837": "3395", "8733": "7371", "4679": "3396"}
# Filenames record the capture time in UTC, except camera 9730, whose clock runs
# at UTC-5. diagnostics.py re-derives these offsets from when each sky is bright.
CLOCK_OFFSET_H = {"9730": -5}
# A frame takes the temperature of the nearest station report within this gap.
# Station temperature changes by about 1 °C on average over 60 to 90 minutes.
MAX_GAP = timedelta(minutes=90)
# Reject metadata rows whose temperature disagrees with the raw report.
MAX_DISAGREEMENT = 2.0
# Unseen-site evaluation rotates whole sites through FOLDS test folds.
FOLDS = 6
SPLITS = ("seen",) + tuple(f"unseen{f}" for f in range(FOLDS))
# Ten paired seeds for held-out weeks. Each unseen fold uses five, so every
# frame of every site still has five independent predictions.
SEEDS = {"seen": tuple(range(10)), "unseen": tuple(range(5))}
METAR_TIME = re.compile(r"\b(\d{2})(\d{2})(\d{2})Z\b")
METAR_TEMP = re.compile(r"\s(M?\d\d)/(M?\d\d)?(?=\s|$)")


def default_seeds(split):
    return SEEDS["seen" if split == "seen" else "unseen"]


def site(camera):
    return NEIGHBORS.get(camera, camera)


def capture_time(camera, filename):
    """UTC capture time from a YYYYMMDD_HHMMSS filename."""
    local = datetime.strptime(filename[:15], "%Y%m%d_%H%M%S")
    return local - timedelta(hours=CLOCK_OFFSET_H.get(camera, 0))


def _nearest_day(day, hour, minute, near):
    """Reports give only the day of month. Choose the month that is closest to `near`."""
    best = None
    for shift in (-1, 0, 1):
        month = near.month + shift
        year = near.year + (month - 1) // 12
        month = (month - 1) % 12 + 1
        try:
            t = datetime(year, month, day, hour, minute)
        except ValueError:
            continue
        if best is None or abs(t - near) < abs(best - near):
            best = t
    return best


def parse_report(text, near):
    """Observation time (UTC) and reported temperature from a METAR, SPECI or SYNOP report."""
    if text.startswith(("METAR ", "SPECI ")):
        when = METAR_TIME.search(text)
        if not when:
            return None, None
        temp = METAR_TEMP.search(text)
        value = float(temp[1].replace("M", "-")) if temp else None
        return _nearest_day(*map(int, when.groups()), near), value
    groups = text.split()
    if text.startswith("AAXX ") and len(groups) > 5 and re.fullmatch(r"\d{4}[0-4/]", groups[1]):
        value = None
        for g in groups[5:]:  # Section 1 after the cloud and wind group Nddff.
            if g == "333":
                break
            if re.fullmatch(r"1[01]\d{3}", g):
                value = (-1 if g[1] == "1" else 1) * int(g[2:]) / 10
                break
        return _nearest_day(int(groups[1][:2]), int(groups[1][2:4]), 0, near), value
    return None, None


def read_reports(path, audit, stats):
    """Collect each camera's station reports and the frames the release labels."""
    reports = defaultdict(dict)
    labelled, place = {}, {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            audit["metadata"] += 1
            camera, filename = row["CamId"], row["Filename"]
            if camera not in stats:
                audit["unlisted"] += 1
                continue
            stats[camera]["metadata"] += 1
            place.setdefault(camera, (float(row["Latitude"]), float(row["Longitude"])))
            temp = float(row["TempM"] or "nan")
            if not math.isfinite(temp) or temp == -9999:
                audit["missing_temperature"] += 1
                continue
            shot = capture_time(camera, filename)
            observed, reported = parse_report(row["Metar"], shot)
            if observed is None:
                audit["unparsed_report"] += 1
                continue
            if reported is None:
                audit["unchecked_temperature"] += 1
            else:
                audit["checked_reports"] += 1
                if abs(temp - reported) > MAX_DISAGREEMENT:
                    audit["inconsistent_temperature"] += 1
                    continue
            if (camera, filename) in labelled:
                raise ValueError(f"Duplicate metadata key {(camera, filename)}")
            labelled[camera, filename] = temp
            stats[camera]["eligible"] += 1
            if reports[camera].setdefault(observed, temp) != temp:
                reports[camera][observed] = None  # Conflicting values for one report.
    pools = {}
    for camera, found in reports.items():
        audit["conflicting_reports"] += sum(v is None for v in found.values())
        times = sorted(t for t, v in found.items() if v is not None)
        pools[camera] = (np.array(times, dtype="datetime64[s]"), [found[t] for t in times])
    return labelled, pools, place


def nearest(pool, shot):
    """Nearest report to a capture time: (absolute gap, temperature)."""
    times, temps = pool
    t = np.datetime64(shot, "s")
    i = int(np.searchsorted(times, t))
    j = min((k for k in (i - 1, i) if 0 <= k < len(times)), key=lambda k: abs(times[k] - t))
    return abs(times[j] - t).item(), temps[j]


def seen_split(day):
    """Use the same calendar across all cameras, including nearby pairs."""
    block, offset = divmod((day - date(2011, 1, 1)).days, 28)
    if offset < 7:
        return "val" if block % 2 == 0 else "test"
    if offset < 9 or offset >= 26:  # Two full days on either side of held-out weeks.
        return "gap"
    return "train"


def assign_folds(rows):
    """Spread sites over folds with similar frame counts, largest sites first."""
    count = Counter(site(r["camera"]) for r in rows)
    load, fold = [0] * FOLDS, {}
    for s, n in sorted(count.items(), key=lambda kv: (-kv[1], int(kv[0]))):
        f = min(range(FOLDS), key=lambda i: (load[i], i))
        fold[s] = f
        load[f] += n
    return fold


def partition(rows, split):
    """Train, val, test or gap for each manifest row under one evaluation."""
    if split == "seen":
        return np.array([r["seen"] for r in rows])
    f = int(split.removeprefix("unseen"))
    folds = np.array([int(r["fold"]) for r in rows])
    out = np.full(len(rows), "train", dtype=object)
    out[folds == (f + 1) % FOLDS] = "val"
    out[folds == f] = "test"
    return out.astype(str)


def build(data):
    stats = {c: dict(metadata=0, eligible=0, encoded=0, matched=0, timely=0, retained=0)
             for c in cameras()}
    audit = Counter()
    labelled, pools, place = read_reports(data / "complete_table_with_mcr.csv", audit, stats)
    audit["eligible"] = len(labelled)
    matches, gaps = [], []
    for camera, counts in stats.items():
        path = data / "features" / f"{camera}.npz"
        if not path.exists():
            continue
        with np.load(path) as features:
            names, hashes = features["name"].tolist(), features["hash"].tolist()
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate filename in camera {camera}")
        counts["encoded"] = len(names)
        for name, digest in zip(names, hashes, strict=True):
            release = labelled.get((camera, name))
            if release is None:
                continue
            counts["matched"] += 1
            shot = capture_time(camera, name)
            gap, temp = nearest(pools[camera], shot)
            gaps.append(gap.total_seconds() / 60)
            if gap > MAX_GAP:
                audit["no_timely_report"] += 1
                continue
            counts["timely"] += 1
            audit["relabelled"] += temp != release
            matches.append((camera, name, temp, digest, shot, gap, release))

    # Repeated frames can be frozen feeds with contradictory temperatures.
    # Drop every copy globally, even if the duplicates have different filenames.
    copies = Counter(m[3] for m in matches)
    audit["matched"] = sum(s["matched"] for s in stats.values())
    audit["missing_features"] = len(labelled) - audit["matched"]
    audit["timely"] = len(matches)
    audit["duplicate_groups"] = sum(n > 1 for n in copies.values())
    rows = []
    for camera, name, temp, digest, shot, gap, release in sorted(matches):
        if copies[digest] > 1:
            continue
        lat, lon = place[camera]
        rows.append(dict(camera=camera, filename=name, temp_c=temp, utc=shot.isoformat(),
                         gap_min=round(gap.total_seconds() / 60, 1), release_temp_c=release,
                         latitude=lat, longitude=lon, seen=seen_split(shot.date())))
        stats[camera]["retained"] += 1

    if not rows:
        raise ValueError("No matched frames. Check the metadata and feature caches.")
    audit["duplicate_frames"] = len(matches) - len(rows)
    audit["retained"] = len(rows)
    train_cameras = {r["camera"] for r in rows if r["seen"] == "train"}
    for r in rows:
        if r["camera"] not in train_cameras:
            r["seen"] = "gap"  # Never evaluate a new camera as familiar.
    folds = assign_folds(rows)
    for r in rows:
        r["fold"] = folds[site(r["camera"])]
    summary = {
        "totals": dict(audit),
        "max_gap_min": MAX_GAP.total_seconds() / 60,
        "matched_gap_quantiles_min": dict(zip(
            ("50%", "75%", "90%", "99%"),
            np.round(np.quantile(gaps, [.5, .75, .9, .99]), 1).tolist())) if gaps else {},
        "cameras": stats,
        "missing_caches": [c for c, s in stats.items() if not s["encoded"]],
        "folds": {str(f): sorted((s for s, g in folds.items() if g == f), key=int)
                  for f in range(FOLDS)},
        "splits": {key: dict(Counter(partition(rows, key))) for key in SPLITS},
    }
    return rows, summary


FIELDS = ["camera", "filename", "temp_c", "utc", "gap_min", "release_temp_c",
          "latitude", "longitude", "seen", "fold"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data
    rows, summary = build(data)
    with (data / "splits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (data / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key in ("totals", "missing_caches", "folds"):
        print(key, summary[key])


if __name__ == "__main__":
    main()
