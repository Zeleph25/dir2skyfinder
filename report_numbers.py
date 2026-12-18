"""Write every number the LaTeX report quotes to report/numbers.tex, from results/.

The report uses \\R{key} for each value, so no figure is typed by hand.
Keys:
  {split}.{view}.{method}.{metric}[_std]   summary.csv (errors in °C, 2 decimals)
  {split}.{count}                           summary.csv test counts
  d.{split}.{view}.{method}.{ref_view}.{ref_method}.{metric}  paired change
  ...{metric}.ci                            its 95% interval
  f.{view}.{method}.{fold}                  folds.csv MAE
  a.{total}                                 audit.json totals
  t.{group}.{column}                        timing.csv shares, in %
  c.{split}.{view}.{method}.{ref}.worse     cameras where the candidate's MAE is higher
  s.{split}.{part}                          partition sizes (unseen: mean over folds)
  x.{split}.{view}.{a}.{b}.{metric}         difference of seed-averaged scores, a minus b
  b.{split}.{view}.{method}.{cold|hot}      signed error in each tail
  e.{split}.{method}                        median selected epoch, full scene
  u.{split}.{bins|frames|folds}             test bins without training frames in their partition
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("results")
OUT = Path("report/numbers.tex")


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def num(x, digits=2):
    return f"{float(x):.{digits}f}".replace("-", "\\textminus{}")


def signed(x, digits=2):
    value = round(float(x), digits)
    sign = "+" if value > 0 else ("\\textminus{}" if value < 0 else "")
    return f"{sign}{abs(value):.{digits}f}"


def count(x):
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def collect():
    out = {}
    for r in read("summary.csv"):
        base = f"{r['split']}.{r['view']}.{r['method']}"
        for k, v in r.items():
            if k in ("split", "view", "method", "seeds"):
                continue
            if k.startswith("n_"):
                out[f"{r['split']}.{k}"] = count(v)
            elif v != "":
                out[f"{base}.{k}"] = num(v)
    for r in read("deltas.csv"):
        key = f"d.{r['split']}.{r['view']}.{r['method']}.{r['ref_view']}.{r['ref_method']}.{r['metric']}"
        out[key] = signed(r["delta"])
        out[key + ".ci"] = f"[{signed(r['ci_low'])}, {signed(r['ci_high'])}]"
    for r in read("folds.csv"):
        out[f"f.{r['view']}.{r['method']}.{r['fold']}"] = num(r["mae"])
    audit = json.loads((ROOT / "audit.json").read_text())
    for k, v in audit["totals"].items():
        out[f"a.{k}"] = count(v)
    out["a.max_gap_min"] = count(audit["max_gap_min"])
    out["a.sites"] = count(sum(len(v) for v in audit["folds"].values()))
    for r in read("timing.csv"):
        group = r["group"].split()[0]
        for k, v in r.items():
            if k.startswith("over_"):
                out[f"t.{group}.{k}"] = num(100 * float(v), 0)
            elif k == "labels":
                out[f"t.{group}.labels"] = count(v)
    # Partition sizes: held-out weeks directly, unseen folds as means over folds.
    for split in ("seen", "unseen"):
        parts = [v for k, v in audit["splits"].items() if k.startswith(split)]
        for part in ("train", "val", "test", "gap"):
            out[f"s.{split}.{part}"] = count(np.mean([p.get(part, 0) for p in parts]))
    # Differences of seed-averaged scores between any two rows of one split and view.
    summary = {(r["split"], r["view"], r["method"]): r for r in read("summary.csv")}
    for (split, view, a), ra in summary.items():
        for (split2, view2, b), rb in summary.items():
            if (split, view) == (split2, view2) and a != b:
                for metric in ("mae", "macro_mae", "macro_mae_10", "cold_mae", "hot_mae", "bias"):
                    if ra[metric] != "" and rb[metric] != "":
                        out[f"x.{split}.{view}.{a}.{b}.{metric}"] = signed(float(ra[metric]) - float(rb[metric]))
    for split in ("seen", "unseen"):
        out[f"x.{split}.full.plain.global_median.mae"] = signed(
            float(summary[split, "full", "plain"]["mae"]) - float(summary[split, "none", "global_median"]["mae"]))
        out[f"x.{split}.full.plain.global_median.mae.pct"] = num(
            100 * (1 - float(summary[split, "full", "plain"]["mae"])
                   / float(summary[split, "none", "global_median"]["mae"])), 0)
    # Signed error in the cold and hot tails, weighted by test frames.
    tails = defaultdict(lambda: [0.0, 0])
    for r in read("bins.csv"):
        b = int(r["bin"])
        tail = "cold" if b < 0 else ("hot" if b >= 30 else None)
        if tail:
            acc = tails[r["split"], r["view"], r["method"], tail]
            acc[0] += int(r["n_test"]) * float(r["bias"])
            acc[1] += int(r["n_test"])
    for (split, view, method, tail), (total, n) in tails.items():
        out[f"b.{split}.{view}.{method}.{tail}"] = signed(total / n)
    # Cameras where a candidate has a higher MAE than its reference.
    cams = defaultdict(dict)
    for r in read("cameras.csv"):
        cams[r["split"], r["view"], r["method"]][r["camera"]] = float(r["mae"])
    for (split, view, method), values in cams.items():
        for ref in ("plain", "sqrt_inv", "lds"):
            other = cams.get((split, view, ref))
            if other and ref != method:
                worse = sum(values[c] > other[c] for c in values)
                out[f"c.{split}.{view}.{method}.{ref}.worse"] = str(worse)
                out[f"c.{split}.{view}.{method}.{ref}.total"] = str(len(values))
    # Cameras and folds where the plain image model beats the constant training median.
    for split in ("seen", "unseen"):
        plain, median = cams.get((split, "full", "plain")), cams.get((split, "none", "global_median"))
        if plain and median:
            out[f"c.{split}.plain.beats_median"] = str(sum(plain[c] < median[c] for c in plain))
    folds = defaultdict(dict)
    for r in read("folds.csv"):
        if r["view"] in ("full", "none"):
            folds[r["fold"]][r["method"]] = float(r["mae"])
    out["f.plain_beats_median"] = str(sum(v["plain"] < v["global_median"] for v in folds.values()))
    out["f.n"] = str(len(folds))
    out["f.meta_best"] = str(sum(v["metadata_model"] == min(v.values()) for v in folds.values()))
    out["f.season_beats_images"] = str(sum(v["season_median"] < min(v["plain"], v["both"])
                                           for v in folds.values()))
    out["f.both_beats_plain"] = str(sum(v["both"] < v["plain"] for v in folds.values()))
    # Every retained frame is tested once in the unseen folds, so these cover the whole set.
    u = summary["unseen", "full", "plain"]
    for tail in ("cold", "hot"):
        out[f"a.{tail}_pct"] = num(100 * int(u[f"n_{tail}"]) / int(u["n_test"]), 1)
    out["a.kept_pct"] = num(100 * audit["totals"]["timely"] / audit["totals"]["matched"], 0)
    out["a.relabelled_pct"] = num(100 * audit["totals"]["relabelled"] / audit["totals"]["timely"], 0)
    # Test bins that no training frame of the same partition covers.
    gaps = read("support.csv")
    unseen = [r for r in gaps if r["split"].startswith("unseen")]
    out["u.seen.bins"] = str(sum(int(r["bins_without_training"]) for r in gaps if r["split"] == "seen"))
    out["u.unseen.bins"] = str(sum(int(r["bins_without_training"]) for r in unseen))
    out["u.unseen.frames"] = count(sum(int(r["frames"]) for r in unseen))
    out["u.unseen.folds"] = str(sum(int(r["bins_without_training"]) > 0 for r in unseen))
    # Selected epochs: median and how many runs stopped at the cap.
    runs = read("runs.csv")
    out["runs.n"] = count(len(runs))
    out["runs.at_cap"] = str(sum(int(r["at_cap"]) for r in runs))
    for split in ("seen", "unseen"):
        for method in ("plain", "sqrt_inv", "lds", "fds", "both"):
            epochs = [int(r["best_epoch"]) for r in runs
                      if r["run"].startswith(split) and f"_full_{method}_" in r["run"]]
            if epochs:
                out[f"e.{split}.{method}"] = num(np.median(epochs), 0)
    return out


def main():
    lines = ["% Generated by report_numbers.py from results/. Do not edit by hand."]
    for key, value in sorted(collect().items()):
        lines.append(f"\\expandafter\\def\\csname R@{key}\\endcsname{{{value}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines) - 1} values to {OUT}")


if __name__ == "__main__":
    main()
