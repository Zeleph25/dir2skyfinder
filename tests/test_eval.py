import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import load_prediction, main, paired_deltas, score
from split import FOLDS


class EvaluationTests(unittest.TestCase):
    def test_metrics_use_seeds_not_ensemble(self):
        t = np.array([-0.1, -0.5, 30.0])
        errors = np.array([[1., 1., 4.], [-1., -1., -4.]])
        result = score(errors, t, np.array([0, 0, 1]))
        self.assertAlmostEqual(result["mae"], 2.0)
        self.assertAlmostEqual(result["macro_mae"], 2.5)
        self.assertEqual(result["macro_mae_10"], "")  # No bin has ten frames.
        self.assertAlmostEqual(result["cold_mae"], 1.0)
        self.assertAlmostEqual(result["hot_mae"], 4.0)
        self.assertAlmostEqual(result["rmse"], np.sqrt(6))
        self.assertAlmostEqual(result["bias"], 0.0)
        self.assertAlmostEqual(result["bias_std"], np.sqrt(8))

    def test_paired_deltas_resample_whole_sites(self):
        diff = np.array([2., 4., -3.])
        rows = list(paired_deltas(diff, np.array([0, 0, 1]), np.array([0, 0, 1]), 500))
        self.assertAlmostEqual(rows[0]["delta"], 1.)
        self.assertAlmostEqual(rows[1]["delta"], 0.)
        for row in rows:
            self.assertAlmostEqual(row["ci_low"], -3.)
            self.assertAlmostEqual(row["ci_high"], 3.)

    def test_paired_deltas_include_seed_noise(self):
        # One site, two seeds that disagree: the interval must reflect the seeds.
        diff = np.array([[1., 1.], [-1., -1.]])
        row = next(paired_deltas(diff, np.zeros(2, int), np.zeros(2, int), 500))
        self.assertAlmostEqual(row["delta"], 0.)
        self.assertAlmostEqual(row["ci_low"], -1.)
        self.assertAlmostEqual(row["ci_high"], 1.)

    def test_invalid_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.npz"
            np.savez(path, pred=[0., np.nan], index=[1, 2])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_prediction(path, np.array([2, 1]))
            with self.assertRaisesRegex(ValueError, "Invalid predictions"):
                load_prediction(path, np.array([1, 2]))

    def test_csv_outputs_pool_folds_and_use_training_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cams = [str(100 + i) for i in range(2 * FOLDS)]
            rows = []
            for i, cam in enumerate(cams):
                for k in range(4):
                    seen = ("train", "train", "test", "val")[k]
                    rows.append(dict(camera=cam, filename=f"2013010{k + 1}_120000.jpg",
                                     temp_c=10 * k - 5 + i, utc=f"2013-01-0{k + 1}T12:00:00",
                                     gap_min=5, release_temp_c=0, latitude=40 - 15 * (i % 2),
                                     longitude=8, seen=seen, fold=i // 2))
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            seen_test = [i for i, r in enumerate(rows) if r["seen"] == "test"]
            np.savez(root / "seen_full_plain_0.npz", pred=np.zeros(len(seen_test)), index=seen_test)
            for f in range(FOLDS):
                idx = [i for i, r in enumerate(rows) if r["fold"] == f]
                np.savez(root / f"unseen{f}_full_plain_0.npz", pred=np.zeros(len(idx)), index=idx)
            main(["--manifest", str(manifest), "--runs", d, "--output", d,
                  "--views", "full", "--methods", "plain", "--seeds", "0", "--draws", "50"])

            def read(name):
                with (root / (name + ".csv")).open(newline="") as f:
                    return list(csv.DictReader(f))

            summary = {(r["split"], r["method"]): r for r in read("summary")}
            self.assertEqual(set(summary), {
                ("seen", m) for m in ("global_median", "camera_median", "camera_month_median",
                                      "metadata_model", "plain")} | {
                ("unseen", m) for m in ("global_median", "season_median", "metadata_model", "plain")})
            self.assertEqual(int(summary["unseen", "plain"]["n_test"]), len(rows))
            self.assertEqual(int(summary["unseen", "plain"]["n_sites"]), len(cams))
            # Seen camera medians come from training weeks only (temperatures -5+i and 5+i).
            t = np.array([float(r["temp_c"]) for r in rows if r["seen"] == "test"])
            self.assertAlmostEqual(float(summary["seen", "camera_median"]["mae"]),
                                   np.abs(t - (t - 15)).mean())
            self.assertEqual(len(read("folds")), 4 * FOLDS)
            self.assertEqual(read("deltas"), [])


if __name__ == "__main__":
    unittest.main()
