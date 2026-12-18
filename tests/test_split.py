import csv
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from split import (FOLDS, NEIGHBORS, assign_folds, build, capture_time, parse_report,
                   partition, seen_split, site)


class TestSplits(unittest.TestCase):
    def test_alternating_weeks_with_two_day_buffers(self):
        days = [seen_split(date(2011, 1, 1) + timedelta(days=i)) for i in range(56)]
        between = ["gap"] * 2 + ["train"] * 17 + ["gap"] * 2
        self.assertEqual(days, ["val"] * 7 + between + ["test"] * 7 + between)

    def test_sites_stay_together_and_rotate(self):
        rows = [dict(camera=c) for c in ["5020", "5021", "7371", "8733", "204", "19834", "65",
                                         "75", "162", "260", "623", "684"] for _ in range(3)]
        folds = assign_folds(rows)
        for camera, parent in NEIGHBORS.items():
            self.assertEqual(site(camera), parent)
        self.assertEqual(set(folds), {site(r["camera"]) for r in rows})
        for r in rows:
            r["fold"] = folds[site(r["camera"])]
        tested = []
        for f in range(FOLDS):
            part = partition(rows, f"unseen{f}")
            by = {p: {site(r["camera"]) for r, q in zip(rows, part) if q == p} for p in ("train", "val", "test")}
            self.assertFalse(by["train"] & by["test"] or by["val"] & by["test"] or by["train"] & by["val"])
            tested += by["test"]
        self.assertEqual(sorted(tested), sorted(set(folds)))

    def test_reports_and_clock(self):
        near = datetime(2013, 1, 1, 0, 10)
        self.assertEqual(parse_report("METAR KATL 312352Z 24008KT 10SM M03/M05 A2983", near),
                         (datetime(2012, 12, 31, 23, 52), -3.0))
        # SYNOP: the wind group 11702 must not be read as a temperature.
        self.assertEqual(parse_report("AAXX 10154 16021 42684 11702 11110 21214 333 81640", near),
                         (datetime(2013, 1, 10, 15, 0), -11.0))
        self.assertEqual(capture_time("9730", "20130101_100000.jpg"), datetime(2013, 1, 1, 15))
        self.assertEqual(capture_time("204", "20130101_100000.jpg"), datetime(2013, 1, 1, 10))

    def test_labels_come_from_the_nearest_timely_report(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "features").mkdir()
            names = [f"20110110_{h:02d}0000.jpg" for h in range(10, 17)]
            rows = [
                # Own report is a day late: relabel from the 10:50 report (4 °C).
                ("204", names[0], 1, "METAR KSBN 111000Z 00000KT M01/M05 A3000"),
                ("204", names[1], 4, "METAR KSBN 101050Z 00000KT 04/M05 A3000"),
                ("204", names[2], -9999, ""),
                # 50 °C disagrees with the report.
                ("204", names[3], 50, "METAR KSBN 101250Z 00000KT 06/M05 A3000"),
                ("204", names[4], 6, "METAR KSBN 101250Z 00000KT 06/M05 A3000"),
                ("204", names[5], 8, "METAR KSBN 101550Z 00000KT 08/M05 A3000"),
                ("19834", names[0], 0, "SPECI KPIE 101000Z 00/M05"),
                ("19834", names[1], 1, "SPECI KPIE 101100Z 01/M05"),
                ("21444", names[0], 25, ""),
            ]
            with (data / "complete_table_with_mcr.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["CamId", "Filename", "TempM", "Metar", "Latitude", "Longitude"])
                writer.writerows(r + (40.0, -86.0) for r in rows)
            # 204: frames 0, 1, 4 and 5 encoded; 5 shares pixels with 19834's frame 1.
            np.savez(data / "features/204.npz", name=[names[i] for i in (0, 1, 4, 5)], hash=list("abcz"))
            np.savez(data / "features/19834.npz", name=names[:2], hash=list("fz"))
            manifest, summary = build(data)

        labels = {(r["camera"], r["filename"]): r["temp_c"] for r in manifest}
        self.assertEqual(labels, {("204", names[0]): 4, ("204", names[1]): 4,
                                  ("204", names[4]): 6, ("19834", names[0]): 0})
        self.assertIn("10917", summary["missing_caches"])
        for key, expected in dict(unlisted=1, missing_temperature=1, checked_reports=7,
                                  inconsistent_temperature=1, eligible=6, duplicate_groups=1,
                                  duplicate_frames=2, relabelled=1, retained=4).items():
            self.assertEqual(summary["totals"][key], expected, key)


if __name__ == "__main__":
    unittest.main()
