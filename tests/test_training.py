import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import convolve1d, gaussian_filter1d

import train
from dir_methods import FDS, bins_for, loss_weights


class TestDIR(unittest.TestCase):
    def test_negative_bins_and_age_db_weights(self):
        bins = bins_for(torch.tensor([-1.02, -0.8, -0.2, 0., 2.8]))
        self.assertEqual(bins.tolist(), [0, 1, 1, 2, 4])
        density = np.sqrt([1, 2, 1, 0, 1])
        k = gaussian_filter1d([0., 0., 1., 0., 0.], 2)
        for method in train.METHODS:
            d = np.ones_like(density)
            if method == "sqrt_inv":
                d = density
            if method in ("lds", "both"):
                d = convolve1d(density, k, mode="constant")
            expected = 1 / d[bins.numpy()]
            np.testing.assert_allclose(loss_weights(bins, method), expected / expected.mean(),
                                       rtol=1e-6)

    def test_calibration_training_only(self):
        # Bins 0 and 2 have local support, 1 is empty, 6 is a singleton.
        bins = torch.tensor([0, 0, 2, 2, 6])
        h = torch.tensor([[0., 1.], [2., 1.], [3., 1.], [7., 1.], [9., 1.]])
        fds = FDS(bins, 2)
        torch.testing.assert_close(fds(h, bins), h)
        fds.update(h, bins, first=True)
        adjusted = fds(h, bins)
        self.assertTrue(torch.isfinite(adjusted).all())
        k = gaussian_filter1d([0., 0., 1., 0., 0.], 2)
        # No mass placed on the missing bin or outside the training range.
        mean = (k[2] * 1 + k[0] * 5) / (k[2] + k[0])
        var = (k[2] * 2 + k[0] * 8) / (k[2] + k[0])
        self.assertAlmostEqual(adjusted[:2, 0].mean().item(), mean, places=5)
        self.assertAlmostEqual(adjusted[:2, 0].var().item(), var, places=5)
        torch.testing.assert_close(adjusted[4], h[4])
        torch.testing.assert_close(adjusted[:, 1], h[:, 1])
        fds.update(h + 1, bins, first=False)
        self.assertAlmostEqual(fds.mean[0, 0].item(), 1.1, places=5)
        torch.testing.assert_close(fds.eval()(h, None), h)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(1)
            x = rng.normal(size=(16, 512)).astype(np.float16)
            # Duplicate filenames across cameras, storage order opposite to CSV.
            for i, cam in enumerate(["a", "b"]):
                np.savez(root / f"{cam}.npz", name=np.arange(8)[::-1].astype(str),
                         full=x[i::2][::-1])
            part = ["val", "test", "gap", "val", "test", "val"] + ["train"] * 10
            y = np.array([5., 9., 31., 5.5, 12., 7.] + [-0.1, 0.4] * 5)
            manifest = root / "splits.csv"
            with manifest.open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(["camera", "filename", "temp_c", "seen"])
                for i in range(len(x)):
                    out.writerow(["ab"[i % 2], i // 2, y[i], part[i]])
            args = ["--manifest", str(manifest), "--runs", str(root),
                    "--features", str(root), "--splits", "seen", "--views", "full",
                    "--methods", "both", "--seeds", "0", "--epochs", "3"]
            train.main(args)
            path = root / "seen_full_both_0.npz"
            model = train.load_predictor(path.with_suffix(".pt"))
            np.testing.assert_allclose(model.center, x[6:].astype(np.float32).mean(0),
                                       atol=1e-6)
            self.assertAlmostEqual(model.target_mean.item(), 0.15, places=5)
            with np.load(path) as run, torch.no_grad():
                np.testing.assert_array_equal(run["index"], [1, 4])
                pred = model(torch.from_numpy(x[run["index"]]))
                np.testing.assert_allclose(run["pred"], pred, atol=1e-6)
                val = [0, 3, 5]
                error = np.abs(model(torch.from_numpy(x[val])).numpy() - y[val])
                self.assertAlmostEqual(run["val_macro"], (error[:2].mean()+error[2])/2, 5)
            modified = path.stat().st_mtime_ns
            train.main(args)
            self.assertEqual(path.stat().st_mtime_ns, modified)
            path.write_bytes(b"PK")
            train.main(args)
            with np.load(path) as run:
                np.testing.assert_array_equal(run["pred"], pred)

    def test_selection_waits_for_fds(self):
        """Even when validation is best after epoch 1, FDS runs must pick a later epoch."""
        torch.manual_seed(0)
        y = torch.linspace(-5, 30, 200)
        x = torch.randn(200, 512)
        val_x, val_y = torch.randn(50, 512), torch.linspace(-5, 30, 50)
        args = type("A", (), dict(epochs=4, patience=1, batch_size=64, min_epoch=2))()
        for method in ("plain", "fds"):
            _, stats = train.fit(x, y, val_x, val_y, method, 0, args)
            self.assertGreaterEqual(stats["best_epoch"], 2)
            self.assertEqual(stats["at_cap"], stats["best_epoch"] == 4)


if __name__ == "__main__":
    unittest.main()
