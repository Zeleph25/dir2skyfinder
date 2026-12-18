# Estimating air temperature from a single webcam frame

This project adapts [AgeDB-DIR](https://github.com/YyzHarry/imbalanced-regression/tree/a6fdc45d45c04e6f5c40f43925bc66e580911084/agedb-dir) to [SkyFinder](https://cs.valdosta.edu/~rpmihail/skyfinder/). The question is whether distribution smoothing improves cold and hot predictions from one RGB image, both at familiar cameras during held-out weeks and at previously unseen sites.

[Study report](SkyFinder-DIR.pdf) · [LaTeX source](report/SkyFinder-DIR.tex) · [Scores](results/summary.csv) · [Paired comparisons](results/deltas.csv) · [Run log](results/runs.csv)

## Main findings

The reference study kept 50,796 unique frames from 46 cameras, each labelled with the nearest station report within 90 minutes. For the full scene, mean test errors across seeds in °C were as follows. Held-out sites pool six folds, so all 42 sites are tested.

| Test | Method | MAE | Macro MAE | Below 0°C | At least 30°C |
| --- | --- | ---: | ---: | ---: | ---: |
| Held-out weeks | Metadata model, no image | 3.32 | 4.66 | 4.37 | 3.55 |
| Held-out weeks | Plain L1 | 4.01 | 6.32 | 6.37 | 5.32 |
| Held-out weeks | SQINV | 4.24 | 5.40 | 5.44 | 4.97 |
| Held-out weeks | LDS + FDS | 4.24 | 5.45 | 5.55 | 4.99 |
| Held-out sites | Metadata model, no image | 4.54 | 9.43 | 7.95 | 3.72 |
| Held-out sites | Plain L1 | 8.44 | 16.87 | 13.96 | 18.65 |
| Held-out sites | SQINV | 8.66 | 16.00 | 12.74 | 17.39 |
| Held-out sites | LDS + FDS | 8.66 | 16.08 | 12.61 | 17.68 |

At familiar cameras, inverse square-root weighting (SQINV) gave the whole macro gain. LDS and FDS added nothing detectable, with every paired interval including zero. At held-out sites the image models were about as accurate as a constant median, and a boosted-tree model of place (camera or latitude), date and hour, which uses no pixels, beat every image model in both protocols. See the report for the label timing, sparse-bin sensitivity and per-fold results.

## Reproduce the experiment

Use Python 3.12, curl and about 12 GB of free space. The reference run used CPU for the regression heads (about 80 minutes for the full grid on two cores). CUDA, MPS and CPU are supported for feature extraction. The first extraction may download the ImageNet weights.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python download.py
python extract.py
python experiment.py
```

The downloader checks the metadata digest and ZIP sizes. Rerun after a network interruption. To overlap the stages in separate terminals, use `python extract.py --watch` and `python experiment.py --wait`. An interrupted training run resumes from matching checkpoint pairs. `python train.py --overwrite` reruns all fits. Changes to the encoder or crop require `python extract.py --force`.

`experiment.py` requires the full download. It runs the following steps.

1. `split.py` labels each frame with the nearest station report, removes repeated pixels, assigns sites to folds and saves `data/splits.csv` and `data/audit.json`. The experiment checks that dates are separated, that no site appears in two partitions of a fold, and that every site is tested once.
2. `train.py` fits 600 regression heads: 150 for held-out weeks (three views, five methods, ten seeds) and 450 for unseen sites (six folds, three views, five methods, five seeds). Each restores its lowest validation macro MAE. Model parameters, train-only normalizers and held-out predictions are saved in `runs/`.
3. `evaluate.py` computes scores, baselines, grouped errors and paired intervals. `diagnostics.py` re-derives the camera clock offsets, the timing of the release labels and the test bins without training support.
4. The driver records a row for each run, the split manifest hash, and `report/numbers.tex`, which holds every number the report quotes.

Raw images, training caches and model checkpoints remain local.

### Compile the report

The paper in `report/` includes the figures and typeset results of the reference run. It compiles independently of the Python environment and dataset. Its numbers come from `report/numbers.tex`, which `python report_numbers.py` regenerates from `results/`. Run from the repository root with pdfLaTeX installed.

```sh
cd report
pdflatex -halt-on-error -output-directory=.. SkyFinder-DIR.tex
pdflatex -halt-on-error -output-directory=.. SkyFinder-DIR.tex
cd ..
```

The first pass writes the cross-references and the second resolves them. If you change the experiment, rerun `report_numbers.py` and check that the text still describes the new results.

For the optional illustrated report, `python report.py` builds `SkyFinder-illustrated.pdf` from the local data and scores after the full experiment. Its commentary in `findings.json` describes the reference run.

### Small smoke run

From a clean data directory, these cameras exercise the held-out-weeks protocol. The unseen-site folds need the full camera set. This is a software check. Use the full download and the commands above for the study.

```sh
python download.py --cameras 204 7211 19834
python extract.py --cameras 204 7211 19834
python split.py
python train.py --splits seen --seeds 0 --epochs 3 --runs runs/smoke
python evaluate.py --splits seen --seeds 0 --runs runs/smoke --output runs/smoke/tables
```

### Single-frame inference

```sh
python predict.py runs/seen_full_plain_0.pt frame.jpg
python predict.py runs/unseen1_sky_both_0.pt frame.jpg --mask data/masks/7211.png
```

Use the mask for the actual camera when predicting from a masked view. The full model uses only the frame. The output is the estimated station temperature in °C at image time, with no forecast horizon. For a camera in the study, use a model from the fold that held out its site (`data/audit.json` lists the folds).

## Design

* **Target and quality checks.** Match `(CamId, Filename)` against the image basenames inside each ZIP. Read `TempM` as °C. Reject missing, nonfinite and −9999 values, and values that differ from the temperature in their own METAR, SPECI or SYNOP report by more than 2°C. The release often attaches a report from the wrong time: about one label in seven comes from a report more than 12 hours away from the frame (`results/timing.csv`). Each frame therefore takes the temperature of the nearest report from its camera's station within 90 minutes of the capture time, and frames without one are dropped. Filenames give the capture time in UTC, except camera 9730, whose clock runs at UTC−5 (`results/clock.csv`). No weather attributes, time or geographic fields enter the image models.
* **Paired inputs.** Read JPEGs directly from ZIPs. Crop 9% from the top and bottom to limit overlay leakage. Hash the resized RGB crop and discard every occurrence of repeated hashes among matched frames. Skip unreadable frames and the empty mask for 10917. For sky-only and ground-only views, replace hidden pixels by RGB (124, 116, 104) before bilinear resizing. The ground view includes buildings, water and vegetation. Retain day and night. A single frozen ResNet-34 with ImageNet-1K V1 weights encodes the three views at 160 × 160. Cache each 512-vector in float16.
* **Familiar cameras.** Use the UTC capture date. Starting 2011-01-01, the first seven days in each 28-day block alternate between validation and test. Exclude the two days on either side and train on the remaining 17 days. This tests temporal gaps in a historical archive, with training data on both sides.
* **Unseen cameras.** Group cameras within 15 km, or sharing a weather station, into 42 sites. Assign sites to six folds of similar size, largest first. Fold *k* is the test set once, fold *k*+1 validates and the rest train, so every site is predicted by a model that never saw it. Fit all normalization, reweighting and feature statistics on the training partition only.
* **Methods.** Each head has one 128-channel ReLU layer, dropout 0.2 and a linear output. Plain L1 is the control. SQINV assigns inverse square-root count weights. LDS applies the original five-bin Gaussian window to square-root counts before inversion, then normalizes weights to mean one. FDS adjusts hidden feature means and variances during training only. It uses momentum 0.9 and differs from the AgeDB code in three ways: it renormalizes the window over supported neighbors instead of reflecting at the edges, it skips singleton variances, and each epoch's statistics come from a full pass after that epoch. Both combines LDS weighting and FDS. Continuous labels are kept for the loss. Bins are half-open intervals defined by floor, so negative temperatures retain the correct order.
* **Optimization.** AdamW with learning rate 0.001 and weight decay 0.01. Batch size 1,024. Up to 100 epochs with patience 15. Checkpoint selection starts at epoch 2 for every method, because FDS first changes training in epoch 2. Seeds 0–9 for held-out weeks and 0–4 for each unseen fold, paired across methods. `runs.csv` flags any run whose best epoch is the last one. Test performance never determines the selected epoch.
* **Evaluation.** Average scores over seeds. Macro MAE averages per-bin MAE over occupied 1°C test bins. Macro MAE (10+) keeps bins with at least ten test frames. Ordinary MAE weights frames equally. Cold means below 0°C and hot means at least 30°C. Bias equals prediction minus observation. Baselines use no image: training medians (global, per camera, per camera and month, or per season with southern sites shifted by six months) and a boosted-tree model of camera or latitude, day of year and solar hour, with fixed settings. Paired 95% percentile intervals use 2,000 bootstrap draws that resample whole sites and, independently, seeds, so they include retraining noise. Three comparisons are primary: LDS + FDS against plain L1, LDS against SQINV, and LDS + FDS against LDS. The others are exploratory and unadjusted for multiplicity.

## Results files

| File | Contents |
| --- | --- |
| `results/audit.json` | Filtering totals, per-camera matches, folds and partition sizes |
| `results/manifest.sha256` | Hash of the exact split membership and order |
| `results/runs.csv` | Best epoch, cap flag, and validation and test scores by run |
| `results/summary.csv` | All methods, baselines, splits and views with seed variation |
| `results/folds.csv` | Unseen-site MAE in each fold |
| `results/bins.csv` | Error, bias and sample support for every occupied test bin |
| `results/cameras.csv` | Test error and bias by camera |
| `results/deltas.csv` | Paired differences in °C with site and seed bootstrap intervals |
| `results/timing.csv` | How far the release's labels lie from the capture time |
| `results/clock.csv` | Clock offset that best aligns each camera's dark frames with night |
| `results/support.csv` | Test bins that no training frame of the same partition covers |
| `results/examples.csv` | Predictions shown in the optional illustrated report |

## Credits

Yang et al., [Delving into Deep Imbalanced Regression](https://proceedings.mlr.press/v139/yang21m.html), ICML 2021. The weighting and calibration code adapts Yuzhe Yang’s AgeDB implementation at commit `a6fdc45`. See [LICENSE-DIR](LICENSE-DIR) for the original MIT notice.

Mihail et al., [Sky Segmentation in the Wild](https://mvrl.github.io/pdf/mihail2016sky.pdf), WACV 2016. The [camera archives and masks](https://cs.valdosta.edu/~rpmihail/skyfinder/images/index.html) and weather CSV come from the SkyFinder release. The two Caffe models from the segmentation paper are unnecessary for this study.
