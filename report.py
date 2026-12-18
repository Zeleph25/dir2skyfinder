"""Build the optional illustrated PDF from measured results and original camera frames."""
import csv
import io
import json
from collections import Counter
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from split import NEIGHBORS

ROOT = Path("results")
DATA = Path("data")
RUNS = Path("runs")
W, H = 612, 792
X, R = 44, 568
WIDTH = R-X
NAVY, TEAL, ORANGE, MID = "#122F41", "#007064", "#B2441C", "#4D6572"
LIGHT, GREY, MINT, BLUSH, WHITE = "#D6E1E4", "#F0F4F4", "#E2F2ED", "#FDECE4", "#FFFFFF"
BLUE = "#2663A3"
S, B, T, TB, M = "DejaVuSans", "DejaVuSans-Bold", "STIXGeneral", "STIXGeneralBol", "DejaVuSansMono"
for font in [S, B, T, TB, M]:
    path = Path(matplotlib.get_data_path()) / "fonts/ttf" / (font + ".ttf")
    pdfmetrics.registerFont(TTFont(font, path))
METHODS = ["plain", "sqrt_inv", "lds", "fds", "both"]
NAMES = ["Plain L1", "SQINV", "SQINV + LDS", "FDS", "LDS + FDS"]
SPLITS = ["seen", "unseen"]
VIEWS = ["full", "sky", "ground"]
SPLIT_NAMES = ["Familiar cameras", "Unseen cameras"]
VIEW_NAMES = ["Full scene", "Sky only", "Ground only"]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rect(x, y, w, h, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H-y-h, w, h, fill=1, stroke=0)


def line(x, y, r, b, color=LIGHT, width=.65):
    pdf.setLineWidth(width)
    pdf.setStrokeColor(HexColor(color))
    pdf.line(x, H-y, r, H-b)


def dot(x, y, size, color):
    pdf.setFillColor(HexColor(color))
    pdf.circle(x, H-y, size, stroke=0, fill=1)


def text(x, y, string, size=10, face=S, color=NAVY, align="left", limit=None):
    string = str(string)
    actual = pdfmetrics.stringWidth(string, face, size)
    if limit and actual > limit + .01:
        raise ValueError(f"{string} width {actual:.0f} exceeds {limit}")
    pdf.setFont(face, size)
    pdf.setFillColor(HexColor(color))
    {"left": pdf.drawString, "right": pdf.drawRightString,
     "center": pdf.drawCentredString}[align](x, H-y, string)


def para(x, y, string, w=WIDTH, size=10.25, leading=15, color=NAVY, maxlines=8, face=S):
    words = string.split()
    out = []
    buf = ""
    for word in words:
        new = (buf + " " + word).strip()
        if pdfmetrics.stringWidth(new, face, size) > w:
            out.append(buf)
            buf = word
        else:
            buf = new
    if buf:
        out.append(buf)
    if len(out) > maxlines:
        raise ValueError(f"Too many lines ({len(out)}/{maxlines}) at {y}: {string}")
    for i, value in enumerate(out):
        text(x, y + i*leading, value, size, face, color, limit=w)
    return y + len(out)*leading


def title(y, name, x=X, size=18):
    text(x, y, name, size, TB)


def label(x, y, value, color=TEAL):
    text(x, y, value.upper(), 8, B, color)


def page(n, section, headline=None):
    if n > 1:
        pdf.showPage()
    pdf.bookmarkPage("p"+str(n))
    pdf.addOutlineEntry(section, "p"+str(n), level=0)
    rect(X, 28, 12, 12, TEAL)
    text(X+20, 38, "SKYFINDER   /   DEEP IMBALANCED REGRESSION", 8, B)
    text(R, 38, section.upper(), 8, B, TEAL, "right")
    line(X, 52, R, 52)
    if headline:
        text(X, 93, headline, 29, TB, limit=WIDTH)
    line(X, 748, R, 748)
    text(X, 765, "Adam Bekkar     /     Computer vision study", 8.2, S, MID)
    text(R, 765, f"{n:02d}    /    09", 8.2, M, MID, "right")


def photo(cam, name, view="full"):
    with ZipFile(DATA/"zips"/f"{cam}.zip") as z:
        key = next(k for k in z.namelist() if Path(k).name == name)
        pic = Image.open(io.BytesIO(z.read(key))).convert("RGB")
    w, h = pic.size
    if view != "full":
        with Image.open(DATA/"masks"/f"{cam}.png") as f:
            mask = f.convert("1").resize(pic.size, Image.Resampling.NEAREST)
        bg = Image.new("RGB", pic.size, (124, 116, 104))
        pic = Image.composite(pic, bg, mask) if view == "sky" else Image.composite(bg, pic, mask)
    return pic.crop((0, round(h*.09), w, h-round(h*.09)))


def draw_photo(pic, x, y, w, h):
    sw, sh = pic.size
    k = max(w/sw, h/sh)
    pdf.saveState()
    p = pdf.beginPath()
    p.rect(x, H-y-h, w, h)
    pdf.clipPath(p, stroke=0)
    buf = io.BytesIO()
    pic.thumbnail((630, 480), Image.Resampling.LANCZOS)
    pic.save(buf, format="JPEG", quality=95, subsampling=0)
    buf.seek(0)
    pdf.drawImage(ImageReader(buf), x+(w-k*sw)/2, H-y-(h+k*sh)/2, sw*k, sh*k)
    pdf.restoreState()


def table(y, header, values, rights, rowh=22, hi=(), shade=(), size=9.1, x=X):
    # First column left aligned. Other columns align to numeric right edges.
    rect(x, y, rights[-1]-x+9, rowh, NAVY)
    for i, row in enumerate([header] + values):
        top = y+i*rowh
        active = (i-1) in hi
        if i and (active or (i-1) in shade):
            rect(x, top, rights[-1]-x+9, rowh, MINT if active else GREY)
        for j, cell in enumerate(row):
            tone = WHITE if not i else (TEAL if active else NAVY)
            font = B if (not i or active) else S
            text(rights[j] if j else x+8, top + rowh/2 + size*.35, cell,
                 size-.5 if not i else size, font, tone, "right" if j else "left")
        if i:
            line(x, top+rowh, rights[-1]+9, top+rowh)
    return y+rowh*(len(values)+1)


def metric(split, method, key="mae", view="full"):
    return float(summ[split, view, method][key])


def diff(split, key, view="full", method="both", ref="plain"):
    return differences[split, view, method, ref, key]


def signed(n):
    return f"{float(n):+.2f}".replace("-", "−")


def fmt(n):
    return f"{float(n):.2f}"


def triplet(r):
    return f"{signed(r['delta'])}  [{signed(r['ci_low'])}, {signed(r['ci_high'])}]"


def overview():
    page(1, "Summary")
    text(X, 102, "Temperature from a single webcam image", 28.5, TB, limit=WIDTH)
    text(X, 129, "How well does distribution smoothing work on cold and hot days?", 14, T, MID)
    examples = {r["filename"]: r for r in read(ROOT/"examples.csv") if r["method"]=="both"}
    for i, stem in enumerate(["20120203_063953", "20120331_124032", "20120608_083953", "20120820_124037"]):
        x = X+132*i
        draw_photo(photo("7211", stem+".jpg"), x, 151, 128, 101)
        value = f"{float(examples[stem+'.jpg']['label']):.0f}°C".replace("-", "−")
        text(x, 268, value, 10.2, B, TEAL)
        pred = float(examples[stem+".jpg"]["mean_prediction"])
        text(x, 282, f"Predicted {pred:.1f}°C", 8.4, S, MID)
        text(x+117, 268, date.fromisoformat(stem[:8]).strftime("%d %b"), 8.5, S, MID, "right")
    para(X, 300, "Camera 7211 in 2012, held out with its site. Labels in green. Predictions average five LDS + FDS runs.",
         size=8.8, color=MID, maxlines=1)
    line(X, 312, R, 312)
    title(337, "What changed with distribution smoothing?")
    para(X, 359, f"The study uses {tot['retained']:,} images from {len(cams)} webcams. For each evaluation, the "
         "same frozen encoder feeds a regression head. I compared plain absolute error (L1) with "
         "label distribution smoothing (LDS) and feature distribution smoothing (FDS).", maxlines=4)
    values = []
    for sp, name in zip(SPLITS, SPLIT_NAMES):
        for m, mname in [("plain", "Plain L1"), ("both", "LDS + FDS")]:
            values.append([name + "   /   " + mname] +
                          [fmt(metric(sp, m, key)) for key in ["mae", "macro_mae", "cold_mae", "hot_mae"]])
    table(418, ["Full scene", "MAE", "Macro MAE", "Cold", "Hot"],
          values, [0, 320, 418, 485, 559], rowh=23, hi=[1, 3], size=9.5)
    para(X, 552, "All errors in °C, averaged over ten seeds (familiar cameras) or five per site fold (unseen). "
         "Lower is better. Macro MAE weights each occupied 1°C bin equally. Cold is below 0°C and hot is at "
         "least 30°C.", size=9, leading=13, color=MID, maxlines=3)
    rect(X, 592, WIDTH, 130, MINT)
    label(X+15, 615, "Practical conclusion")
    para(X+15, 639, note["overview"], WIDTH-30, 11, 16.5, maxlines=5)


def data_page():
    page(2, "Data quality", "Finding usable temperature labels")
    para(X, 120, "SkyFinder was built for sky segmentation. Each frame takes the air temperature of the nearest "
         f"report from its camera's weather station within {gap} minutes of the capture time. The label is a "
         "station observation, so conditions at the webcam can differ.", maxlines=4)
    title(191, "From metadata to matched frames")
    counts = [
        ["All rows in the source CSV", "53 cameras", f"{tot['metadata']:,}"],
        ["Public camera archives", "47 listed cameras", f"{tot['metadata']-tot['unlisted']:,}"],
        ["After temperature checks", f"{tot['missing_temperature']:,} missing or invalid, "
         f"{tot['inconsistent_temperature']:,} inconsistent", f"{tot['eligible']:,}"],
        ["Joined to decoded images", "All three views available", f"{tot['matched']:,}"],
        [f"Station report within {gap} minutes", f"{tot['no_timely_report']:,} frames without one",
         f"{tot['timely']:,}"],
        ["Unique usable frames", f"{tot['duplicate_frames']:,} repeated frames removed", f"{tot['retained']:,}"]]
    table(208, ["Selection step", "Coverage or exclusion", "Remaining"], counts, [0, 457, 559], hi=[5], rowh=22)
    late = float(timing["all"]["over_12h"])*100
    para(X, 398, f"Filenames give the capture time in UTC (camera 9730 runs at UTC−5). In the release, {late:.0f}% "
         "of labels came from a station report more than 12 hours away from the frame, so each frame takes "
         f"the nearest report within {gap} minutes. Repeated cropped images were discarded in every copy.",
         size=9.4, leading=14, maxlines=3)
    title(456, "Most labels fall in the middle of the range")
    label(X, 474, "Images per 1°C bin")
    hist = Counter(np.floor(target).astype(int))
    xmax = 50
    step = (R-X-33)/80
    upper = 500*int(np.ceil(max(hist.values())/500))
    for yy in [0, upper/2, upper]:
        by = 614 - 121*yy/upper
        line(X+33, by, R, by)
        text(X+26, by+3, f"{int(yy):,}", 8, S, MID, "right")
    for k, n in hist.items():
        height = n/upper*121
        rect(X+33+(k+30)*step, 614-height, step-.75, height, BLUE if k<0 else ORANGE if k>=30 else TEAL)
    for deg in range(-30, xmax+1, 10):
        text(X+33+(deg+30)*step, 630, f"{deg}°", 8, S, MID, "center")
    for j, (name, keep, color) in enumerate([
            ("Below 0°C", target < 0, BLUE),
            ("0°C to below 30°C", (target >= 0) & (target < 30), TEAL),
            ("30°C and above", target >= 30, ORANGE)]):
        x = X+181*j
        rect(x, 657, 9, 9, color)
        text(x+15, 665, name, 9, B)
        text(x+15, 685, f"{keep.sum():,} images  ({keep.mean()*100:.1f}%)", 9, S, MID)
    para(X, 714, "The image models use pixels alone. Weather fields, filenames and coordinates have no role in "
         "their predictions. Baselines that use no image appear on pages 5 and 8.", size=9, color=MID, leading=12, maxlines=2)


def setup():
    page(3, "Protocol", "Two ways to hold out test images")
    title(133, "1   New weeks at familiar cameras", size=17)
    para(X, 156, "I divided the calendar into 28-day blocks starting on 1 January 2011. The first week "
         "alternates between validation and test. Two unused days on either side separate it from training. "
         "Every camera follows this schedule. Training includes dates before and after test weeks.", maxlines=4)
    parts = [("Validation", 7, BLUE), ("", 2, LIGHT), ("Train", 17, TEAL), ("", 2, LIGHT),
             ("Test", 7, ORANGE), ("", 2, LIGHT), ("Train", 17, TEAL), ("", 2, LIGHT)]
    x = X
    for name, n, color in parts:
        width = WIDTH * n/56
        rect(x, 221, width-1, 23, color)
        text(x+width/2, 236, name or "2d", 8.2, B if name else S, WHITE if name else MID, "center")
        x += width
    text(X, 261, "Two consecutive blocks. The grey intervals mark the two-day buffers.", 8.8, S, MID)
    title(305, "2   Entirely new camera sites", size=17)
    para(X, 328, f"Cameras within 15 km or sharing a weather station form {n_sites} sites, spread over six folds "
         "of similar size. Each fold is the test set once, the next fold validates and the other four train, "
         "so every site is predicted by a model that never saw it.", maxlines=4)
    counts = []
    for sp, name in zip(SPLITS, SPLIT_NAMES):
        parts = [audit["splits"][p] for p in audit["splits"] if p.startswith(sp)]
        mean = lambda k: sum(p.get(k, 0) for p in parts)/len(parts)
        row = summ[sp, "full", "plain"]
        counts.append([name]+[f"{mean(k):,.0f}" for k in ("train","val")]+
                      [f"{int(row['n_test']):,}", f"{mean('gap'):,.0f}",
                       f"{int(row['n_cold']):,} / {int(row['n_hot']):,}"])
    table(392, ["Protocol", "Train", "Val.", "Test", "Buffer", "Test cold / hot"], counts,
          [0, 233, 299, 365, 438, 559], rowh=23, shade=[1])
    para(X, 480, "For unseen cameras, training and validation sizes average the six folds and the test column "
         "pools them. Weather and geography differ between protocols, so a change in error between them "
         "cannot be attributed entirely to camera novelty.", size=9.4, leading=13.5, maxlines=3, color=MID)
    line(X, 527, R, 527)
    title(557, "How the comparison works")
    para(X, 582, "Each model predicts a continuous temperature. The primary metric, macro MAE, averages "
         "the mean absolute error in every occupied 1°C test bin. This gives rare bins the same "
         f"influence as common bins. At unseen sites, {support_frames:,} test frames fall in bins that their "
         "fold's training sites never reach.", maxlines=4)
    para(X, 650, "Ordinary MAE gives every frame the same weight. I also report cold and hot MAE, "
         "and compare the image models with baselines that use no image: training medians and a "
         "boosted-tree model of camera or latitude, date and hour.", maxlines=4)


def method_page():
    page(4, "Methods", "What the model sees")
    for i, (v, name) in enumerate(zip(VIEWS, VIEW_NAMES)):
        x = X+i*177
        draw_photo(photo("19834", "20140513_190246.jpg", v), x, 118, 170, 111)
        text(x, 249, name, 10, B)
    para(X, 272, "Camera 19834, 13 May 2014. The top and bottom 9% are cropped to reduce text leakage, "
         "including a printed temperature on this feed. Official binary masks replace hidden pixels with "
         "the ImageNet mean color before resizing. Ground includes every non-sky pixel.",
         size=9.2, leading=13, color=MID, maxlines=4)
    title(341, "One encoder and five training methods")
    para(X, 365, f"A frozen ImageNet ResNet-34 maps each 160 × 160 view to 512 features. A trainable "
         "128-unit ReLU layer, 20% dropout and a scalar output predict °C. Training-only statistics "
         f"scale each feature and set the output scale. Caching the encoder makes the {n_runs} runs practical.",
         maxlines=4)
    for i, (method, expl) in enumerate(zip(NAMES, [
            "Mean absolute error, with equal weight for each training frame.",
            "Weights each frame by the inverse square root of its bin count.",
            "Smooths square-root counts over five bins before taking reciprocals.",
            "Calibrates hidden feature means and variances during training.",
            "Combines smoothed SQINV weights with feature calibration."])):
        yy = 431+i*30
        if i % 2 == 0:
            rect(X, yy, WIDTH, 30, MINT if i == 4 else GREY)
        text(X+9, yy+19, method, 9.3, B, TEAL if i==4 else NAVY)
        text(170, yy+19, expl, 9.05, S, limit=R-176)
    para(X, 611, "Label distribution smoothing (LDS) uses a Gaussian window with σ = 2 bins. Feature "
         "distribution smoothing (FDS) tracks running statistics by temperature bin with momentum "
         "0.9, then shifts and rescales the hidden channels toward nearby bins. Prediction uses no labels.",
         size=9.7, leading=14, maxlines=4)
    para(X, 682, "I used AdamW (learning rate 0.001, weight decay 0.01), batches of 1,024 and up to "
         "100 epochs, stopping after 15 without a lower validation macro MAE. Selection starts at epoch 2, "
         "after FDS first acts. Seeds are paired across methods: ten for familiar cameras, five per fold.",
         size=9.7, leading=14, maxlines=4)


def results_page():
    page(5, "Results", "How much does smoothing help?")
    para(X, 120, "Full-scene results in °C, averaged over seeds, with sample standard deviations for macro MAE. "
         "Baselines use no image: medians, and a boosted-tree model of camera or latitude, date and hour.",
         maxlines=3)
    for j, (split, name) in enumerate(zip(SPLITS, SPLIT_NAMES)):
        y = (170, 420)[j]
        title(y, name)
        values = []
        codes = [("none", "global_median", "Global median")]
        if not j:
            codes += [("none", "camera_median", "Camera median"), ("none", "camera_month_median", "Camera and month")]
        else:
            codes.append(("none", "season_median", "Season median"))
        codes.append(("none", "metadata_model", "Metadata model"))
        codes += [("full", m, n) for m, n in zip(METHODS, NAMES)]
        for v, m, n in codes:
            row = summ[split, v, m]
            sd = " ± "+fmt(row["macro_mae_std"]) if row["macro_mae_std"] else ""
            values.append([n, fmt(row["mae"]), fmt(row["macro_mae"])+sd,
                           fmt(row["cold_mae"]), fmt(row["hot_mae"]), fmt(row["rmse"])])
        table(y+15, ["Method", "MAE", "Macro MAE", "Cold", "Hot", "RMSE"],
              values, [0, 227, 346, 415, 483, 559], rowh=21, hi=[len(values)-1], shade=[len(values)-5], size=9.2)
    para(X, 638, note["results"], maxlines=5)
    text(X, 726, "Grey marks the plain head. Green marks the combined method. Lower errors are better.", 8.8, S, MID)


def views_page():
    page(6, "Image regions", "Where is the temperature signal?")
    para(X, 120, "For each view I retrained the head on the same frames with identical settings. The table "
         "lists ordinary MAE and macro MAE for every combination. Lower values are better.", maxlines=3)
    for j, (split, name) in enumerate(zip(SPLITS, SPLIT_NAMES)):
        yy = (182, 394)[j]
        title(yy, name)
        values = []
        for v, n in zip(VIEWS, VIEW_NAMES):
            for key, label_ in [("mae","MAE"), ("macro_mae","macro")]:
                values.append([f"{n}   /   {label_}"] + [fmt(metric(split,m,key,v)) for m in METHODS])
        table(yy+15, ["View and score", "Plain L1", "SQINV", "+ LDS", "FDS", "LDS + FDS"],
              values, [0, 243, 312, 379, 453, 559], rowh=22, shade=[1,3,5], size=9.4)
    text(X, 584, "The + LDS column adds label smoothing to SQINV. The FDS column uses an unweighted loss.", 8.7, S, MID)
    title(622, "What the masks can tell us")
    para(X, 646, note["views"], maxlines=3)
    para(X, 699, "The skyline silhouette remains visible in both masked views, and the amount of sky varies by "
         "camera. Each view measures predictive information. The comparison cannot establish causality.",
         size=9.3, color=MID, leading=13, maxlines=3)


def diagnostic_page():
    page(7, "Error analysis", "Which temperatures are hardest?")
    para(X, 119, "These panels group full-scene errors into 5°C bands for readability. The training weights and macro "
         "scores still use 1°C bins. Bands with fewer than 20 test images are omitted from the lines.",
         maxlines=3)
    rows = read(ROOT/"bins.csv")
    for x, name, col in [(X,"Plain L1",MID), (X+118,"LDS + FDS",TEAL)]:
        line(x, 171, x+18, 171, col, 2)
        dot(x+9, 171, 2.5, col)
        text(x+23, 174, name, 8.8, B, col)
    text(R, 174, "MAE in °C", 9, S, MID, "right")
    points = {}
    for split in SPLITS:
        for method in ("plain", "both"):
            subset = [r for r in rows if r["split"]==split and r["view"]=="full" and r["method"]==method]
            part = {}
            for k in range(-30,50,5):
                b = [r for r in subset if k <= int(r["bin"]) < k+5]
                n = sum(int(r["n_test"]) for r in b)
                if n >= 20:
                    part[k] = sum(int(r["n_test"])*float(r["mae"]) for r in b) / n
            points[split,method] = part
    top = max(10,5*int(np.ceil(max(max(p.values()) for p in points.values())/5)))
    for j, (split, name) in enumerate(zip(SPLITS, SPLIT_NAMES)):
        origin = 65+270*j
        text(origin, 202, name, 11, B)
        for v in range(0,top+1,5):
            y = 343 - v/top*122
            line(origin, y, origin+226, y)
            text(origin-6, y+2, f"{v:g}", 7.6, S, MID, "right")
        def xpos(val):
            return origin+226*(val+25)/70
        for value in range(-20,41,10):
            text(xpos(value), 358, f"{value}°", 7.6, S, MID, "center")
        for method, color in [("plain",MID), ("both",TEAL)]:
            prev = None
            for k,v in points[split,method].items():
                x,y = xpos(k+2.5), 343-v/top*122
                if prev and k == prev[2]+5:
                    line(prev[0], prev[1], x, y, color, 1.65)
                dot(x, y, 2.1, color)
                prev = x, y, k
    title(404, "Performance in each held-out fold")
    fold_metrics = {(r["fold"], r["method"]): r for r in read(ROOT/"folds.csv")
                    if r["split"] == "unseen" and r["view"] in ("full", "none")}
    values = []
    for f in sorted({k[0] for k in fold_metrics}, key=int):
        a, b, g = [fold_metrics[f, m] for m in ("plain", "both", "global_median")]
        values.append([f"Fold {int(f)+1}", a["n_sites"], f"{int(a['n_test']):,}", fmt(g["mae"]), fmt(a["mae"]),
                       fmt(b["mae"]), signed(float(b["mae"])-float(a["mae"]))])
    table(420, ["Fold", "Sites", "Frames", "Median", "Plain", "LDS + FDS", "Change"],
          values, [0,150,226,302,378,471,559], rowh=21, shade=[1,3,5])
    para(X, 586, "Each error column reports MAE in °C, averaged over seeds. Median is the training median "
         "of the fold. Change is combined minus plain.", color=MID, size=9.2, leading=13, maxlines=3)
    para(X, 686, note["cameras"], maxlines=3)


def robustness():
    page(8, "Additional checks", "Does the result depend on rare bins?")
    para(X, 120, "These checks were added after the main runs. They use the same saved predictions and "
         "training partitions. No head was retrained or selected using these results.", maxlines=3)
    title(179, "Give each bin more support")
    s, u = summ["seen", "full", "plain"], summ["unseen", "full", "plain"]
    para(X, 201, "A single unusual frame can account for an entire degree bin. Requiring at least ten "
         f"test frames per bin retains {s['n_bins_10']} of {s['n_bins']} bins at familiar cameras and "
         f"{u['n_bins_10']} of {u['n_bins']} at unseen cameras.", maxlines=3)
    bins = read(ROOT/"bins.csv")

    def tail_bias(sp, m, cold):
        rows_ = [r for r in bins if r["split"]==sp and r["view"]=="full" and r["method"]==m
                 and (int(r["bin"]) < 0 if cold else int(r["bin"]) >= 30)]
        n = sum(int(r["n_test"]) for r in rows_)
        return sum(int(r["n_test"])*float(r["bias"]) for r in rows_)/n

    values = []
    for sp, name in zip(SPLITS,SPLIT_NAMES):
        for m, label_ in [("plain","Plain L1"),("both","LDS + FDS")]:
            values.append([name + "   /   " + label_, fmt(metric(sp, m, "macro_mae")),
                           fmt(metric(sp, m, "macro_mae_10")),
                           signed(tail_bias(sp, m, True)), signed(tail_bias(sp, m, False))])
    table(253, ["Full scene", "All bins", "≥10 frames", "Cold bias", "Hot bias"],
          values, [0, 300, 398, 482, 559], rowh=23, hi=[1,3], size=9.3)
    para(X, 389, "The first two numeric columns give macro MAE in °C. Bias uses all cold or hot test frames. "
         "A positive value means the model predicts temperatures that are too high.", size=9, leading=13,
         color=MID, maxlines=2)
    change = [metric(sp, "both", k) - metric(sp, "plain", k) for sp in SPLITS for k in ("macro_mae", "macro_mae_10")]
    hot = tail_bias("unseen", "both", False)
    para(X, 440, f"For LDS + FDS against plain L1, macro MAE changes by {signed(change[0])}°C with all bins and "
         f"{signed(change[1])}°C with the ten-frame rule at familiar cameras, and by {signed(change[2])}°C and "
         f"{signed(change[3])}°C at unseen sites. There the combined model predicts hot scenes "
         f"{abs(hot):.1f}°C too {'cold' if hot < 0 else 'warm'} on average.", maxlines=4)
    line(X, 502, R, 502)
    title(535, "What if we already know the camera and month?")
    para(X, 558, "For familiar cameras, a seasonal baseline predicts the median training temperature for "
         "that camera and calendar month, falling back to the camera median for sparse months. The metadata "
         "model also knows the day and hour. Neither uses an image.", maxlines=4)
    keys = ("mae","macro_mae","cold_mae","hot_mae")
    values = [["Camera and month", *[fmt(summ["seen", "none", "camera_month_median"][k]) for k in keys]],
              ["Metadata model", *[fmt(summ["seen", "none", "metadata_model"][k]) for k in keys]],
              ["Image only, plain L1", *[fmt(metric("seen","plain",k)) for k in ("mae","macro_mae","cold_mae","hot_mae")]],
              ["Image only, LDS + FDS", *[fmt(metric("seen","both",k)) for k in ("mae","macro_mae","cold_mae","hot_mae")]]]
    table(610, ["Familiar cameras", "MAE", "Macro MAE", "Cold", "Hot"],
          values, [0,282,394,478,559], rowh=19, shade=[0, 1], size=9.1)


def uncertainty_page():
    page(9, "Uncertainty", "How stable are the differences?")
    para(X, 120, "Each entry is the change in error for LDS + FDS relative to plain L1 on full scenes, "
         "in °C. Negative values favor the combined method. Brackets show paired 95% bootstrap intervals.",
         maxlines=3)
    values = []
    for m, name in zip(["mae", "macro_mae", "cold_mae", "hot_mae"], ["MAE", "Macro MAE", "Cold MAE", "Hot MAE"]):
        values.append([name] + [triplet(diff(sp,m)) for sp in SPLITS])
    table(172, ["Change in error", *SPLIT_NAMES], values, [0, 353, 559], rowh=25, hi=[1], size=10)
    para(X, 320, "I resampled whole test sites and, independently, training seeds with replacement 2,000 times. "
         "Each draw uses the same sites and seeds for both models and its occupied temperature bins, so the "
         "intervals cover retraining noise as well as site variation. Differences use unrounded errors.",
         size=9.6, leading=14, maxlines=4, color=MID)
    title(404, "The difficult cases")
    para(X, 428, note["limits"], maxlines=5)
    para(X, 516, "Station readings are imperfect labels. Snow, vegetation and daylight can suggest a season, "
         "yet similar scenes can have very different temperatures. The blocked test asks about missing "
         "weeks in a known archive. It does not establish accuracy on future years.", maxlines=4)
    title(607, "Sources and reproducibility", size=17)
    links = [
        ("Yang et al. (2021). Delving into Deep Imbalanced Regression. ICML.", "https://proceedings.mlr.press/v139/yang21m.html"),
        ("AgeDB-DIR source, commit a6fdc45. MIT license.", "https://github.com/YyzHarry/imbalanced-regression/tree/a6fdc45d45c04e6f5c40f43925bc66e580911084/agedb-dir"),
        ("Mihail et al. (2016). Sky Segmentation in the Wild. WACV.", "https://mvrl.github.io/pdf/mihail2016sky.pdf"),
        ("SkyFinder camera archives, masks and weather metadata. Valdosta State University.", "https://cs.valdosta.edu/~rpmihail/skyfinder/")]
    for i,(name,link) in enumerate(links):
        y = 630+i*17
        text(X, y, f"0{i+1}", 8.4, M, MID)
        text(X+22, y, name, 9, S, TEAL)
        pdf.linkURL(link,(X+21,H-y-2,R,H-y+10),relative=0)
    para(X, 715, "The repository includes the split rules, training code, per-run scores and error tables by camera "
         "and temperature bin. The image encoder stayed frozen throughout.", size=8.9, leading=12, color=MID, maxlines=2)


def main():
    global pdf, note, summ, differences, audit, tot, target, cams, n_sites, n_runs, gap, timing, support_frames
    note = json.loads(Path(__file__).with_name("findings.json").read_text())
    audit = json.loads((DATA/"audit.json").read_text())
    tot = audit["totals"]
    rows = read(DATA/"splits.csv")
    target = np.array([float(r["temp_c"]) for r in rows])
    cams = set(r["camera"] for r in rows)
    n_sites = len({NEIGHBORS.get(c, c) for c in cams})
    n_runs = len(read(ROOT/"runs.csv"))
    gap = int(audit["max_gap_min"])
    timing = {r["group"].split()[0]: r for r in read(ROOT/"timing.csv")}
    support_frames = sum(int(r["frames"]) for r in read(ROOT/"support.csv") if r["split"] != "seen")
    summ = {(r["split"],r["view"],r["method"]):r for r in read(ROOT/"summary.csv")}
    differences = {(r["split"],r["view"],r["method"],r["ref_method"],r["metric"]):r
                   for r in read(ROOT/"deltas.csv")}
    pdf = Canvas("SkyFinder-illustrated.pdf", pagesize=(W,H), pageCompression=1)
    pdf.setTitle("Temperature from a single webcam image")
    pdf.setAuthor("Adam Bekkar")
    pdf.setCreator("SkyFinder study")
    pdf.setSubject("Deep imbalanced regression on SkyFinder")
    for section in [overview, data_page, setup, method_page, results_page, views_page, diagnostic_page, robustness, uncertainty_page]:
        section()
    pdf.save()


if __name__ == "__main__":
    main()
