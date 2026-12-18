"""Encode three paired views of SkyFinder with one frozen ImageNet backbone."""
import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torchvision.models import resnet34, ResNet34_Weights

from download import DATA, cameras

SIZE = 160
VIEWS = ("full", "sky", "ground")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FILL = tuple(round(c * 255) for c in MEAN)
VERSION = "resnet34-v1-160-crop09-mask-before-resize"


def crop_box(width, height):
    # Many webcams overlay a timestamp, station name or even the current weather.
    margin = round(height * .09)
    return 0, margin, width, height - margin


def prepare(image, mask):
    """Mask before interpolation so masked pixels cannot bleed into the other view."""
    image = image.convert("RGB")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    box = crop_box(*image.size)
    image = image.crop(box)
    mask = mask.crop(box)
    bg = Image.new("RGB", image.size, FILL)
    views = (image, Image.composite(image, bg, mask), Image.composite(bg, image, mask))
    return np.stack([np.asarray(v.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
                     for v in views])


def decode(archive, entry, mask):
    try:
        with Image.open(io.BytesIO(archive.read(entry))) as im:
            images = prepare(im, mask)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        print(f"Cannot decode {entry}: {e}", flush=True)
        return None
    # Hash visible pixels after cropping, rather than JPEG container metadata.
    key = hashlib.sha256(images[0]).hexdigest()
    return Path(entry).name, key, images


def encoder(device):
    net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.requires_grad_(False)
    return net.eval().to(device)


@torch.inference_mode()
def embed(net, batch, device):
    x = torch.from_numpy(np.stack(batch)).to(device).flatten(0, 1).float().div_(255)
    x = (x - x.new_tensor(MEAN)) / x.new_tensor(STD)
    x = net(x.permute(0, 3, 1, 2))
    out = x.reshape(len(batch), 3, 512).cpu().numpy().astype(np.float16)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite embedding")
    return out


def encode_camera(net, device, cam, out, batch_size=32, workers=4):
    start = time.monotonic()
    with Image.open(DATA / "masks" / f"{cam}.png") as f:
        mask = f.convert("1")
    usable = mask.crop(crop_box(*mask.size))
    if usable.getextrema() != (0, 255):
        print(f"{cam}: mask missing one region, excluded", flush=True)
        return
    names, hashes, features = [], [], []
    with ZipFile(DATA / "zips" / f"{cam}.zip") as z, ThreadPoolExecutor(workers) as pool:
        entries = sorted(e for e in z.namelist() if e.lower().endswith(".jpg"))
        for offset in range(0, len(entries), batch_size * 3):
            chunk = entries[offset:offset + batch_size * 3]
            batch = []
            for sample in pool.map(lambda e: decode(z, e, mask), chunk):
                if sample is None:
                    continue
                name, key, images = sample
                names.append(name)
                hashes.append(key)
                batch.append(images)
                if len(batch) == batch_size:
                    features.append(embed(net, batch, device))
                    batch = []
            if batch:
                features.append(embed(net, batch, device))
    if not names or len(names) != len(set(names)):
        raise ValueError(f"{cam}: empty archive or duplicate names")
    matrix = np.concatenate(features)
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, name=names, hash=hashes, version=VERSION, n_jpg=len(entries),
                 **{v: matrix[:, i] for i, v in enumerate(VIEWS)})
    tmp.replace(out)
    print(f"{cam}: {len(names)}/{len(entries)} frames in {time.monotonic()-start:.1f}s",
          flush=True)


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cameras", nargs="+", choices=list(cameras()))
    p.add_argument("--device", default=default_device())
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--watch", action="store_true", help="Process each ZIP when complete")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    net = encoder(args.device)
    print(f"Encoding on {args.device}", flush=True)
    dest = DATA / "features"
    dest.mkdir(parents=True, exist_ok=True)
    pending = {k: v for k, v in cameras().items() if not args.cameras or k in args.cameras}
    while pending:
        for cam, size in sorted(pending.items(), key=lambda item: item[1]):
            out = dest / f"{cam}.npz"
            if out.exists() and not args.force:
                with np.load(out) as d:
                    if str(d["version"]) != VERSION:
                        raise ValueError("Feature version changed. Run extract.py --force.")
            else:
                z = DATA / "zips" / f"{cam}.zip"
                if not z.exists() or z.stat().st_size != size:
                    continue
                encode_camera(net, args.device, cam, out, args.batch_size, args.workers)
            del pending[cam]
        if pending:
            if not args.watch:
                raise SystemExit(f"Incomplete archives: {list(pending)}")
            time.sleep(15)


if __name__ == "__main__":
    main()
