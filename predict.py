"""Predict temperature for a local SkyFinder frame using a saved regression head."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from extract import VIEWS, default_device, prepare, encoder, embed
from train import load_predictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--mask", type=Path, help="Required for sky or ground models")
    p.add_argument("--device", default=default_device())
    args = p.parse_args()
    signature = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["signature"]
    view = json.loads(signature)["run"].split("_")[1]
    if view != "full" and args.mask is None:
        p.error(f"Supply the camera's --mask for a {view} view.")
    with Image.open(args.image) as image:
        mask = Image.new("1", image.size, 1)
        if args.mask is not None:
            with Image.open(args.mask) as f:
                mask = f.convert("1")
        sample = prepare(image, mask)
    net = encoder(args.device)
    features = embed(net, [sample], args.device)
    with torch.inference_mode():
        y = load_predictor(args.checkpoint)(torch.from_numpy(features[:, VIEWS.index(view)]))
    print(f"{y.item():.2f} °C")


if __name__ == "__main__":
    main()
