"""Fetch the public SkyFinder files, leaving the original camera archives intact."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess

DATA = Path("data")
BASE = "https://cs.valdosta.edu/~rpmihail/skyfinder/"
CSV_HASH = "38724e141058dea0b013723642e5605694e4807784f892f9ef57bc8782ee4c93"


def cameras():
    with Path(__file__).with_name("cameras.csv").open() as f:
        return {row["camera"]: int(row["zip_bytes"]) for row in csv.DictReader(f)}


def fetch(url, path, size=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and (path.stat().st_size == size if size else path.stat().st_size > 0):
        return
    subprocess.run(["curl", "-fLsS", "--retry", "4", "--connect-timeout", "25",
                    "--speed-time", "120", "--speed-limit", "1500", "-C", "-",
                    "-o", str(path), BASE + url], check=True)
    if size and path.stat().st_size != size:
        raise ValueError(f"Incomplete file: {path}. Rerun download.py to resume.")


def download(camera_item):
    cam, size = camera_item
    fetch(f"Masks/{cam}.png", DATA / "masks" / f"{cam}.png")
    fetch(f"images/{cam}.zip", DATA / "zips" / f"{cam}.zip", size)
    print(f"{cam} ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", default=5, type=int)
    parser.add_argument("--cameras", nargs="+", choices=sorted(cameras()))
    args = parser.parse_args()
    meta = DATA / "complete_table_with_mcr.csv"
    fetch("analysis/" + meta.name, meta, 92389332)
    if sha256(meta.read_bytes()).hexdigest() != CSV_HASH:
        raise ValueError("Metadata checksum changed. Check the SkyFinder release.")
    selected = [(cam, size) for cam, size in cameras().items()
                if not args.cameras or cam in args.cameras]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(download, sorted(selected, key=lambda x: x[1])))
