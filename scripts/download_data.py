"""Download pinned public datasets, checking the upstream SHA-256 for each split."""
import hashlib
import argparse
import tomllib
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-sst2", action="store_true", help="Include the legacy SST-2 pilot")
    args = parser.parse_args()
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504])))
    config = tomllib.loads(Path("configs/datasets.toml").read_text())
    for name, spec in config["datasets"].items():
        if name == "sst2" and not args.include_sst2:
            continue
        root = Path("data/raw") / name
        root.mkdir(parents=True, exist_ok=True)
        base = f"{spec['repo']}/revision/{spec['revision']}"
        response = session.get(f"https://huggingface.co/api/datasets/{base}?blobs=true", timeout=30)
        response.raise_for_status()
        for entry in response.json()["siblings"]:
            path = entry["rfilename"]
            if not path.endswith(".parquet") and path != "README.md":
                continue
            target = root / Path(path).name
            digest = entry.get("lfs", {}).get("sha256")
            if digest and target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
                continue
            print(name, path, flush=True)
            url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{path}"
            result = session.get(url + "?download=true", timeout=90)
            result.raise_for_status()
            if path.endswith(".parquet") and hashlib.sha256(result.content).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {path}")
            target.write_bytes(result.content)


if __name__ == "__main__":
    main()
