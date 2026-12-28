"""Offline checks. Use --inputs to verify the two study CSVs as well."""
from pathlib import Path
import hashlib
import json
import argparse
import torch
import run_paper_multihorizon_batch as batch
import run_paper_popular_models_20261024 as popular
import run_paper_four_horizon_ablation_20261024 as ab

root = Path(__file__).resolve().parent

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", action="store_true")
    args = parser.parse_args()
    files = json.loads((root / "SOURCE_MANIFEST.json").read_text("utf8"))
    for item in files:
        path = root / item["name"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path))
    caches = list(root.rglob("gfs_*.json"))
    require(len(caches) >= 74, "Incomplete GFS cache")
    for path in caches:
        hourly = json.loads(path.read_text("utf8"))["hourly"]
        require(len(hourly["time"]) > 0 and all(len(v) == len(hourly["time"]) for v in hourly.values()), str(path))
    print("Manifest and GFS files checked:", len(files), len(caches))
    torch.manual_seed(42)
    with torch.no_grad():
        for h in batch.HORIZONS:
            names = ("gru","timemixer","mt_timemixer") + popular.DEFAULT_MODELS
            for name in names:
                factory = popular.make_model if name in popular.DEFAULT_MODELS else batch.make_neural
                out = factory(name,h).eval()(torch.zeros(2,168,12))
                require(tuple(out.shape) == (2,h,3) and torch.isfinite(out).all(), name)
            print(h, "h model checks on synthetic input:", len(names))
    if args.inputs:
        for path, expected in [(batch.MAIN_CSV,"d00f3e0d14dcc13ba6e1a1e57f1157bbeee77afe45b6b19aee77a64eb1b44afb"),
                               (batch.MAIN_DATED,"c8062476ec089ec9e641b57ee7d247f12182fcc8d1ca654c17909708c0c1d3a6")]:
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,str(path))
        data, frame = ab.load_prevalidation_data()
        weather = ab.read_weather_cache(data["dates"],96)
        require(set(weather) == {2,3,4,5}, "Missing weather lead")
        print("Study CSV hashes, aligned records and GFS day 2-5 checked.")
    print("Checks passed. No accuracy metrics computed.")

if __name__ == "__main__":
    main()
