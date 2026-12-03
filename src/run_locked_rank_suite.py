"""Run the predetermined experiment suite for the locked rank-forecast release."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "innovation_transport"
DATASETS = ("traffic", "electricity", "solar", "exchange", "wiki", "taxi")
WIDE = DATASETS[:4]
SEEDS = (8011, 8012, 8013)
ABLATIONS = (
    ("consensus-anchor", "anchor", "consensus", None),
    ("consensus-fixed-feedback", "fixed-feedback", "consensus", None),
    ("consensus-aging-smooth", "aging-smooth", "consensus", None),
    ("temporal-average-aging-consensus", "aging-consensus", "temporal-average", None),
    ("fixed-recency-aging-consensus", "aging-consensus", "consensus", "fixed-recency"),
    ("no-overlap-aging-consensus", "aging-consensus", "consensus", "no-overlap"),
)
MODEL = ("consensus-aging-consensus", "aging-consensus", "consensus", None)


def cases():
    for scope in ("official", "development", "wide"):
        panel = WIDE if scope == "wide" else DATASETS
        variants = (MODEL, *ABLATIONS) if scope == "official" else (MODEL, ABLATIONS[0])
        for seed, variant, dataset in product(SEEDS, variants, panel):
            tag, arm, temporal, component = variant
            stem = f"rank-gap-{tag}-{scope}-{dataset}-{seed}"
            args = [sys.executable, "recent/train_rank_gap_forecast.py", dataset, "--seed", str(seed),
                    "--dense", "--trust", "--arm", arm, "--temporal-shape", temporal]
            if scope == "official":
                args.append("--formal")
            elif scope == "wide":
                args.append("--wide")
            if component:
                args.extend(("--component-ablation", component))
            yield stem, args


def run_case(spec):
    stem, args = spec
    if all((OUT / f"{stem}.{ext}").is_file() for ext in ("json", "pt")):
        return stem, 0
    with (OUT / f"{stem}.log").open("w") as log:
        rc = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, OPENBLAS_NUM_THREADS="1",
                                     PYTHONDONTWRITEBYTECODE="1")).returncode
    return stem, rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    specs = list(cases())
    print(f"Training suite contains {len(specs)} fits", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed(pool.submit(run_case, case) for case in specs):
            stem, code = future.result()
            print(stem, code, flush=True)
            if code:
                failures.append(stem)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))
