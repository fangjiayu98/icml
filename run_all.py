"""One-command evaluation of the frozen CommonSupport release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUTPUT = ROOT / "results/reproduced"
sys.path.insert(0, str(SRC))
os.environ["COMMONSUPPORT_ROOT"] = str(ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DATASETS = ("wiki", "traffic", "taxi", "electricity", "solar", "exchange")
SEEDS = (8011, 8012, 8013)


def verify_manifest():
    manifest = json.loads((ROOT / "MANIFEST.sha256.json").read_text())
    errors = []
    for relative, expected in manifest.items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            errors.append(f"mismatch: {relative}")
    if errors:
        raise RuntimeError("Release verification failed:\n" + "\n".join(errors[:20]))
    print(f"Verified {len(manifest)} frozen files.", flush=True)


def checkpoint_inventory():
    inventory = {
        "full": sorted((ROOT / "common-support-long-screen").glob("*.pt")),
        "internal_controls": sorted((ROOT / "common-support-validation").glob("*.pt")),
        "matched_controls": sorted((ROOT / "common-support-reviewer-controls").glob("*.pt")),
    }
    expected = {"full": 18, "internal_controls": 54, "matched_controls": 72}
    for name, files in inventory.items():
        if len(files) != expected[name]:
            raise RuntimeError(f"{name}: expected {expected[name]} checkpoints, found {len(files)}")
    print("Checkpoint inventory: 18 full + 54 internal controls + 72 matched controls.", flush=True)


def evaluate_paper_scores(datasets, seeds):
    import score_common_support_paper as scoring

    destination = OUTPUT / "paper_scores"
    destination.mkdir(parents=True, exist_ok=True)
    scoring.DEST = destination
    for dataset in datasets:
        for seed in seeds:
            scoring.score_group(dataset, seed, 0)


def evaluate_supplement(datasets, seeds):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    import audit_common_support_calibration as calibration
    calibration.HERE = OUTPUT
    calibration.ORDER = tuple(datasets)
    calibration.SEEDS = tuple(seeds)
    calibration.main()

    import audit_common_support_compatibility as compatibility
    compatibility.HERE = OUTPUT
    compatibility.ORDER = tuple(datasets)
    compatibility.SEEDS = tuple(seeds)
    compatibility.main()

    import audit_common_support_continuous_angle as angle
    angle.HERE = OUTPUT
    angle.evaluate()

    import audit_common_support_known_law as controlled
    controlled.HERE = OUTPUT
    controlled.evaluate()


def copy_frozen_summaries():
    target = OUTPUT / "original_frozen_results"
    target.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "results/frozen").glob("*.json"):
        shutil.copy2(source, target / source.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-paper-scores", action="store_true")
    parser.add_argument("--skip-supplement", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()

    verify_manifest()
    checkpoint_inventory()
    if args.verify_only:
        return
    copy_frozen_summaries()
    if not args.skip_paper_scores:
        evaluate_paper_scores(args.datasets, args.seeds)
    if not args.skip_supplement:
        evaluate_supplement(args.datasets, args.seeds)
    print(f"All requested frozen-model results are in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
