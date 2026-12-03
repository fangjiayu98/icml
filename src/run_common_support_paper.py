"""Complete the fixed common-support evaluation without editing the forecasting code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import time

from run_single_seed_screen import CRPS, ENV, PYTHON, RELEASE, ROOT

SEEDS = (8011, 8012, 8013)
ARMS = ("full", "query_only", "isotropic", "local_only")
ORDER = ("wiki", "traffic", "taxi", "electricity", "solar", "exchange")
FROZEN = ROOT / "results/frozen/common-support-screen-freeze.json"


@dataclass(frozen=True)
class Trial:
    dataset: str
    arm: str
    seed: int
    period: int

    @property
    def folder(self):
        if self.period:
            return f"common-support-earlier-{self.period}"
        return "common-support-long-screen" if self.arm == "full" else "common-support-validation"

    @property
    def path(self):
        return ROOT / self.folder / f"{self.dataset}-{self.arm}-{self.seed}"


def verify_sources():
    for name, digest in json.loads(FROZEN.read_text())["sources"].items():
        if hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen dependency changed: {name}")


def read(trial):
    report, weights = trial.path.with_suffix(".json"), trial.path.with_suffix(".pt")
    if not report.exists() or not weights.exists() or not weights.stat().st_size:
        return None
    info = json.loads(report.read_text())
    if info["budgets"] != 24 or not info["fixed_test_origin"]:
        raise RuntimeError(f"Protocol mismatch: {report}")
    return info


def trial_list():
    for dataset in ORDER:
        for seed in SEEDS:
            for arm in ARMS:
                yield Trial(dataset, arm, seed, 0)
    for dataset in ORDER:
        for seed in SEEDS:
            for arm in ("full", "query_only"):
                yield Trial(dataset, arm, seed, 1)


def train(trial):
    import torch
    from common_support_law import CommonSupportLaw
    from common_support_validation import SupportControl
    from train_independent_lifting import fit
    verify_sources()
    torch.set_num_threads(1)
    fit(trial.dataset, trial.seed, trial.arm, 24,
        model_type=CommonSupportLaw if trial.arm == "full" else SupportControl,
        output_name=trial.folder, earlier=trial.period, freeze_test_origin=True)


def run(trial):
    logs = ROOT / "common-support-paper-logs"
    log_path = logs / f"{trial.period}-{trial.dataset}-{trial.arm}-{trial.seed}.log"
    command = [PYTHON, __file__, "--fit", trial.dataset, trial.arm,
               str(trial.seed), str(trial.period)]
    for retry in range(2):
        with log_path.open("a") as log:
            proc = subprocess.run(command, cwd=RELEASE, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode == 0 and read(trial) is not None:
            result = read(trial)
            print(trial, f'{result["official"]:.8f}', flush=True)
            return
        if retry == 0 and "out of memory" in log_path.read_text().lower():
            while int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                         "--format=csv,noheader,nounits"]).decode().split()[0]) < 6300:
                time.sleep(10)
            continue
        raise RuntimeError(f"Fit failed. See {log_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", nargs=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    verify_sources()
    if args.fit:
        dataset, arm, seed, period = args.fit
        train(Trial(dataset, arm, int(seed), int(period)))
        return
    trials = list(trial_list())
    pending = [trial for trial in trials if read(trial) is None]
    print(f"{len(trials)-len(pending)}/{len(trials)} complete", flush=True)
    if args.status:
        return
    (ROOT / "common-support-paper-logs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(run, pending):
            pass
    assert all(read(t) is not None for t in trials)
    print("All scheduled matched fits complete.", flush=True)


if __name__ == "__main__":
    main()

