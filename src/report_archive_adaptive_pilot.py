"""Check exact pairing and summarize candidate adaptation on historical windows."""
import json
from pathlib import Path

ROOT = Path("results/innovation_transport")
CHART = "predictive-spectrum-control"
SPLITS = {"traffic": 12, "electricity": 12, "solar": 20, "exchange": 16, "wiki": 7, "taxi": 20}
ARMS = ("archive-translate", "archive-capacity", "archive-adaptive")


def main():
    rows = {}
    for dataset, offset in SPLITS.items():
        arms = {}
        for rule in ARMS:
            name = f"{CHART}-{dataset}-8011-offset-{offset}-timepre-rule-{rule}"
            file = ROOT/f"{name}.json"
            if not file.is_file():
                continue
            row = json.loads(file.read_text())
            assert row["dataset"] == dataset and row["earlier"] == offset
            assert row["seed"] == 8011 and row["observation_set"] == "timepre"
            arms[rule] = dict(test=row["test"], validation=row["validation"], epoch=row["epoch"])
        rows[dataset] = arms
        label = ("%.7f" for _ in range(len(arms)))
        print(dataset, f"{len(arms)}/3",
              *(fmt % arms[rule]["test"]["iid100"] for fmt, rule in zip(label, arms)))
    (ROOT/"archive-adaptive-pilot-report.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
