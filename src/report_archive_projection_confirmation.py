"""Report paired historical performance of the probability-supervision experiment."""
import json
from statistics import mean

from report_archive_adaptive_pilot import CHART, ROOT, SPLITS

SEEDS = (8011, 8012, 8013)
ARMS = ("archive-native", "archive-score-projection")


def read(dataset, offset, seed, rule):
    name = f"{CHART}-{dataset}-{seed}-offset-{offset}-timepre-rule-{rule}.json"
    path = ROOT/name
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    assert result["dataset"] == dataset and result["seed"] == seed
    assert result["earlier"] == offset and result["transport_rule"] == rule
    assert result["observation_set"] == "timepre"
    return result


def main():
    report = {}
    for dataset, offset in SPLITS.items():
        test, val = {}, {}
        for seed in SEEDS:
            pair = [read(dataset, offset, seed, rule) for rule in ARMS]
            if any(x is None for x in pair):
                continue
            test[seed] = [x["test"]["iid100"] for x in pair]
            val[seed] = [x["validation"] for x in pair]
        a,b = (mean(x) for x in zip(*test.values()))
        wins = sum(projection < native for native,projection in test.values())
        report[dataset] = dict(earlier=offset, test=test, validation=val,
                               averages=[a,b], paired_wins=wins)
        print(dataset, len(test), f"{a:.7f}", f"{b:.7f}", wins)
    (ROOT/"archive-projection-confirmation.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
