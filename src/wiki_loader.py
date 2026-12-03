"""Stream the identical locked dataset and restrict channels before stacking."""
from collections import deque
from functools import cache
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from gluonts.dataset.multivariate_grouper import MultivariateGrouper

from curve_clock import ROOT, SPEC, load_data


@cache
def period(value, freq):
    return pd.Period(value, freq=freq)


def collect(bundle, name, channels, freq):
    cap = min(channels, 2000)
    keep = deque(maxlen=cap)
    boundaries = []
    first = None
    last = None
    count = 0
    for member in bundle:
        if not member.isfile() or name not in Path(member.name).parts or Path(member.name).name.startswith("."):
            continue
        with bundle.extractfile(member) as source:
            for line in source:
                if not line.strip():
                    continue
                raw = json.loads(line)
                start = period(raw["start"], freq)
                end = start + len(raw["target"]) - 1
                first = start if first is None else min(first, start)
                last = end if last is None else max(last, end)
                if count % channels >= channels - cap:
                    keep.append({"start": start, "target": np.asarray(raw["target"], dtype=np.float32)})
                count += 1
                if count % channels == 0:
                    assert len(keep) == cap
                    boundaries.append(list(keep))
                    keep.clear()
    assert count % channels == 0
    return first, last, boundaries


def streamed(dataset, context, return_origins=False):
    if dataset not in ("traffic", "wiki"):
        return load_data(dataset, context, return_origins)
    identifier, horizon, channels = SPEC[dataset]
    freq = "D" if dataset == "wiki" else "h"
    target = Path(__file__).with_name(f"{dataset}-payload-{context}.npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as payload:
            return payload["train"], payload["blocks"], horizon, period(payload["start"].item(), freq), [period(x, freq) for x in payload["dates"]]
    archive = ROOT / "recent/path_geometry_data" / f"{identifier}.tgz"
    with tarfile.open(archive, "r|gz") as bundle:
        start, end, (rows,) = collect(bundle, "train", channels, freq)
    with tarfile.open(archive, "r|gz") as bundle:
        test_start, _, windows = collect(bundle, "test", channels, freq)
    assert len(windows) == (5 if dataset == "wiki" else 7)
    aligner = MultivariateGrouper(max_target_dim=min(channels, 2000))
    aligner.first_timestamp, aligner.last_timestamp = start, end
    train = np.vstack([aligner._align_data_entry(row) for row in rows])
    aligner.first_timestamp = test_start
    dates, blocks = [], []
    for window in windows:
        aligned = np.vstack([aligner._left_pad_data(row) for row in window])
        dates.append(test_start + aligned.shape[1] - horizon)
        blocks.append(aligned[:, -(context + horizon):].copy())
    assert dates[0] >= start + train.shape[1]
    assert all((b-a).n == horizon for a, b in zip(dates, dates[1:]))
    stacked = np.stack(blocks)
    assert np.isfinite(train).all() and np.isfinite(stacked).all()
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, train=train, blocks=stacked, start=str(start), dates=[str(x) for x in dates])
    tmp.replace(target)
    return train, stacked, horizon, start, dates
