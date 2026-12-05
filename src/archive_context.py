"""Shared archive paths and chronological dataset splits."""

from functools import lru_cache
import os
from pathlib import Path

from innovation_transport import create_history, create_model


ROOT = Path(
    os.environ.get("COMMONSUPPORT_ROOT", Path(__file__).resolve().parent.parent)
).resolve()
CHART = "predictive-spectrum-control"
SPLITS = {
    "traffic": 12,
    "electricity": 12,
    "solar": 20,
    "exchange": 16,
    "wiki": 7,
    "taxi": 20,
}
LATER = {
    "traffic": 5,
    "electricity": 5,
    "solar": 13,
    "exchange": 11,
    "wiki": 2,
    "taxi": 13,
}


@lru_cache(maxsize=6)
def load_pair(dataset):
    """Load the original and immediately following chronological panels."""
    original = create_history(dataset, "cpu", SPLITS[dataset], CHART, "timepre")
    later = create_history(dataset, "cpu", LATER[dataset], CHART, "timepre")
    return original, later
