"""Shared paths and dataset constants for CommonSupport experiments."""
import os
from pathlib import Path
import sys

ROOT=Path(os.environ.get("COMMONSUPPORT_ROOT",Path(__file__).resolve().parent.parent)).resolve()
REPO=ROOT
RELEASE=ROOT
PYTHON=Path(sys.executable)
CRPS={'wiki':.0614,'taxi':.1688,'traffic':.0589,'electricity':.0315,'solar':.3730,'exchange':.0072}
ENV=dict(os.environ,PYTHONPATH=str(ROOT/'src'),COMMONSUPPORT_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE='1',
         PYTHONWARNINGS='ignore',OPENBLAS_NUM_THREADS='1')
