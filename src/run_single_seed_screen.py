"""Qualify entire generators before any controls or additional seeds."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(os.environ.get("COMMONSUPPORT_ROOT",Path(__file__).resolve().parent.parent)).resolve()
REPO=ROOT
RELEASE=ROOT
PYTHON=Path(sys.executable)
CRPS={'wiki':.0614,'taxi':.1688,'traffic':.0589,'electricity':.0315,'solar':.3730,'exchange':.0072}
ENV=dict(os.environ,PYTHONPATH=str(ROOT/'src'),COMMONSUPPORT_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE='1',
         PYTHONWARNINGS='ignore',OPENBLAS_NUM_THREADS='1')


def read_score(folder,dataset):
    artifact=ROOT/folder/f'{dataset}-full-8011.json'
    if not artifact.is_file():
        return None
    try:
        return float(json.loads(artifact.read_text())['official'])
    except (OSError,ValueError,KeyError):
        return None


def report(dataset,score):
    passed=score<CRPS[dataset]
    print(dataset,'PASS' if passed else 'FAIL',f'{score:.8f}',f'{CRPS[dataset]:.5f}',flush=True)
    return passed


def screen(entry,folder,wait_wiki):
    for dataset in CRPS:
        score=read_score(folder,dataset)
        if dataset=='wiki' and wait_wiki:
            deadline=time.monotonic()+1200
            while score is None and time.monotonic()<deadline:
                time.sleep(5.)
                score=read_score(folder,dataset)
        if score is None:
            with (ROOT/f'{folder}-{dataset}.log').open('a') as stream:
                subprocess.run([PYTHON,ROOT/entry,dataset],cwd=RELEASE,env=ENV,
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            score=read_score(folder,dataset)
        if score is None:
            raise RuntimeError(f'No completed score for {dataset}')
        if not report(dataset,score):
            return False
    print('QUALIFIED: 6/6. Separate review of algorithmic novelty is still required.',flush=True)
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('entry')
    parser.add_argument('folder')
    parser.add_argument('--wait-wiki',action='store_true')
    args=parser.parse_args()
    screen(args.entry,args.folder,args.wait_wiki)

