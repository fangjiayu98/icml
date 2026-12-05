# CommonSupport

This repository contains the implementation, trained checkpoints, and experimental results for CommonSupport.

## Included artifacts

- `common-support-long-screen/`: CommonSupport checkpoints for six datasets and three seeds.
- `common-support-validation/`: receiver-only, isotropic, and local-only control checkpoints.
- `common-support-reviewer-controls/`: matched control checkpoints used in the experiments.
- `results/frozen/`: experiment summaries reported in the paper.
- `common-support-paper-scores/`: per-origin evaluation scores.
- `src/`: model, evaluation, calibration, and plotting code.

## Environment

Python 3.12 and a CUDA-capable PyTorch installation are recommended. CPU evaluation is supported but slower.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduction

Linux/macOS:

```bash
./run_all.sh
```

Windows PowerShell:

```powershell
.\run_all.ps1
```

The command evaluates the trained models and writes the reproduced results to `results/reproduced/`.

Optional arguments:

```bash
./run_all.sh --datasets traffic electricity --seeds 8011
./run_all.sh --skip-supplement
./run_all.sh --skip-paper-scores
```
