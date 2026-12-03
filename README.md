# CommonSupport frozen experiment release

This archive contains the final frozen CommonSupport models and the experiment artifacts used by the paper. It intentionally excludes earlier-cutoff models, screening runs, intermediate checkpoints, incomplete controls, and training logs.

## Included artifacts

- `common-support-long-screen/`: final CommonSupport checkpoints and reports for six datasets and three seeds (18 checkpoints).
- `common-support-validation/`: final receiver-only, isotropic, and local-only checkpoints (54 checkpoints).
- `common-support-reviewer-controls/`: final Energy-I, Energy-query, spectrum-rotated, and direct-overlap checkpoints (72 checkpoints).
- `results/frozen/`: immutable experiment summaries produced from the frozen models.
- `common-support-paper-scores/`: per-origin joint, marginal, coverage, variogram, and event scores for the final evaluation panel.
- `recent/`: the exact official dataset archives used by the frozen evaluation.
- `src/`: the model, evaluation, controlled-law, calibration, and plotting code used for the reported results.
- `MANIFEST.sha256.json`: byte sizes and SHA-256 hashes for every frozen artifact.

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

## One-command reproduction

Linux/macOS:

```bash
./run_all.sh
```

Windows PowerShell:

```powershell
.\run_all.ps1
```

The default command verifies all hashes, checks the checkpoint inventory, recomputes the frozen main-model scores, and reruns the fixed-model calibration, compatibility, continuous-angle, and controlled-law analyses. New outputs are written to `results/reproduced/`; original frozen results are never overwritten.

Useful options:

```bash
./run_all.sh --verify-only
./run_all.sh --datasets traffic electricity --seeds 8011
./run_all.sh --skip-supplement
./run_all.sh --skip-paper-scores
```

No command in this release retrains a model. The checkpoints are loaded with `weights_only=True`, and the official test archive remains fixed at the first test origin, matching the reported evaluation protocol.
