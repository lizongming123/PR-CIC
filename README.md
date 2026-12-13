# PR-CIC

Predict protein–RNA binding free energy (ΔG, kcal/mol) with PR-CIC.

## Quick start

Use Python 3.11 or 3.12. The GPU experiments used an NVIDIA GeForce RTX 4090 D.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python run.py --help
```

Place the feature cache in `data/features/`, the split CSVs in `data/splits/`, and the weights in `checkpoints/`. The repository contains source code only. See the [file list](reference/checksums.sha256) for exact paths.

```bash
python run.py verify
python run.py predict --dataset PRA201 --fold 4 --pdb 1M8Y --device cuda:0
python run.py evaluate --dataset PRA310 --validation --device cuda:0
```

For CPU use, skip the first install command and replace `cuda:0` with `cpu`. Outputs go to `runs/`.
