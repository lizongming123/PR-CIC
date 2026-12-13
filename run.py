"""PR-CIC command line. Run python run.py --help to list the workflows."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser("verify", help="Check the packaged weights, feature cache and splits")
    commands = {
        "prepare": "Build missing cached features from benchmark PDB files",
        "pretrain": "Train the three structural codebooks together",
        "finetune": "Fit affinity regressors on one fold or all five folds",
        "evaluate": "Evaluate one or five folds using FP32 or benchmark batches",
        "predict": "Score one cached complex and export per-site code assignments",
    }
    for task, description in commands.items():
        p = tasks.add_parser(task, help=description, description=description)
        p.add_argument("--dataset", choices=CONFIG["benchmarks"], required=True)
        p.add_argument("--data-dir", type=Path, default=ROOT / "data")
        if task == "prepare":
            p.add_argument("--pdb-dir", type=Path, help="Default: <data-dir>/PDBs")
            continue
        p.add_argument(
            "--device", help="Use cpu or cuda:0. Training and --validation prefer CUDA. Other modes default to CPU."
        )
        p.add_argument(
            "--out", type=Path, help="Output directory. Training requires a new or empty directory."
        )
        p.add_argument("--threads", type=int)
        if task != "pretrain":
            p.add_argument("--fold", type=int, choices=range(5), required=task == "predict")
        if task in ("pretrain", "finetune"):
            p.add_argument("--epochs", type=int, required=True, help="Number of passes for a new run")
            p.add_argument("--batch-size", type=int, default=2)
            p.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
            p.add_argument("--seed", type=int, default=1495810137 if task == "finetune" else 0)
        else:
            p.add_argument(
                "--weights", type=Path, help="Dataset folder containing fold_0, fold_1, ..."
            )
        if task == "finetune":
            p.add_argument("--pretrained", type=Path, help="Path to pretrained_codebooks.pt")
        elif task == "predict":
            p.add_argument("--pdb", required=True, help="Feature filename without .pt")
        elif task == "evaluate":
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--codes", action="store_true", help="Export component and joint IDs")
            mode.add_argument(
                "--validation",
                action="store_true",
                help="Use benchmark batch sizes and CUDA autocast",
            )
    return parser.parse_args()


def settings(task, dataset):
    if task == "pretrain":
        return {**CONFIG["model"], **CONFIG["pretrain"], "pretraining": True}
    if task == "finetune":
        return {**CONFIG["model"], **CONFIG["finetune"], **CONFIG["benchmarks"][dataset]}
    return {"threads": 3}


def resolve(cli):
    task, ds = cli.task, cli.dataset
    validation = getattr(cli, "validation", False)
    params = settings("finetune" if validation else task, ds)
    params.update({key: value for key, value in vars(cli).items() if value is not None})
    a = argparse.Namespace(**params)
    if a.threads < 1 or getattr(a, "epochs", 1) < 1:
        raise ValueError("Threads and epochs must be positive")
    if getattr(a, "batch_size", 1) < 1 or not getattr(a, "lr", 1) > 0:
        raise ValueError("Batch size and learning rate must be positive")
    a.csv = a.data_dir / "splits" / f"{ds}.csv"
    a.processed_dir = a.data_dir / "features"
    if task == "prepare":
        a.pdb_dir = cli.pdb_dir or a.data_dir / "PDBs"
        return a
    weights = ROOT / "checkpoints" / ds
    name = "validation" if validation else task
    if task != "pretrain":
        a.folds = list(range(5)) if cli.fold is None else [cli.fold]
        if cli.fold is not None:
            name += f"_fold{cli.fold}"
    if task == "finetune":
        a.pretrained = cli.pretrained or weights / "pretrained_codebooks.pt"
    elif task in ("predict", "evaluate"):
        a.weights = cli.weights or weights
        if task == "predict":
            if not a.pdb.replace("_", "").replace("-", "").isalnum():
                raise ValueError("Provide a structure ID without directories or extensions")
            name += "_" + a.pdb
            a.codes = True
    a.out_dir = cli.out or ROOT / "runs" / ds / name
    return a


def verify():
    lines = (ROOT / "reference/checksums.sha256").read_text(encoding="ascii").splitlines()
    for line in lines:
        digest, relative = line.split()
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or changed file: {relative}")
    print(f"Verified {len(lines)} files against the release manifest.")


def main():
    cli = parse_args()
    if cli.task == "verify":
        return verify()
    a = resolve(cli)
    # Some Windows Conda builds of NumPy and PyTorch bundle different OpenMP runtimes.
    if os.name == "nt":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(a.threads)

    import torch
    from prcic.data import read_split
    from prcic.evaluate import evaluate, report

    torch.set_num_threads(a.threads)
    frame = None
    if a.task != "predict":
        frame = read_split(a.csv, a.dataset, supervised=a.task != "pretrain")
    if a.task == "prepare":
        from prcic.features import prepare

        prepare(frame, a.pdb_dir, a.processed_dir)
        print(f"Ready: {len(frame)} complexes in {a.processed_dir}")
        return

    training = a.task in ("pretrain", "finetune")
    validation = getattr(a, "validation", False)
    a.device = cli.device or (
        "cuda:0" if (training or validation) and torch.cuda.is_available() else "cpu"
    )
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    if training and a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(
            f"Choose a new --out directory to protect existing results: {a.out_dir}"
        )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{a.task}  {a.dataset}  {a.device}  -> {a.out_dir}", flush=True)
    if a.task == "pretrain":
        from prcic.pretrain import pretrain

        print(pretrain(a, frame))
    elif a.task == "finetune":
        from prcic.finetune import finetune

        report(finetune(a, frame), a.out_dir)
    elif validation:
        from prcic.finetune import replay_validation

        report(replay_validation(a, frame), a.out_dir)
    else:
        torch.set_float32_matmul_precision("highest")
        results = evaluate(a, frame)
        if results is not None:
            report(results, a.out_dir)


if __name__ == "__main__":
    main()
