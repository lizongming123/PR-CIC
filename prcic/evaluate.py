"""Single-complex inference and unweighted cross-validation statistics."""

import math
from argparse import Namespace

import torch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .data import label_col, load_structure, move, pad_graphs
from .model import PRCIC

METRICS = ("mse", "rmse", "mae", "pcc", "scc")


def metrics(y, p):
    """Compute sample-level scores on a complete split, in double precision."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    error = y - p
    mse = float(np.mean(error**2))
    pcc = scc = math.nan
    if len(y) > 1 and y.std() > 1e-12 and p.std() > 1e-12:
        pcc = float(pearsonr(y, p).statistic)
        scc = float(spearmanr(y, p).statistic)
    mae = float(np.mean(np.abs(error)))
    return dict(n=len(y), mse=mse, rmse=math.sqrt(mse), mae=mae, pcc=pcc, scc=scc)


def checkpoint_name(dataset, fold):
    return f"{dataset.lower()}_fold_{fold}.pt"


def load_fold(args, fold):
    """Load a complete affinity regressor and reject mismatched folds."""
    path = args.weights / f"fold_{fold}" / checkpoint_name(args.dataset, fold)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["dataset"] != args.dataset or state["fold"] != fold:
        raise ValueError(f"Incompatible dataset or fold in {path}")
    model = PRCIC(Namespace(**state["model_args"]), mlp_hidden=state["mlp_hidden"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(args.device).eval()


@torch.inference_mode()
def predict_one(model, path, device):
    entry = load_structure(path)
    p, r = entry["protein"], entry["rna"]
    score = model(move(pad_graphs([p]), device), move(pad_graphs([r]), device)).item()
    n, m = len(p["aa"]), len(r["nt"])
    branch = torch.cat([model.protein_vq_index[0, :n], model.rna_vq_index[0, :m]])
    joint = model.complex_vq_index[0, : n + m]
    if (
        not math.isfinite(score)
        or len(branch) != len(joint)
        or (joint < 0).any()
        or (branch < 0).any()
    ):
        raise RuntimeError(f"Invalid score or missing prototype assignment in {path}")
    return score, n, branch.tolist(), joint.tolist()


def evaluate(args, frame=None):
    """With no split table, predict one ID without reading affinity labels."""
    summary, predictions, codes = [], [], []
    for fold in args.folds:
        model = load_fold(args, fold)
        if frame is None:
            targets = {args.pdb: None}
        else:
            subset = frame[frame[f"fold_{fold}"] == "val"]
            targets = dict(zip(subset["PDB"], subset[label_col(frame)]))
        scores = []
        for pid, target in targets.items():
            path = args.processed_dir / f"{pid}.pt"
            value, n, component, joint = predict_one(model, path, args.device)
            scores.append(value)
            predictions.append((pid, fold, target, value))
            if args.codes:
                codes.extend(
                    (pid, fold, i, "protein" if i < n else "rna", c, j)
                    for i, (c, j) in enumerate(zip(component, joint, strict=True))
                )
        if frame is None:
            print(f"{args.pdb}  fold {fold}  predicted dG = {value:.6f} kcal/mol")
        else:
            row = metrics(list(targets.values()), scores)
            summary.append(dict(fold=fold, **row))
            print(
                f"{args.dataset}  fold {fold}  n={len(scores)}  RMSE={row['rmse']:.5f}", flush=True
            )

    save_predictions(predictions, args.out_dir)
    if args.codes:
        columns = ["pdb", "fold", "node_index", "kind", "component_id", "joint_id"]
        pd.DataFrame(codes, columns=columns).to_csv(args.out_dir / "codes.csv", index=False)
    if summary:
        return pd.DataFrame(summary)


def save_predictions(rows, output):
    columns = ["pdb", "fold", "observed_dG", "predicted_dG"]
    pd.DataFrame(rows, columns=columns).to_csv(output / "predictions.csv", index=False)


def report(table, output):
    """Give each fold the same weight, even if validation sizes differ."""
    table.to_csv(output / "fold_metrics.csv", index=False)
    scores = table[list(METRICS)].mean(skipna=False)
    scores.to_frame().T.to_csv(output / "mean_metrics.csv", index=False)
    print(
        f"Mean over {len(table)} fold(s)   " + "   ".join(f"{k}={v:.6f}" for k, v in scores.items())
    )
