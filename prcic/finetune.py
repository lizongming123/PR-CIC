"""Fine-tune one pretrained backbone independently on each benchmark fold."""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import PRADataset, collate, move
from .evaluate import checkpoint_name, load_fold, metrics, save_predictions
from .model import PRCIC, load_for_finetuning, read_checkpoint


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def precision(args):
    device = torch.device(args.device)
    dtype = None
    if device.type == "cuda" and getattr(args, "amp", True):
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if args.amp_dtype != "auto":
            dtype = getattr(torch, args.amp_dtype)
    return device, dtype


def _loader(frame, args, device, train):
    # PRA310 uses a single forward pass for the entire validation fold.
    batch_size = args.batch_size if train else (args.eval_batch_size or len(frame))
    return DataLoader(
        PRADataset(frame, args.processed_dir),
        batch_size=batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate,
    )


@torch.inference_mode()
def _validate(model, loader, device, dtype):
    model.eval()
    labels, predictions = [], []
    for protein, rna, y, _ in loader:
        labels.append(y)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            pred = model(move(protein, device), move(rna, device))
        predictions.append(pred.float().cpu())
    output = torch.cat(predictions).numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("Nonfinite affinity prediction")
    return metrics(torch.cat(labels).numpy(), output), output


def _fit_fold(args, frame, fold, checkpoint, device, dtype):
    seed_all(args.seed)
    split = frame[f"fold_{fold}"]
    train_loader = _loader(frame[split == "train"], args, device, True)
    val_loader = _loader(frame[split == "val"], args, device, False)
    model = PRCIC(args, args.mlp_hidden).to(device)
    load_for_finetuning(model, checkpoint)
    codes = [model.protein_vq.codebook, model.rna_vq.codebook, model.complex_vq.codebook]
    if any(code.requires_grad for code in codes):
        raise RuntimeError("Expected three frozen codebooks")
    frozen = [code.detach().clone() for code in codes]

    parameters = model.trainable_parameters()
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    for _ in range(args.epochs):
        for protein, rna, y, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                pred = model(move(protein, device), move(rna, device))
                loss = F.mse_loss(pred, y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite affinity loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()

    if any(not torch.equal(before, after) for before, after in zip(frozen, codes)):
        raise RuntimeError("Frozen codebook changed")
    path = args.out_dir / f"fold_{fold}" / checkpoint_name(args.dataset, fold)
    path.parent.mkdir(parents=True)
    weights = dict(
        dataset=args.dataset,
        fold=fold,
        model_args=model.model_args,
        mlp_hidden=args.mlp_hidden,
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    temporary = path.with_suffix(".pt.tmp")
    torch.save(weights, temporary)
    temporary.replace(path)
    scores, _ = _validate(model, val_loader, device, dtype)
    return dict(fold=fold, **scores)


def finetune(args, frame):
    """Fit new affinity regressors from a shared structural backbone."""
    device, dtype = precision(args)
    checkpoint = read_checkpoint(args.pretrained)
    if checkpoint["dataset"] != args.dataset:
        raise ValueError(f"Expected {args.dataset} pretraining weights")
    rows = []
    for fold in args.folds:
        rows.append(_fit_fold(args, frame, fold, checkpoint, device, dtype))
        print(f"{args.dataset}  fold {fold}  RMSE={rows[-1]['rmse']:.5f}", flush=True)
    return pd.DataFrame(rows)


def replay_validation(args, frame):
    """Evaluate the supplied weights with benchmark batching and precision."""
    device, dtype = precision(args)
    rows, predictions = [], []
    for fold in args.folds:
        model = load_fold(args, fold)
        subset = frame[frame[f"fold_{fold}"] == "val"]
        loader = _loader(subset, args, device, False)
        scores, values = _validate(model, loader, device, dtype)
        rows.append(dict(fold=fold, **scores))
        predictions.extend(
            (pid, fold, target, float(value))
            for pid, target, value in zip(
                loader.dataset.ids, loader.dataset.targets, values, strict=True
            )
        )
        print(f"{args.dataset}  fold {fold}  RMSE={scores['rmse']:.5f}", flush=True)
    save_predictions(predictions, args.out_dir)
    return pd.DataFrame(rows)
