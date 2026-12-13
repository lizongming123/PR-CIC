"""Fixed folds, structure cache and variable-length molecular batches."""

from enum import IntEnum
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

SCHEMA = "rich8_branch_then_joint_v1"
AA_UNK = 20
NUM_AA_TYPES, NUM_NT_TYPES = 22, 6


class ProtPoint(IntEnum):
    N = 0
    CA = 1
    C = 2
    O = 3
    CB = 4
    SC_CENTER = 5
    SC_FUNC1 = 6
    SC_FUNC2 = 7


class RNAPoint(IntEnum):
    P = 0
    OP1 = 1
    OP2 = 2
    C4 = 3
    C1 = 4
    N = 5
    BASE_CENTER = 6
    BASE_EDGE = 7


NUM_PROT_POINTS, NUM_RNA_POINTS = len(ProtPoint), len(RNAPoint)


def label_col(frame):
    for key in ("△G(kcal/mol)", "ΔG(kcal/mol)", "dG", "DG", "label"):
        if key in frame:
            return key
    raise ValueError("Missing binding free energy column")


def read_split(path, dataset, *, supervised=True):
    """Enforce the published splits. Pretraining needs only structure IDs."""
    frame = pd.read_csv(path, dtype={"PDB": str}, usecols=None if supervised else ["PDB"])
    ids = frame["PDB"].str.strip()
    if (
        len(ids) != int(dataset[3:])
        or ids.duplicated().any()
        or not ids.str.fullmatch(r"[a-zA-Z0-9_-]+", na=False).all()
    ):
        raise ValueError(f"Expected {dataset[3:]} unique PDB identifiers in {path}")
    frame["PDB"] = ids
    if supervised:
        folds = frame[[f"fold_{i}" for i in range(5)]].apply(lambda x: x.str.strip().str.lower())
        if (
            not folds.isin(["train", "val"]).all().all()
            or not folds.eq("val").sum(axis=1).eq(1).all()
            or not folds.eq("val").any().all()
        ):
            raise ValueError(
                f"Every entry must have one validation fold and four training folds in {path}"
            )
        frame[folds.columns] = folds
        if not np.isfinite(frame[label_col(frame)].astype(float)).all():
            raise ValueError(f"Missing or invalid affinity in {path}")
    return frame


def load_structure(path):
    entry = torch.load(path, map_location="cpu", weights_only=True)
    meta = entry["meta"]
    if meta.get("pdb") != path.stem or meta.get("feature_schema") != SCHEMA:
        raise ValueError(f"Incompatible ID or feature schema in {path}")
    return entry


class PRADataset(Dataset):
    def __init__(self, df, root):
        self.root = Path(root)
        self.ids = df["PDB"].str.strip().tolist()
        self.targets = df[label_col(df)].astype(float).tolist()
        self.cache = {}
        missing = [pid for pid in self.ids if not (self.root / f"{pid}.pt").is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} missing features under {self.root}, e.g. {missing[0]}.pt"
            )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        pid = self.ids[index]
        if pid not in self.cache:
            self.cache[pid] = load_structure(self.root / f"{pid}.pt")
        item = self.cache[pid]
        return item["protein"], item["rna"], self.targets[index], pid, item["meta"]


def pad_graphs(graphs):
    """Pad each molecule separately. The 15-neighbor graph needs at least 16 slots."""
    size = max(16, max(len(g["frame_pos"]) for g in graphs))
    fill = {"pos_atoms": 1e4, "frame_pos": 1e4, "pair_map": -1}
    batch = {}
    for name, field in graphs[0].items():
        values = field.new_full((len(graphs), size, *field.shape[1:]), fill.get(name, 0))
        for i, graph in enumerate(graphs):
            values[i, : len(graph[name])] = graph[name]
        batch[name] = values
    return batch


def collate(samples):
    protein, rna, targets, ids, info = zip(*samples)
    return (
        pad_graphs(protein),
        pad_graphs(rna),
        torch.tensor(targets, dtype=torch.float32),
        {"pdb": list(ids), "interface": list(info)},
    )


def move(graph, device):
    return {k: v.to(device, non_blocking=True) for k, v in graph.items()}
