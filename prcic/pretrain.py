"""Joint masked reconstruction of residue types, torsions and interface distances."""

import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import AA_UNK, NUM_AA_TYPES, NUM_NT_TYPES, PRADataset, collate, move
from .model import FORMAT, STAGES, PRCIC, backbone_state, torsion_targets


def corrupt(clean, kind, args):
    """Mask at least one valid node per sample and modality, preserving clean targets."""
    valid = clean["frame_mask"][:, :, 0].bool()
    selected = (torch.rand(valid.shape, device=valid.device) < args.mask_ratio) & valid
    for i, row in enumerate(valid):
        ids = row.nonzero().flatten()
        if len(ids) and not selected[i].any():
            selected[i, ids[torch.randint(len(ids), (), device=ids.device)]] = True

    batch = {k: v.clone() for k, v in clean.items()}
    batch["pretrain_mask"] = selected
    if kind == "protein":
        batch["aa"][selected] = AA_UNK
        fields = ("phi", "psi", "omega", "chi", "sc_normal")
        batch["mut_flag"][selected] = 0
        anchor_index = 1
    else:
        batch["nt"][selected] = NUM_NT_TYPES - 1
        fields = ("torsion", "base_normal")
        batch["is_dna"][selected] = 0
        batch["pair_map"].fill_(-1)
        anchor_index = 3
    for field in fields:
        batch[field][selected] = 0
        batch[field + "_mask"][selected] = False

    # Replace local geometry by a noisy anchor and a random orthonormal frame.
    anchors = clean["frame_pos"][:, :, 0][selected]
    n = len(anchors)
    anchors = anchors + torch.randn_like(anchors) * args.noise_std
    rotation, _ = torch.linalg.qr(torch.randn(n, 3, 3, device=anchors.device, dtype=anchors.dtype))
    rotation[:, :, 2] *= torch.linalg.det(rotation).unsqueeze(-1)
    batch["frame_pos"][selected] = torch.stack(
        (anchors, anchors + rotation[:, :, 0], anchors + rotation[:, :, 1]), 1
    )
    batch["frame_mask"][selected] = True
    batch["pos_atoms"][selected] = anchors[:, None, :].expand(-1, 8, -1)
    atom_mask = torch.zeros(n, 8, dtype=torch.bool, device=anchors.device)
    atom_mask[:, anchor_index] = True
    batch["mask_atoms"][selected] = atom_mask
    return batch


class ReconstructionHeads(nn.Module):
    def __init__(self, dim, bins):
        super().__init__()

        def mlp(inputs, outputs):
            return nn.Sequential(nn.Linear(inputs, dim), nn.ReLU(), nn.Linear(dim, outputs))

        self.protein_angles = mlp(dim, 14)
        self.rna_angles = mlp(dim, 14)
        self.protein_types = mlp(dim, NUM_AA_TYPES)
        self.rna_types = mlp(dim, NUM_NT_TYPES)
        self.distance = mlp(2 * dim, bins)
        self.register_buffer("distance_edges", torch.linspace(2.0, 22.0, bins - 1))

    def branch_loss(self, kind, q, clean, selected):
        angles, valid = torsion_targets(clean, kind)
        pred = getattr(self, kind + "_angles")(q).reshape(*q.shape[:2], 7, 2)
        target = torch.stack((angles.sin(), angles.cos()), -1)
        mask = selected.unsqueeze(-1) & valid
        angle_loss = F.mse_loss(pred[mask], target[mask]) if mask.any() else pred.sum() * 0
        types, limit = (
            (clean["aa"], AA_UNK) if kind == "protein" else (clean["nt"], NUM_NT_TYPES - 1)
        )
        logits = getattr(self, kind + "_types")(q)
        mask = selected & (types >= 0) & (types < limit)
        type_loss = F.cross_entropy(logits[mask], types[mask]) if mask.any() else logits.sum() * 0
        return angle_loss + type_loss

    def distance_loss(self, q, pb, rb, sp, sr, max_pairs):
        features, distances = [], []
        for b in range(len(q)):
            n_prot = int(pb["frame_mask"][b, :, 0].sum())
            n_rna = int(rb["frame_mask"][b, :, 0].sum())
            pairs = (sp[b, :n_prot, None] | sr[b, None, :n_rna]).nonzero()
            if max_pairs and len(pairs) > max_pairs:
                pairs = pairs[torch.randperm(len(pairs), device=q.device)[:max_pairs]]
            pi, ri = pairs.unbind(1)
            # The joint graph packs RNA nodes after the unpadded protein nodes.
            features.append(torch.cat((q[b, pi], q[b, n_prot + ri]), -1))
            delta = pb["frame_pos"][b, pi, 0] - rb["frame_pos"][b, ri, 0]
            distances.append(delta.norm(dim=-1))
        target = torch.bucketize(torch.cat(distances), self.distance_edges)
        return F.cross_entropy(self.distance(torch.cat(features)), target)


def encode_branches(model, pb, rb, args):
    cp = corrupt(pb, "protein", args)
    cr = corrupt(rb, "rna", args)
    return cp, cr, model.protein_encoder(cp), model.rna_encoder(cr)


def encode_joint(model, hp, hr, cp, cr):
    h, joint = model._pack_joint(hp, hr, cp, cr)
    return model.joint_ga(joint, h, model.joint_pair(joint)), joint["frame_mask"][:, :, 0]


def bounded_pool(previous, features, limit=8192):
    x = features.detach()
    if previous is not None:
        x = torch.cat((previous, x))
    if len(x) > limit:
        x = x[torch.randperm(len(x), device=x.device)[:limit]]
    return x


@torch.no_grad()
def initialize_codebooks(model, loader, args):
    # The second shuffled pass uses the two initialized branch codebooks.
    protein = rna = interface = None
    for pb, rb, _, _ in islice(loader, args.init_batches):
        cp, cr, hp, hr = encode_branches(model, move(pb, args.device), move(rb, args.device), args)
        protein = bounded_pool(protein, hp[cp["frame_mask"][:, :, 0]])
        rna = bounded_pool(rna, hr[cr["frame_mask"][:, :, 0]])
    model.protein_vq.initialize(protein)
    model.rna_vq.initialize(rna)
    for pb, rb, _, _ in islice(loader, args.init_batches):
        cp, cr, hp, hr = encode_branches(model, move(pb, args.device), move(rb, args.device), args)
        qp = model.protein_vq(hp, cp["frame_mask"][:, :, 0])[0]
        qr = model.rna_vq(hr, cr["frame_mask"][:, :, 0])[0]
        h, mask = encode_joint(model, hp + qp, hr + qr, cp, cr)
        interface = bounded_pool(interface, h[mask])
    model.complex_vq.initialize(interface)


def joint_step(model, heads, pb, rb, args):
    cp, cr, hp, hr = encode_branches(model, pb, rb, args)
    mp, mr = cp["frame_mask"][:, :, 0], cr["frame_mask"][:, :, 0]
    sp, sr = cp["pretrain_mask"], cr["pretrain_mask"]
    # Straight-through quantization routes reconstruction gradients to the encoders.
    qp, ip, vp = model.protein_vq(hp, mp)
    qr, ir, vr = model.rna_vq(hr, mr)
    protein = heads.branch_loss("protein", qp, pb, sp)
    rna = heads.branch_loss("rna", qr, rb, sr)
    h, mc = encode_joint(model, hp + qp, hr + qr, cp, cr)
    qc, ic, vc = model.complex_vq(h, mc)
    distance = heads.distance_loss(qc, pb, rb, sp, sr, args.max_pairs)
    reconstruction = (
        args.protein_weight * protein + args.rna_weight * rna + args.distance_weight * distance
    )
    loss = reconstruction + args.vq_weight * (vp + vr + vc)
    assignments = {"protein": ip, "rna": ir, "complex": ic}
    features = {"protein": hp[mp].detach(), "rna": hr[mr].detach(), "complex": h[mc].detach()}
    return loss, assignments, features


def pretrain(args, frame):
    """Train all three codebooks jointly on every structure in the selected CSV."""
    if args.epochs < 1 or args.init_batches < 1 or not 0 < args.mask_ratio <= 1:
        raise ValueError("Expected positive epochs, initialization batches and masking ratio <= 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Use only structure IDs. The shared collator expects a dummy scalar per sample.
    data = PRADataset(frame[["PDB"]].assign(label=0.0), args.processed_dir)
    model = PRCIC(args).to(device).requires_grad_(True).train()
    model.head.requires_grad_(False).eval()
    heads = ReconstructionHeads(args.node_feat_dim, args.distance_bins).to(device)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    initialize_codebooks(model, loader, args)

    parameters = model.trainable_parameters() + list(heads.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    idle = {s: torch.zeros(args.codebook_size, dtype=torch.long, device=device) for s in STAGES}

    for step in range(args.epochs):
        counts = {s: torch.zeros_like(idle[s]) for s in STAGES}
        pools = {s: None for s in STAGES}
        for pb, rb, _, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, assignments, features = joint_step(
                model, heads, move(pb, device), move(rb, device), args
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite reconstruction loss")
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            for s in STAGES:
                index = assignments[s]
                counts[s] += torch.bincount(index[index >= 0], minlength=args.codebook_size)
                pools[s] = bounded_pool(pools[s], features[s])

        for s in STAGES:
            idle[s] = torch.where(counts[s] == 0, idle[s] + 1, 0)
            if args.dead_patience and step + 1 < args.epochs:
                dead = idle[s] >= args.dead_patience
                getattr(model, s + "_vq").reset_dead(dead, pools[s], optimizer)
                idle[s][dead] = 0

    checkpoint = {
        "format": FORMAT,
        "dataset": args.dataset,
        "model_args": model.model_args,
        "backbone_state": backbone_state(model),
        "heads_state": {k: v.detach().cpu() for k, v in heads.state_dict().items()},
        "completed_stages": list(STAGES),
    }
    path = out / "pretrained_codebooks.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    return path
