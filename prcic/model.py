"""PR-CIC component encoders, joint interface graph, and structural codebooks."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from .data import NUM_AA_TYPES, NUM_NT_TYPES, NUM_PROT_POINTS, NUM_RNA_POINTS, ProtPoint, RNAPoint
from .geometry import (
    AngularEncoding,
    GAEncoder,
    angstrom_to_nm,
    directions_from_frame,
    pair_normal_features,
    pairwise_directions_from_frame,
    pairwise_distances,
    pairwise_frame_angles,
    vector_to_local,
)

FORMAT = "rnaprotein-codebooks-v1"
STAGES = ("protein", "rna", "complex")


def torsion_targets(batch, kind):
    if kind == "rna":
        return batch["torsion"], batch["torsion_mask"]

    def protein_angles(suffix):
        backbone = [batch[k + suffix].unsqueeze(-1) for k in ("phi", "psi", "omega")]
        return torch.cat(backbone + [batch["chi" + suffix]], dim=-1)

    return protein_angles(""), protein_angles("_mask")


def projection(in_dim, dim):
    return nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))


class NodeFeatures(nn.Module):
    """Node identity, seven torsions, seven directions, plane normal, and type flags."""

    def __init__(self, dim, kind):
        super().__init__()
        self.kind = kind
        if kind == "protein":
            self.points = [int(p) for p in ProtPoint if p != ProtPoint.CA]
            self.normal = "sc_normal"
            self.aatype_embed = nn.Embedding(NUM_AA_TYPES, dim)
            self.dihed_embed = AngularEncoding()
            flag_dim = max(1, dim // 2)
            self.mut_embed = nn.Embedding(2, flag_dim, padding_idx=0)
        else:
            self.points = [int(p) for p in RNAPoint if p != RNAPoint.C4]
            self.normal = "base_normal"
            self.nt_embed = nn.Embedding(NUM_NT_TYPES, dim)
            self.dihed_embed = AngularEncoding()
            flag_dim = max(4, dim // 4)
            self.sugar_embed = nn.Embedding(2, flag_dim)
        self.out_mlp = projection(dim + 7 * 13 + 7 * 3 + 3 + flag_dim, dim)

    def forward(self, b):
        if self.kind == "protein":
            identity = self.aatype_embed(b["aa"])
            flag = self.mut_embed(b["mut_flag"].long())
        else:
            identity = self.nt_embed(b["nt"])
            is_dna = b.get("is_dna", torch.zeros_like(b["nt"])).long().clamp(0, 1)
            flag = self.sugar_embed(is_dna)
        angles, mask = torsion_targets(b, self.kind)
        torsions = self.dihed_embed(angles) * mask.repeat_interleave(13, dim=-1).float()
        directions = directions_from_frame(
            b["frame_pos"], b["pos_atoms"], b["mask_atoms"], self.points
        )
        normal = vector_to_local(b["frame_pos"], b[self.normal])
        normal = normal * b[self.normal + "_mask"].unsqueeze(-1).float()
        out = self.out_mlp(torch.cat([identity, torsions, directions, normal, flag], dim=-1))
        return out * b["frame_mask"][:, :, 0].unsqueeze(-1).float()


# Each stage has independent weights. The embedding names match the released checkpoints.
# Fields are token, alphabet size, points, plane normal, identity embedding and distance coefficient.
PAIR_FEATURES = {
    "protein": (
        "aa",
        NUM_AA_TYPES,
        NUM_PROT_POINTS,
        "sc_normal",
        "aa_pair_embed",
        "aapair_to_distcoef",
    ),
    "rna": (
        "nt",
        NUM_NT_TYPES,
        NUM_RNA_POINTS,
        "base_normal",
        "nt_pair_embed",
        "ntpair_to_distcoef",
    ),
    "complex": (
        "modality",
        2,
        NUM_PROT_POINTS,
        "plane_normal",
        "pair_type_embed",
        "type_to_distcoef",
    ),
}


class PairEncoder(nn.Module):
    """Encode ordered pairs within each component or across the packed graph."""

    def __init__(self, dim, kind, max_relpos=32):
        super().__init__()
        self.token, self.types, points, self.normal, self.identity, self.coef = PAIR_FEATURES[kind]
        self.max_relpos = max_relpos
        self.add_module(self.identity, nn.Embedding(self.types**2, dim))
        self.relpos_embed = nn.Embedding(2 * max_relpos + 1, dim)
        coefficients = nn.Embedding(self.types**2, points**2)
        nn.init.zeros_(coefficients.weight)
        self.add_module(self.coef, coefficients)
        self.distance_embed = nn.Sequential(
            nn.Linear(points**2, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU()
        )
        self.dihedral_embed = AngularEncoding()
        self.out_mlp = projection(3 * dim + 3 * 13 + 12 + 3, dim)

    def forward(self, b):
        tokens = b[self.token]
        pair = tokens[:, :, None] * self.types + tokens[:, None, :]
        identity = getattr(self, self.identity)(pair)
        same = b["chain_nb"][:, :, None] == b["chain_nb"][:, None, :]
        if self.token == "modality":
            same = same & (tokens[:, :, None] == tokens[:, None, :])
        offset = b["res_nb"][:, :, None] - b["res_nb"][:, None, :]
        rel = offset.clamp(-self.max_relpos, self.max_relpos) + self.max_relpos
        sequence = self.relpos_embed(rel) * same.unsqueeze(-1).float()

        d, mask = pairwise_distances(b["pos_atoms"], b["mask_atoms"])
        d = angstrom_to_nm(d)
        c = F.softplus(getattr(self, self.coef)(pair))
        distances = self.distance_embed(torch.exp(-c * d * d) * mask.float())
        angles = self.dihedral_embed(pairwise_frame_angles(b["frame_pos"]))
        directions = pairwise_directions_from_frame(b["frame_pos"], b["frame_mask"])
        plane = pair_normal_features(
            b[self.normal], b[self.normal + "_mask"], b["frame_pos"][:, :, 0]
        )
        out = self.out_mlp(
            torch.cat([identity, sequence, distances, angles, directions, plane], dim=-1)
        )
        valid = b["frame_mask"][:, :, 0].bool()
        if "pretrain_mask" in b:
            valid = valid & ~b["pretrain_mask"]
        return out * (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1).float()


class ComponentEncoder(nn.Module):
    def __init__(self, args, kind):
        super().__init__()
        self.single = NodeFeatures(args.node_feat_dim, kind)
        self.pair = PairEncoder(args.pair_feat_dim, kind)
        self.ga = GAEncoder(args, args.pair_feat_dim, args.branch_layers)

    def forward(self, batch):
        return self.ga(batch, self.single(batch), self.pair(batch))


class VectorQuantizer(nn.Module):
    def __init__(self, dim, codebook_size=256, commitment=0.25, normalize=False):
        super().__init__()
        if dim < 1 or codebook_size < 1:
            raise ValueError("VQ dimensions must be positive")
        self.codebook = nn.Parameter(torch.randn(codebook_size, dim))
        self.commitment = commitment
        self.normalize = normalize

    def vectors(self, x):
        return F.normalize(x.float(), dim=-1) if self.normalize else x.float()

    def forward(self, z, mask=None, *, straight_through=True):
        """Route gradients to the encoder by default, or directly to the codebook.

        Padding returns zero vectors and index -1, and never contributes to loss.
        """
        if z.shape[-1] != self.codebook.shape[-1]:
            raise ValueError("VQ feature dimension mismatch")
        if mask is None:
            mask = torch.ones(z.shape[:-1], dtype=torch.bool, device=z.device)
        if mask.shape != z.shape[:-1]:
            raise ValueError("VQ mask shape mismatch")
        mask = mask.bool()
        x = self.vectors(z[mask])
        c = self.vectors(self.codebook)
        indices = torch.full(mask.shape, -1, dtype=torch.long, device=z.device)
        out = torch.zeros_like(z)
        if x.shape[0] == 0:
            return out, indices, z.sum() * 0 + self.codebook.sum() * 0
        dist = x.square().sum(-1, keepdim=True) - 2 * x @ c.T + c.square().sum(-1)
        idx = dist.argmin(-1)
        q = c[idx]
        loss = F.mse_loss(q, x.detach()) + self.commitment * F.mse_loss(x, q.detach())
        values = x + (q - x).detach() if straight_through else q
        out[mask] = values.to(z.dtype)
        indices[mask] = idx
        return out, indices, loss

    @torch.no_grad()
    def initialize(self, features, iterations=10):
        """Sample initialization followed by a few (spherical) k-means steps."""
        x = self.vectors(features.reshape(-1, features.shape[-1]))
        if len(x) == 0 or not torch.isfinite(x).all():
            raise ValueError("Codebook initialization needs finite valid features")
        k = len(self.codebook)
        ids = torch.randperm(len(x), device=x.device)
        ids = ids.repeat((k + len(x) - 1) // len(x))[:k]
        centers = x[ids].clone()
        for _ in range(iterations):
            d = x.square().sum(-1, keepdim=True) - 2 * x @ centers.T + centers.square().sum(-1)
            assignment = d.argmin(-1)
            counts = torch.bincount(assignment, minlength=k)
            sums = torch.zeros_like(centers).index_add_(0, assignment, x)
            means = sums / counts.clamp_min(1).unsqueeze(-1)
            centers = torch.where((counts > 0).unsqueeze(-1), self.vectors(means), centers)
        self.codebook.copy_(centers)

    @torch.no_grad()
    def reset_dead(self, dead, features, optimizer=None):
        """Reset long-unused rows from encoder outputs and clear their Adam state."""
        n = int(dead.sum())
        if not n:
            return 0
        x = self.vectors(features)
        if not len(x):
            return 0
        idx = torch.randperm(len(x), device=x.device).repeat((n + len(x) - 1) // len(x))[:n]
        self.codebook[dead] = x[idx]
        if optimizer is not None:
            for value in optimizer.state.get(self.codebook, {}).values():
                if torch.is_tensor(value) and value.shape == self.codebook.shape:
                    value[dead] = 0
        return n


class MeanMaxPool(nn.Module):
    def forward(self, h, mask):
        mask = mask.bool()
        hz = h * mask.unsqueeze(-1).float()
        mean = hz.sum(1) / mask.float().sum(1, keepdim=True).clamp(min=1)
        mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        return torch.cat([mean, mx], dim=-1)


class PRCIC(nn.Module):
    """Quantize the protein and RNA branches, then the combined interface graph."""

    def __init__(self, args, mlp_hidden=128, dropout=0.1):
        super().__init__()
        dim = args.node_feat_dim
        self.node_feat_dim = dim
        self.model_args = {
            k: getattr(args, k)
            for k in (
                "node_feat_dim",
                "pair_feat_dim",
                "joint_pair_feat_dim",
                "branch_layers",
                "joint_layers",
                "cutoff",
                "knn",
            )
        }
        self.model_args.update(
            codebook_size=getattr(args, "codebook_size", 256),
            vq_normalize=getattr(args, "vq_normalize", False),
        )

        self.protein_encoder = ComponentEncoder(args, "protein")
        self.rna_encoder = ComponentEncoder(args, "rna")

        def codebook():
            return VectorQuantizer(
                dim, self.model_args["codebook_size"], normalize=self.model_args["vq_normalize"]
            )

        self.protein_vq = codebook()
        self.rna_vq = codebook()
        self.joint_input_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.modality_embed = nn.Embedding(2, dim)
        self.pre_joint_norm = nn.LayerNorm(dim)
        self.joint_pair = PairEncoder(args.joint_pair_feat_dim, "complex")
        self.joint_ga = GAEncoder(args, args.joint_pair_feat_dim, args.joint_layers)
        self.complex_vq = codebook()

        self.pool = MeanMaxPool()
        self.head = nn.Sequential(
            nn.Linear(dim * 2, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, max(32, mlp_hidden // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(32, mlp_hidden // 2), 1),
        )

    def _pack_joint(self, hp, hr, pb, rb):
        """Pack valid protein nodes first, then RNA. Keep feature slots disjoint until projection."""
        p_lengths = pb["frame_mask"][:, :, 0].sum(-1).long()
        r_lengths = rb["frame_mask"][:, :, 0].sum(-1).long()
        length = int((p_lengths + r_lengths).max().item())
        shape = (len(hp), length)
        joint = {
            "pos_atoms": pb["pos_atoms"].new_full((*shape, NUM_PROT_POINTS, 3), 1e4),
            "mask_atoms": pb["mask_atoms"].new_zeros((*shape, NUM_PROT_POINTS)),
            "frame_pos": pb["frame_pos"].new_full((*shape, 3, 3), 1e4),
            "frame_mask": pb["frame_mask"].new_zeros((*shape, 3)),
            "chain_nb": pb["chain_nb"].new_zeros(shape),
            "res_nb": pb["res_nb"].new_zeros(shape),
            "modality": pb["chain_nb"].new_zeros(shape),
            "plane_normal": pb["sc_normal"].new_zeros((*shape, 3)),
            "plane_normal_mask": pb["sc_normal_mask"].new_zeros(shape),
            "pretrain_mask": pb["sc_normal_mask"].new_zeros(shape),
        }
        features = []
        for i, (p, r) in enumerate(zip(p_lengths.tolist(), r_lengths.tolist())):
            protein, rna = hp[i, :p], hr[i, :r]
            p_block = torch.cat([protein, torch.zeros_like(protein)], dim=-1)
            r_block = torch.cat([torch.zeros_like(rna), rna], dim=-1)
            nodes = torch.cat([p_block, r_block], dim=0)
            features.append(F.pad(nodes, (0, 0, 0, length - p - r)))

            for batch, start, n, normal in ((pb, 0, p, "sc_normal"), (rb, p, r, "base_normal")):
                span = slice(start, start + n)
                for key in (
                    "pos_atoms",
                    "mask_atoms",
                    "frame_pos",
                    "frame_mask",
                    "chain_nb",
                    "res_nb",
                ):
                    joint[key][i, span] = batch[key][i, :n]
                joint["plane_normal"][i, span] = batch[normal][i, :n]
                joint["plane_normal_mask"][i, span] = batch[normal + "_mask"][i, :n]
                if "pretrain_mask" in batch:
                    joint["pretrain_mask"][i, span] = batch["pretrain_mask"][i, :n]
            joint["chain_nb"][i, p : p + r] += 1000
            joint["modality"][i, p : p + r] = 1

        h = self.joint_input_projection(torch.stack(features, dim=0))
        return self.pre_joint_norm(h + self.modality_embed(joint["modality"])), joint

    def forward(self, pb, rb):
        hp = self.protein_encoder(pb)
        hr = self.rna_encoder(rb)

        # Query the two component codebooks before joining the graphs.
        qp, self.protein_vq_index, self.protein_vq_loss = self.protein_vq(
            hp, pb["frame_mask"][:, :, 0]
        )
        qr, self.rna_vq_index, self.rna_vq_loss = self.rna_vq(hr, rb["frame_mask"][:, :, 0])
        hp = hp + qp
        hr = hr + qr
        h, j = self._pack_joint(hp, hr, pb, rb)
        z = self.joint_pair(j)
        h = self.joint_ga(j, h, z)

        # Query the interface codebook before pooling.
        qc, self.complex_vq_index, self.complex_vq_loss = self.complex_vq(
            h, j["frame_mask"][:, :, 0]
        )
        h = h + qc

        pooled = self.pool(h, j["frame_mask"][:, :, 0])
        return self.head(pooled).squeeze(-1)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def backbone_state(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("head.")
    }


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError("Not a rnaprotein codebook checkpoint")
    return checkpoint


def load_for_finetuning(model, checkpoint):
    """Transfer all backbone tensors. New layers repeat the last pretrained block."""
    source = checkpoint["model_args"]
    if set(checkpoint["completed_stages"]) != set(STAGES):
        raise ValueError("Expected three complete codebooks")
    depth_keys = {"branch_layers", "joint_layers"}
    for key, value in model.model_args.items():
        if key in depth_keys:
            if not 1 <= source[key] <= value:
                raise ValueError(f"Expected equal or expanded depth for {key}")
        elif source.get(key) != value:
            raise ValueError(f"Pretraining and fine-tuning disagree on {key}")

    state = checkpoint["backbone_state"]
    block = re.compile(r"^(protein_encoder\.ga|rna_encoder\.ga|joint_ga)\.blocks\.(\d+)\.(.+)$")
    transferred = {}
    used = set()
    for key, target in model.state_dict().items():
        if key.startswith("head."):
            continue  # The affinity MLP starts from its own random initialization.
        src = key
        if match := block.match(key):
            encoder, layer, name = match.groups()
            depth = source["joint_layers" if encoder == "joint_ga" else "branch_layers"]
            src = f"{encoder}.blocks.{min(int(layer), depth - 1)}.{name}"
        value = state[src]
        if value.shape != target.shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor {src}")
        transferred[key] = value
        used.add(src)
    if used != state.keys():
        raise ValueError(f"Unused pretraining tensors: {state.keys() - used}")
    model.load_state_dict({**model.state_dict(), **transferred}, strict=True)
    model.requires_grad_(True)
    for stage in STAGES:
        getattr(model, stage + "_vq").requires_grad_(False)
