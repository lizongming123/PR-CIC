"""Local frames, invariant pair features, and geometric attention."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def angstrom_to_nm(x):
    return x / 10.0


def safe_normalize(v, eps=1e-8):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def construct_3d_basis(center, p1, p2):
    """Returns R (...,3,3), basis vectors as columns."""
    e1 = safe_normalize(p1 - center)
    v2 = p2 - center
    v2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    e2 = safe_normalize(v2)
    e3 = safe_normalize(torch.cross(e1, e2, dim=-1))

    bad = e3.norm(dim=-1, keepdim=True) < 0.5
    if bad.any():
        z = torch.zeros_like(e1)
        z[..., 2] = 1.0
        alt = torch.cross(e1, z, dim=-1)
        alt_bad = alt.norm(dim=-1, keepdim=True) < 1e-4
        x = torch.zeros_like(e1)
        x[..., 0] = 1.0
        alt = torch.where(alt_bad, torch.cross(e1, x, dim=-1), alt)
        e3 = torch.where(bad, safe_normalize(alt), e3)
        e2 = safe_normalize(torch.cross(e3, e1, dim=-1))
    return torch.stack([e1, e2, e3], dim=-1)


def _expand_frame(R, t, x):
    for _ in range(x.dim() - 3):
        R, t = R.unsqueeze(-3), t.unsqueeze(-2)
    return R, t


def local_to_global(R, t, x):
    R, t = _expand_frame(R, t, x)
    return torch.matmul(R, x.unsqueeze(-1)).squeeze(-1) + t


def global_to_local(R, t, x):
    R, t = _expand_frame(R, t, x)
    return torch.matmul(R.transpose(-1, -2), (x - t).unsqueeze(-1)).squeeze(-1)


def frame_basis(frame_pos):
    return construct_3d_basis(frame_pos[:, :, 0], frame_pos[:, :, 1], frame_pos[:, :, 2])


def directions_from_frame(frame_pos, target_pos, target_mask, target_indices):
    """Anchor->selected rich points, represented in each node's local frame."""
    R = frame_basis(frame_pos)
    anchor = frame_pos[:, :, 0]
    feats = []
    for idx in target_indices:
        v = safe_normalize(target_pos[:, :, idx] - anchor)
        v_local = torch.matmul(R.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)
        feats.append(v_local * target_mask[:, :, idx].unsqueeze(-1).float())
    return torch.cat(feats, dim=-1)


def vector_to_local(frame_pos, v):
    R = frame_basis(frame_pos)
    return torch.matmul(R.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)


def pairwise_frame_angles(frame_pos):
    R = frame_basis(frame_pos)
    rel = torch.matmul(R.transpose(-1, -2).unsqueeze(2), R.unsqueeze(1))
    a = torch.atan2(rel[..., 2, 1], rel[..., 2, 2])
    b = torch.atan2(-rel[..., 2, 0], torch.sqrt(rel[..., 2, 1] ** 2 + rel[..., 2, 2] ** 2 + 1e-8))
    c = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
    return torch.stack([a, b, c], dim=-1)


def pairwise_directions_from_frame(frame_pos, frame_mask):
    """12D rigid-motion-invariant pair direction descriptor."""
    R = frame_basis(frame_pos)
    t = frame_pos[:, :, 0]
    ti = t[:, :, None, :]
    tj = t[:, None, :, :]
    Ri = R[:, :, None, :, :]
    Rj = R[:, None, :, :, :]

    def to_local(Rx, v):
        return torch.matmul(Rx.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)

    v1 = to_local(Ri, safe_normalize(tj - ti))
    v2 = to_local(Rj, safe_normalize(ti - tj))
    p1j = frame_pos[:, None, :, 1, :]
    p2j = frame_pos[:, None, :, 2, :]
    v3 = to_local(Ri, safe_normalize(p1j - ti))
    v4 = to_local(Ri, safe_normalize(p2j - ti))
    valid = (
        (frame_mask[:, :, 0][:, :, None] & frame_mask[:, :, 0][:, None, :]).unsqueeze(-1).float()
    )
    return torch.cat([v1, v2, v3, v4], dim=-1) * valid


def pairwise_distances(pos, mask):
    d = torch.linalg.norm(pos[:, :, None, :, None, :] - pos[:, None, :, None, :, :], dim=-1)
    m = mask[:, :, None, :, None] & mask[:, None, :, None, :]
    B, L, _, A, _ = d.shape
    return d.reshape(B, L, L, A * A), m.reshape(B, L, L, A * A)


def pair_normal_features(normal, normal_mask, anchor_pos):
    """
    Three orientation scalars:
      |n_i dot n_j|, |n_i dot r_ij|, |n_j dot r_ij|.
    They are nonzero only where the corresponding normals exist.
    """
    ni = normal[:, :, None, :]
    nj = normal[:, None, :, :]
    rij = safe_normalize(anchor_pos[:, None, :, :] - anchor_pos[:, :, None, :])
    both = (normal_mask[:, :, None] & normal_mask[:, None, :]).float()
    mi = normal_mask[:, :, None].float()
    mj = normal_mask[:, None, :].float()
    f0 = (ni * nj).sum(-1).abs() * both
    f1 = (ni * rij).sum(-1).abs() * mi
    f2 = (nj * rij).sum(-1).abs() * mj
    return torch.stack([f0, f1, f2], dim=-1)


class AngularEncoding(nn.Module):
    """Seven torsions per node or three relative angles per pair, 13 features each."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "freq_bands", torch.tensor([1.0, 2.0, 3.0, 1.0, 1 / 2, 1 / 3], dtype=torch.float32)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)
        phase = x * self.freq_bands
        return torch.cat([x, phase.sin(), phase.cos()], dim=-1).flatten(-2)


class LayerNorm(nn.Module):
    """Keep the learned gamma/beta names and original variance calculation."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        y = (x - mean) / (var + 1e-10).sqrt()
        return y * self.gamma + self.beta


def _heads(x, n_heads, n_ch):
    return x.view(*x.shape[:-1], n_heads, n_ch)


def _contract(equation, left, right):
    # Avoid B*N*N*H*C broadcast intermediates; accumulate half types in FP32.
    dtype = torch.promote_types(left.dtype, right.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    with torch.autocast(device_type=left.device.type, enabled=False):
        return torch.einsum(equation, left.to(dtype), right.to(dtype))


def _masked_alpha(logits, mask, inf=1e5):
    m = mask.unsqueeze(-1)
    z = torch.where(m, logits, logits - inf)
    a = torch.softmax(z, dim=2)
    return torch.where(m, a, torch.zeros_like(a))


class GABlock(nn.Module):
    def __init__(
        self,
        node_feat_dim,
        pair_feat_dim,
        pretraining=False,
        hidden_dim=32,
        num_points=8,
        num_heads=8,
        bias=False,
    ):
        super().__init__()
        self.pretraining = pretraining
        self.hidden_dim = hidden_dim
        self.num_points = num_points
        self.num_heads = num_heads
        self.proj_query = nn.Linear(node_feat_dim, hidden_dim * num_heads, bias=bias)
        self.proj_key = nn.Linear(node_feat_dim, hidden_dim * num_heads, bias=bias)
        self.proj_value = nn.Linear(node_feat_dim, hidden_dim * num_heads, bias=bias)
        self.proj_pair = nn.Linear(pair_feat_dim, num_heads, bias=bias)
        self.spatial_coef = nn.Parameter(
            torch.full([1, 1, 1, num_heads], float(np.log(np.exp(1.0) - 1.0)))
        )
        self.proj_query_point = nn.Linear(node_feat_dim, num_points * num_heads * 3, bias=bias)
        self.proj_key_point = nn.Linear(node_feat_dim, num_points * num_heads * 3, bias=bias)
        self.proj_value_point = nn.Linear(node_feat_dim, num_points * num_heads * 3, bias=bias)
        in_dim = num_heads * pair_feat_dim + num_heads * hidden_dim + num_heads * num_points
        self.mlp_transition_1 = nn.Linear(in_dim, node_feat_dim)
        self.layer_norm_1 = LayerNorm(node_feat_dim)
        self.mlp_transition_2 = nn.Sequential(
            nn.Linear(node_feat_dim, node_feat_dim),
            nn.ReLU(),
            nn.Linear(node_feat_dim, node_feat_dim),
            nn.ReLU(),
            nn.Linear(node_feat_dim, node_feat_dim),
        )
        self.layer_norm_2 = LayerNorm(node_feat_dim)

    def attention_logits(self, R, t, x, z):
        q = _heads(self.proj_query(x), self.num_heads, self.hidden_dim)
        k = _heads(self.proj_key(x), self.num_heads, self.hidden_dim)
        # The original stages use different reduction orders and AMP precision.
        scale = 1 / np.sqrt(self.hidden_dim)
        if self.pretraining:
            logits_node = (q.unsqueeze(2) * k.unsqueeze(1) * scale).sum(-1)
        else:
            logits_node = _contract("bihc,bjhc->bijh", q, k) * scale
        logits_pair = self.proj_pair(z)
        qp = _heads(self.proj_query_point(x), self.num_heads * self.num_points, 3)
        kp = _heads(self.proj_key_point(x), self.num_heads * self.num_points, 3)
        qp = local_to_global(R, t, qp).reshape(x.shape[0], x.shape[1], self.num_heads, -1)
        kp = local_to_global(R, t, kp).reshape(x.shape[0], x.shape[1], self.num_heads, -1)
        sq = ((qp.unsqueeze(2) - kp.unsqueeze(1)) ** 2).sum(-1)
        gamma = F.softplus(self.spatial_coef)
        logits_spatial = sq * ((-gamma * np.sqrt(2 / (9 * self.num_points))) / 2)
        return (logits_node + logits_pair + logits_spatial) * np.sqrt(1 / 3)

    def node_aggregation(self, alpha, R, t, x, z):
        v = _heads(self.proj_value(x), self.num_heads, self.hidden_dim)
        if self.pretraining:
            feat_node = (alpha.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
            feat_pair = (alpha.unsqueeze(-1) * z.unsqueeze(-2)).sum(2)
        else:
            feat_node = _contract("bijh,bjhc->bihc", alpha, v)
            feat_pair = _contract("bijh,bijc->bihc", alpha, z)
        feat_node = feat_node.reshape(x.shape[0], x.shape[1], -1)
        feat_pair = feat_pair.reshape(x.shape[0], x.shape[1], -1)
        vp = _heads(self.proj_value_point(x), self.num_heads * self.num_points, 3)
        vp = local_to_global(R, t, vp).reshape(
            x.shape[0], x.shape[1], self.num_heads, self.num_points, 3
        )
        if self.pretraining:
            fs = (alpha.unsqueeze(-1).unsqueeze(-1) * vp.unsqueeze(1)).sum(2)
        else:
            fs = _contract("bijh,bjhpc->bihpc", alpha, vp)
        fs = global_to_local(R, t, fs).norm(dim=-1).reshape(x.shape[0], x.shape[1], -1)
        return torch.cat([feat_node, feat_pair, fs], dim=-1)

    def forward(self, R, t, x, z, intra_mask, inter_mask):
        logits = self.attention_logits(R, t, x, z)
        ci = intra_mask.sum((1, 2)).float()
        ce = inter_mask.sum((1, 2)).float()
        ratio = (ci / (ci + ce).clamp(min=1.0)).view(-1, 1, 1, 1)
        alpha = _masked_alpha(logits, intra_mask) * ratio + _masked_alpha(logits, inter_mask) * (
            1 - ratio
        )
        agg = self.node_aggregation(alpha, R, t, x, z)
        feats = self.layer_norm_1(x + self.mlp_transition_1(agg))
        return self.layer_norm_2(feats + self.mlp_transition_2(feats))


class GAEncoder(nn.Module):
    """Combine radius, nearest-neighbor, and chain adjacency edges."""

    def __init__(self, args, pair_dim, num_layers):
        super().__init__()
        self.cutoff = float(args.cutoff)
        self.knn = int(args.knn)
        pretraining = getattr(args, "pretraining", False)
        self.checkpointing = not pretraining and getattr(args, "activation_checkpointing", False)
        self.blocks = nn.ModuleList(
            GABlock(args.node_feat_dim, pair_dim, pretraining) for _ in range(num_layers)
        )

    def edge_construction(self, batch):
        anchor = batch["frame_pos"][:, :, 0]
        mask_res = batch["frame_mask"][:, :, 0].bool()
        mask_pair = mask_res[:, :, None] & mask_res[:, None, :]
        same = batch["chain_nb"][:, :, None] == batch["chain_nb"][:, None, :]
        diff = ~same
        seqd = torch.abs(batch["res_nb"][:, :, None] - batch["res_nb"][:, None, :])
        seq_mask = ((seqd == 1) | (seqd == 2)) & same
        dist = torch.linalg.norm(anchor[:, :, None] - anchor[:, None, :], dim=-1)
        rball = dist < self.cutoff
        masked = dist.masked_fill(~mask_pair, float("inf"))
        k = min(self.knn + 1, masked.shape[-1])
        kth = torch.topk(masked, k=k, dim=-1, largest=False).values[..., -1:]
        knn = dist <= kth
        intra = (rball | knn | seq_mask) & same & mask_pair
        inter = (rball | knn) & diff & mask_pair
        return intra, inter

    def forward(self, batch, h, z):
        R = frame_basis(batch["frame_pos"])
        t = angstrom_to_nm(batch["frame_pos"][:, :, 0])
        intra, inter = self.edge_construction(batch)
        for block in self.blocks:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                h = checkpoint(block, R, t, h, z, intra, inter, use_reentrant=False)
            else:
                h = block(R, t, h, z, intra, inter)
        return h
