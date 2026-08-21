import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import math
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


class AdaLNZeroBlock(nn.Module):
    def __init__(self, d_model, t_dim, nhead=4):
        super().__init__()
        self.mlp_t = nn.Sequential(
            nn.SiLU(),
            nn.Linear(t_dim, d_model, bias=False)
        )
        self.concat = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model, bias=False)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.SiLU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, t, cond, dccm=None):
        t_proj = self.mlp_t(t.squeeze(1))
        params = self.concat(cond + t_proj)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = params.chunk(6, dim=-1)

        x1 = x
        h = self.norm1(x)
        h = gamma1 * h + beta1
        attn_out, _ = self.attn(h, h, h, attn_mask=dccm)
        x = x1 + alpha1 * attn_out

        x2 = x
        h = self.norm2(x)
        h = gamma2 * h + beta2
        ff_out = self.ff(h)
        x = x2 + alpha2 * ff_out
        return x


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class EmbeddingModule(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, mode="embed"):
        super().__init__()
        if mode == "embed":
            self.use_embedding = True
            self.layer = nn.Embedding(num_embeddings, embedding_dim)
        else:
            self.use_embedding = False
            self.register_buffer("one_hot_encoding", torch.eye(num_embeddings))

    def forward(self, text):
        if self.use_embedding:
            return self.layer(text)
        return self.one_hot_encoding[text]


class CosineCutoff(nn.Module):
    def __init__(self, cutoff_lower=0.0, cutoff_upper=5.0):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances):
        if self.cutoff_lower > 0:
            cutoffs = 0.5 * (
                torch.cos(
                    torch.pi * (2 * (distances - self.cutoff_lower) / (self.cutoff_upper - self.cutoff_lower) + 1.0)
                )
                + 1.0
            )
            cutoffs = cutoffs * (distances < self.cutoff_upper).float()
            cutoffs = cutoffs * (distances > self.cutoff_lower).float()
            return cutoffs
        cutoffs = 0.5 * (torch.cos(distances * torch.pi / self.cutoff_upper) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff_upper).float()
        return cutoffs


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff_lower=0.0, cutoff_upper=20.0, num_rbf=32, trainable=False):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.num_rbf = num_rbf
        self.trainable = trainable
        self.cutoff_fn = CosineCutoff(0, cutoff_upper)
        self.alpha = 5.0 / (cutoff_upper - cutoff_lower)
        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff_upper + self.cutoff_lower))
        means = torch.linspace(start_value, 1, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(
            -self.betas * (torch.exp(self.alpha * (-dist + self.cutoff_lower)) - self.means) ** 2
        )


def convert_legacy_attn_state_dict(state_dict):
    """Remap older checkpoints (separate attn.q_proj/k_proj/v_proj) onto the
    fused attn.in_proj_weight/in_proj_bias layout used by nn.MultiheadAttention."""
    if not any(k.endswith(".attn.q_proj.weight") for k in state_dict):
        return state_dict
    state_dict = dict(state_dict)
    prefixes = [k[: -len(".attn.q_proj.weight")] for k in state_dict if k.endswith(".attn.q_proj.weight")]
    for prefix in prefixes:
        qw = state_dict.pop(f"{prefix}.attn.q_proj.weight")
        kw = state_dict.pop(f"{prefix}.attn.k_proj.weight")
        vw = state_dict.pop(f"{prefix}.attn.v_proj.weight")
        qb = state_dict.pop(f"{prefix}.attn.q_proj.bias")
        kb = state_dict.pop(f"{prefix}.attn.k_proj.bias")
        vb = state_dict.pop(f"{prefix}.attn.v_proj.bias")
        state_dict[f"{prefix}.attn.in_proj_weight"] = torch.cat([qw, kw, vw], dim=0)
        state_dict[f"{prefix}.attn.in_proj_bias"] = torch.cat([qb, kb, vb], dim=0)
    return state_dict


class DiT_FM(nn.Module):
    def __init__(
        self,
        feats_dim: int = 39,
        d_model: int = 768,
        n_layers: int = 12,
        nhead: int = 8,
        t_dim: int = 32,
        d_threshold: int = 20,
        coord_dim: int = 24,
        output_dim: int = 21,
        mode: str = "cg2martini",
    ):
        super().__init__()
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        self.mode = mode
        self.coord_dim = coord_dim

        self.rbfs = ExpNormalSmearing(cutoff_upper=d_threshold)
        self.rbfs_proj = nn.Linear(32, nhead, bias=False)
        self.rbfs_norm = nn.LayerNorm(32)

        self.time_emb = TimeEmbedding(t_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(t_dim, t_dim * 4),
            nn.SiLU(),
            nn.Linear(t_dim * 4, t_dim),
        )

        self.input_proj = nn.Sequential(
            nn.Linear(coord_dim, 512),
            nn.SiLU(),
            nn.LayerNorm(512),
            nn.Linear(512, d_model),
        )

        self.cond_proj = nn.Sequential(
            nn.Linear(feats_dim, 512),
            nn.SiLU(),
            nn.LayerNorm(512),
            nn.Linear(512, d_model),
        )

        self.blocks = nn.ModuleList([AdaLNZeroBlock(d_model, t_dim, nhead=nhead) for _ in range(n_layers)])

        if mode == "cg2martini":
            self.projection = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.SiLU(),
                nn.LayerNorm(64),
                nn.Linear(64, 21),
            )
        else:
            self.projection = nn.Sequential(
                nn.Linear(d_model, 512),
                nn.SiLU(),
                nn.LayerNorm(512),
                nn.Linear(512, 256),
                nn.SiLU(),
                nn.LayerNorm(256),
                nn.Linear(256, output_dim),
            )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_t, t, batch, dccm=None):
        B, L, E, d = x_t.shape

        if dccm is None:
            pass
        elif len(dccm.shape) == 2:
            dccm = self.rbfs_proj(self.rbfs(dccm)).permute(2, 0, 1)
        else:
            dccm_embed = [self.rbfs(i).unsqueeze(0) for i in dccm]
            dccm = self.rbfs_proj(self.rbfs_norm(torch.cat(dccm_embed, dim=0)))
            dccm = dccm.permute(0, 3, 1, 2).reshape(-1, L, L)

        t_emb = self.time_proj(self.time_emb(t))
        x = self.input_proj(x_t.view(B, L, self.coord_dim))
        x_c = self.cond_proj(batch)

        for blk in self.blocks:
            if dccm is not None:
                x = blk(x, t_emb, x_c, dccm)
            else:
                x = blk(x, t_emb, x_c)
        x = self.final_norm(x)
        return self.projection(x).reshape(B, L, -1, 3)

    def step(self, x_t: torch.Tensor, t_start: torch.Tensor, t_end: torch.Tensor, batch, dccm: torch.Tensor = None) -> torch.Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[1], 1).unsqueeze(0).repeat(x_t.shape[0], 1, 1)
        t_end = t_end.view(1, 1).expand(x_t.shape[1], 1).unsqueeze(0).repeat(x_t.shape[0], 1, 1)
        if self.mode == "cg2martini":
            start_index = x_t.shape[2] - 7
            return x_t[:, :, start_index:, :] + (t_end.unsqueeze(-1) - t_start.unsqueeze(-1)) * self(x_t, t_start, batch, dccm)
        else:
            return x_t[:, :, 6:, :] + (t_end.unsqueeze(-1) - t_start.unsqueeze(-1)) * self(x_t, t_start, batch, dccm)
