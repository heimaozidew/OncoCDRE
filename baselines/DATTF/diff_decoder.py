import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def cosine_alpha_bar(num_steps, s=0.008):
    steps = torch.arange(num_steps + 1, dtype=torch.float64)
    f = torch.cos(((steps / num_steps) + s) / (1 + s) * math.pi / 2) ** 2
    abar = (f / f[0]).clamp(1e-4, 1.0)
    return abar.float()


def group_pairs(counts, device):

    B = len(counts)
    Pmax = max(counts) if counts else 1
    batch_idx, pos_idx = [], []
    for i, c in enumerate(counts):
        batch_idx += [i] * c
        pos_idx += list(range(c))
    batch_idx = torch.tensor(batch_idx, dtype=torch.long, device=device)
    pos_idx = torch.tensor(pos_idx, dtype=torch.long, device=device)
    return B, Pmax, batch_idx, pos_idx


class MultiRelDecoder(nn.Module):


    def __init__(self, d_cond, num_rel, d_model=256, n_layers=3, n_heads=8,
                 num_steps=50, dropout=0.1, marg=None, no_joint=False,
                 mlp_head=False, mlp_hidden=1536, hmc=False, n_parents=0):
        super().__init__()
        self.d_model = d_model
        self.num_steps = num_steps
        self.R = num_rel


        self.no_joint = no_joint


        self.mlp_head = mlp_head
        self.cond_proj = nn.Sequential(nn.Linear(d_cond, d_model), nn.GELU(),
                                       nn.LayerNorm(d_model))
        self.label_emb = nn.Linear(num_rel, d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                      nn.Linear(d_model, d_model))
        if mlp_head:
            self.mlp_blocks = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, mlp_hidden), nn.GELU(),
                              nn.Linear(mlp_hidden, d_model)) for _ in range(n_layers)])
        else:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model,
                                               dropout=dropout, activation='gelu', batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, num_rel)


        self.hmc = hmc
        if hmc:
            self.out_parent = nn.Linear(d_model, n_parents)
        self.register_buffer('alpha_bar', cosine_alpha_bar(num_steps))
        if marg is None:
            marg = torch.full((num_rel,), 0.05)
        self.register_buffer('m', marg.clone().float())

    def q_sample(self, y0, t_pair):

        ab = self.alpha_bar[t_pair].unsqueeze(1)
        p1 = ab * y0 + (1 - ab) * self.m.unsqueeze(0)
        return (torch.rand_like(p1) < p1).float()

    def _denoise_feat(self, yt, cond_proj, t_pair, counts):

        device = cond_proj.device
        h = cond_proj + self.label_emb(yt) + self.time_mlp(timestep_embedding(t_pair, self.d_model))
        if self.mlp_head:
            x = h
            for blk in self.mlp_blocks:
                x = x + blk(x)
            return self.norm(x)
        B, Pmax, bidx, pidx = group_pairs(counts, device)
        padded = torch.zeros(B, Pmax, self.d_model, device=device, dtype=h.dtype)
        mask = torch.ones(B, Pmax, dtype=torch.bool, device=device)
        padded[bidx, pidx] = h
        mask[bidx, pidx] = False
        if self.no_joint:


            attn_mask = ~torch.eye(Pmax, dtype=torch.bool, device=device)
            out = self.encoder(padded, mask=attn_mask)
        else:
            out = self.encoder(padded, src_key_padding_mask=mask)
        return self.norm(out[bidx, pidx])

    def denoise_logits(self, yt, cond_proj, t_pair, counts):
        return self.out(self._denoise_feat(yt, cond_proj, t_pair, counts))

    def denoise_logits_hmc(self, yt, cond_proj, t_pair, counts):
        z = self._denoise_feat(yt, cond_proj, t_pair, counts)
        return self.out(z), self.out_parent(z)
