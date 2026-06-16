from __future__ import annotations
import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except Exception:
    linear_sum_assignment = None
    _HAS_SCIPY = False

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def save_json(path: Path, obj: dict):
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2))

class BinSampler(torch.utils.data.Sampler):

    def __init__(self, data: torch.Tensor, batch_size: int=256, num_bins: int=100, weighted: bool=True):
        self.data = data
        self.batch_size = batch_size
        edges = torch.linspace(data.min(), data.max(), num_bins + 1)
        bin_id = torch.bucketize(data.contiguous(), edges, right=False) - 1
        bin_id.clamp_(0, num_bins - 1)
        counts = torch.bincount(bin_id, minlength=num_bins).float()
        print(f'Bin count: min={counts.min()}, max={counts.max()}, avg={counts.mean()}')
        self.bins = {}
        for b in torch.unique(bin_id):
            self.bins[int(b)] = torch.nonzero(bin_id == b, as_tuple=True)[0]
        if weighted:
            counts = torch.tensor([len(i) for i in self.bins.values()])
            self.p = counts / counts.sum()
        else:
            n_bins = len(self.bins.keys())
            self.p = torch.ones(n_bins) / n_bins

    def __iter__(self):
        while True:
            select_bin = int(torch.multinomial(self.p, 1))
            bin_idx = self.bins[select_bin]
            if bin_idx.numel() >= self.batch_size:
                batch_idx = torch.randperm(len(bin_idx))[:self.batch_size]
            else:
                batch_idx = torch.randint(len(bin_idx), (self.batch_size,))
            yield bin_idx[batch_idx].tolist()

    def __len__(self):
        return 2 ** 31

class JointBinSampler(torch.utils.data.Sampler):

    def __init__(self, data: torch.Tensor, batch_size: int=40, num_bins: int | list[int]=8, weighted: bool=True, use_quantiles: bool=True, min_count: int=1):
        assert data.dim() == 2, 'JointBinSampler expects data shape (N,P)'
        self.data = data.detach().cpu()
        self.batch_size = int(batch_size)
        _, P = self.data.shape
        self.P = P
        if isinstance(num_bins, int):
            nb = [num_bins] * P
        else:
            assert len(num_bins) == P
            nb = list(num_bins)
        self.nb = nb
        self.edges = []
        bin_ids = []
        for j in range(P):
            x = self.data[:, j].contiguous()
            b = nb[j]
            if use_quantiles:
                qs = torch.linspace(0, 1, b + 1)
                edges = torch.quantile(x, qs)
                edges = torch.unique(edges)
                if edges.numel() < 3:
                    edges = torch.linspace(x.min(), x.max() + 1e-06, b + 1)
            else:
                edges = torch.linspace(x.min(), x.max() + 1e-06, b + 1)
            self.edges.append(edges)
            bid = torch.bucketize(x, edges, right=False) - 1
            bid = bid.clamp(0, b - 1).to(torch.int64)
            bin_ids.append(bid)
        bin_ids = torch.stack(bin_ids, dim=0).t().contiguous()
        mult = torch.ones(P, dtype=torch.int64)
        for j in range(1, P):
            mult[j] = mult[j - 1] * int(nb[j - 1])
        keys = (bin_ids * mult[None, :]).sum(dim=1)
        self.bins: dict[int, torch.Tensor] = {}
        uniq = torch.unique(keys)
        for k in uniq.tolist():
            idx = torch.nonzero(keys == k, as_tuple=True)[0]
            if idx.numel() >= min_count:
                self.bins[int(k)] = idx
        if len(self.bins) == 0:
            raise RuntimeError('No non-empty joint bins. Reduce num_bins per feature (e.g., 4–8) or increase dataset size.')
        counts = torch.tensor([len(v) for v in self.bins.values()], dtype=torch.float32)
        print(f'JointBinSampler: #bins={len(self.bins)}  count(min/avg/max)={counts.min():.0f}/{counts.mean():.2f}/{counts.max():.0f}')
        if weighted:
            self.p = counts / counts.sum()
        else:
            self.p = torch.ones_like(counts) / len(counts)
        self.bin_keys = list(self.bins.keys())

    def __iter__(self):
        while True:
            bpos = int(torch.multinomial(self.p, 1))
            k = self.bin_keys[bpos]
            bin_idx = self.bins[k]
            if bin_idx.numel() >= self.batch_size:
                chosen = torch.randperm(len(bin_idx))[:self.batch_size]
            else:
                chosen = torch.randint(len(bin_idx), (self.batch_size,))
            yield bin_idx[chosen].tolist()

    def __len__(self):
        return 2 ** 31
FEATURE_NAMES = ['volume', 'surface_area', 'sphericity', 'fractal_dim', 'heterogeneity_std', 'wavelet_EA', 'wavelet_ED1', 'wavelet_ED2', 'wavelet_detail_ratio']

@dataclass
class Stats:
    x_mean: np.ndarray
    x_std: np.ndarray
    pa_mean: np.ndarray
    pa_std: np.ndarray

    def save(self, path: Path):
        ensure_dir(path.parent)
        np.savez_compressed(str(path), x_mean=self.x_mean.astype(np.float32), x_std=self.x_std.astype(np.float32), pa_mean=self.pa_mean.astype(np.float32), pa_std=self.pa_std.astype(np.float32))

    @staticmethod
    def load(path: Path) -> 'Stats':
        z = np.load(str(path))
        return Stats(x_mean=z['x_mean'].astype(np.float32), x_std=z['x_std'].astype(np.float32), pa_mean=z['pa_mean'].astype(np.float32), pa_std=z['pa_std'].astype(np.float32))

def clip_hu(vol: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    return np.clip(vol.astype(np.float32), float(hu_min), float(hu_max)).astype(np.float32)

def hu_to_hunorm(hu: np.ndarray, hu_clip: Tuple[float, float]) -> np.ndarray:
    hu = clip_hu(hu, hu_clip[0], hu_clip[1])
    hu01 = (hu - hu_clip[0]) / (hu_clip[1] - hu_clip[0] + 1e-06)
    return (hu01 * 2.0 - 1.0).astype(np.float32)

def hunorm_to_hu(hn: np.ndarray, hu_clip: Tuple[float, float]) -> np.ndarray:
    hu01 = (hn.astype(np.float32) + 1.0) * 0.5
    return (hu01 * (hu_clip[1] - hu_clip[0]) + hu_clip[0]).astype(np.float32)

def normalize_x_pa(x: torch.Tensor, pa: torch.Tensor, stats: Stats) -> Tuple[torch.Tensor, torch.Tensor]:
    xm = torch.tensor(stats.x_mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
    xs = torch.tensor(stats.x_std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
    pm = torch.tensor(stats.pa_mean, device=pa.device, dtype=pa.dtype).view(1, -1)
    ps = torch.tensor(stats.pa_std, device=pa.device, dtype=pa.dtype).view(1, -1)
    return ((x - xm) / xs, (pa - pm) / ps)

def denormalize_x(xn: torch.Tensor, stats: Stats) -> torch.Tensor:
    xm = torch.tensor(stats.x_mean, device=xn.device, dtype=xn.dtype).view(1, -1, 1, 1, 1)
    xs = torch.tensor(stats.x_std, device=xn.device, dtype=xn.dtype).view(1, -1, 1, 1, 1)
    return xn * xs + xm

def estimate_stats(crop_dir: Path, crops_csv: Path, *, hu_clip: Tuple[float, float], max_samples: int=256) -> Stats:
    rows: List[dict] = []
    with open(crops_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        raise RuntimeError(f'Empty CSV: {crops_csv}')
    rows = rows[:int(max_samples)]
    xs: List[np.ndarray] = []
    pas: List[np.ndarray] = []
    for r in rows:
        z = np.load(str(crop_dir / r['crop_npz']))
        hu = z['hu'].astype(np.float32)
        m = (z['mask'].astype(np.uint8) > 0).astype(np.float32)
        hn = hu_to_hunorm(hu, hu_clip)
        x = np.stack([m, hn], axis=0).astype(np.float32)
        pa = np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
        xs.append(x)
        pas.append(pa)
    X = np.stack(xs, axis=0)
    PA = np.stack(pas, axis=0)
    x_mean = X.mean(axis=(0, 2, 3, 4)).astype(np.float32)
    x_std = (X.std(axis=(0, 2, 3, 4)) + 1e-06).astype(np.float32)
    pa_mean = PA.mean(axis=0).astype(np.float32)
    pa_std = (PA.std(axis=0) + 1e-06).astype(np.float32)
    return Stats(x_mean=x_mean, x_std=x_std, pa_mean=pa_mean, pa_std=pa_std)

class CropCSVDataset(torch.utils.data.Dataset):

    def __init__(self, crop_dir: Path, crops_csv: Path, *, hu_clip: Tuple[float, float]):
        self.crop_dir = Path(crop_dir)
        self.hu_clip = tuple(hu_clip)
        self.rows: List[dict] = []
        with open(crops_csv, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for r in reader:
                self.rows.append(r)
        if not self.rows:
            raise RuntimeError(f'Empty crops CSV: {crops_csv}')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[int(idx)]
        z = np.load(str(self.crop_dir / r['crop_npz']))
        hu = z['hu'].astype(np.float32)
        m = (z['mask'].astype(np.uint8) > 0).astype(np.float32)
        hn = hu_to_hunorm(hu, self.hu_clip)
        x = np.stack([m, hn], axis=0).astype(np.float32)
        pa = np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
        return (torch.from_numpy(x), torch.from_numpy(pa))

def minibatch_ot_match_x0_to_x1(x0: torch.Tensor, x1: torch.Tensor, *, pool: int=4) -> torch.Tensor:
    if x0.shape != x1.shape:
        raise ValueError('x0 and x1 must have same shape for OT matching.')
    B = x0.shape[0]
    if B <= 1:
        return x0
    if not _HAS_SCIPY:
        return x0
    with torch.no_grad():
        a = x0
        b = x1
        p = int(pool)
        if p > 1:
            a = F.avg_pool3d(a, kernel_size=p, stride=p)
            b = F.avg_pool3d(b, kernel_size=p, stride=p)
        a = a.reshape(B, -1)
        b = b.reshape(B, -1)
        cost = torch.cdist(a, b, p=2).pow(2).float().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        inv = np.empty(B, dtype=np.int64)
        inv[col_ind] = row_ind
        perm = torch.from_numpy(inv).to(device=x0.device, dtype=torch.long)
        return x0[perm]
import ot as pot

def squared_euclidean_distance(x: torch.Tensor, y: torch.Tensor):
    norms_x = torch.einsum('ij,ij->i', x, x)
    norms_y = torch.einsum('ij,ij->i', y, y)
    dots_xy = torch.einsum('ik,jk->ij', x, y)
    return norms_x[:, None] + norms_y[None, :] - 2 * dots_xy

def ot(u: torch.Tensor, x: torch.Tensor, pa: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
    bs = u.shape[0]
    u2, x2 = (u.reshape(bs, -1), x.reshape(bs, -1))
    M = squared_euclidean_distance(u2, x2)
    a = alpha[:bs].detach().cpu().numpy()
    b = beta[:bs].detach().cpu().numpy()
    Mnp = M.detach().cpu().numpy()
    pi = pot.emd(a, b, Mnp)
    pi_t = torch.tensor(pi, device=u.device, dtype=u.dtype)
    choices = torch.multinomial(pi_t.flatten(), num_samples=bs, replacement=True)
    return (u[choices // bs], x[choices % bs], pa[choices % bs])

def flow_matching_loss(model: nn.Module, x1: torch.Tensor, pa: torch.Tensor, *, use_ot: bool=False, ot_pool: int=4) -> torch.Tensor:
    B = x1.shape[0]
    alpha = 1.0 / B * torch.ones(B, device=x1.device)
    beta = alpha.clone()
    x0 = torch.randn_like(x1)
    if bool(use_ot):
        x0, x1, pa = ot(x0, x1, pa, alpha, beta)
    t = torch.rand(B, 1, device=x1.device, dtype=x1.dtype)
    t5 = t.view(B, 1, 1, 1, 1)
    xt = (1.0 - t5) * x0 + t5 * x1
    u = x1 - x0
    v = model(xt, pa, t)
    return torch.mean((v - u) ** 2)

def timestep_embedding(t: torch.Tensor, dim: int, max_period: int=10000) -> torch.Tensor:
    if t.dim() == 2:
        t = t[:, 0]
    tt = t * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half)
    args = tt[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb

class ParentConditioner(nn.Module):

    def __init__(self, pa_dim: int, emb_dim: int, n_tokens: int, cfg_drop_prob: float):
        super().__init__()
        self.pa_dim = int(pa_dim)
        self.emb_dim = int(emb_dim)
        self.n_tokens = int(n_tokens)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.pa_mlp = nn.Sequential(nn.Linear(pa_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.token_mlp = nn.Sequential(nn.Linear(pa_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, n_tokens * emb_dim))
        self.null_pa = nn.Parameter(torch.zeros(pa_dim))

    def maybe_drop_pa(self, pa: torch.Tensor) -> torch.Tensor:
        if not self.training or self.cfg_drop_prob <= 0:
            return pa
        B = pa.shape[0]
        drop = (torch.rand(B, device=pa.device) < self.cfg_drop_prob).float().view(B, 1)
        null = self.null_pa.view(1, -1).expand(B, -1)
        return pa * (1.0 - drop) + null * drop

    def forward(self, pa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pa_in = self.maybe_drop_pa(pa)
        pa_vec = self.pa_mlp(pa_in)
        tok = self.token_mlp(pa_in).view(pa.shape[0], self.n_tokens, self.emb_dim)
        return (pa_vec, tok)

    def null_batch(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.null_pa.view(1, -1).expand(B, -1).to(device=device, dtype=dtype)

class FiLM(nn.Module):

    def __init__(self, emb_dim: int, ch: int):
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * ch)

    def forward(self, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, b = self.proj(emb).chunk(2, dim=1)
        return (s, b)

class CrossAttention3D(nn.Module):

    def __init__(self, ch: int, token_dim: int, n_heads: int=4):
        super().__init__()
        self.ch = int(ch)
        self.token_dim = int(token_dim)
        self.n_heads = int(n_heads)
        assert token_dim % n_heads == 0, 'token_dim must be divisible by n_heads'
        self.dh = token_dim // n_heads
        self.to_q = nn.Conv3d(ch, token_dim, kernel_size=1)
        self.to_k = nn.Linear(token_dim, token_dim)
        self.to_v = nn.Linear(token_dim, token_dim)
        self.to_out = nn.Conv3d(token_dim, ch, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch, eps=1e-05, affine=True)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        L = tokens.shape[1]
        h = self.norm(x)
        q = self.to_q(h)
        q = q.view(B, self.n_heads, self.dh, D * H * W).transpose(2, 3)
        k = self.to_k(tokens)
        v = self.to_v(tokens)
        k = k.view(B, L, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.dh).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(2, 3).contiguous().view(B, self.token_dim, D, H, W)
        out = self.to_out(out)
        return x + out

class BigGANResBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, *, up: bool=False, down: bool=False, use_attn: bool=False, attn_token_dim: int=256, attn_heads: int=4):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.up = bool(up)
        self.down = bool(down)
        self.norm1 = nn.GroupNorm(num_groups=min(8, in_ch), num_channels=in_ch, eps=1e-05, affine=True)
        self.film1 = FiLM(emb_dim, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch, eps=1e-05, affine=True)
        self.film2 = FiLM(emb_dim, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.use_attn = bool(use_attn)
        self.attn = CrossAttention3D(out_ch, token_dim=attn_token_dim, n_heads=attn_heads) if self.use_attn else None
        self.downsample = nn.AvgPool3d(2) if self.down else None

    def _resample(self, x: torch.Tensor) -> torch.Tensor:
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)
        if self.down:
            x = self.downsample(x)
        return x

    def forward(self, x: torch.Tensor, emb: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        x_rs = self._resample(x)
        h = x_rs
        h = self.norm1(h)
        s1, b1 = self.film1(emb)
        h = h * (1.0 + s1[:, :, None, None, None]) + b1[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        s2, b2 = self.film2(emb)
        h = h * (1.0 + s2[:, :, None, None, None]) + b2[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv2(h)
        if self.use_attn:
            h = self.attn(h, tokens)
        return h + self.skip(x_rs)

class BigGANUNet3D_RF(nn.Module):

    def __init__(self, *, in_ch: int=2, base_ch: int=48, ch_mult: Tuple[int, ...]=(1, 2, 4, 8), emb_dim: int=256, pa_dim: int=9, n_parent_tokens: int=8, attn_levels: Tuple[int, ...]=(2, 3), attn_heads: int=4, cfg_drop_prob: float=0.15):
        super().__init__()
        self.in_ch = int(in_ch)
        self.base_ch = int(base_ch)
        self.ch_mult = tuple((int(x) for x in ch_mult))
        self.emb_dim = int(emb_dim)
        self.pa_dim = int(pa_dim)
        self.n_parent_tokens = int(n_parent_tokens)
        self.attn_levels = tuple((int(x) for x in attn_levels))
        self.attn_heads = int(attn_heads)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.in_conv = nn.Conv3d(in_ch, base_ch, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cond = ParentConditioner(pa_dim=pa_dim, emb_dim=emb_dim, n_tokens=n_parent_tokens, cfg_drop_prob=cfg_drop_prob)
        chans: List[int] = [base_ch * m for m in self.ch_mult]
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_c = base_ch
        for lvl, out_c in enumerate(chans):
            use_attn = lvl in self.attn_levels
            self.down_blocks.append(BigGANResBlock3D(in_c, out_c, emb_dim, use_attn=use_attn, attn_token_dim=emb_dim, attn_heads=attn_heads))
            self.down_blocks.append(BigGANResBlock3D(out_c, out_c, emb_dim, use_attn=use_attn, attn_token_dim=emb_dim, attn_heads=attn_heads))
            if lvl != len(chans) - 1:
                self.downsamples.append(BigGANResBlock3D(out_c, out_c, emb_dim, down=True, use_attn=False))
            else:
                self.downsamples.append(nn.Identity())
            in_c = out_c
        mid_c = chans[-1]
        self.mid1 = BigGANResBlock3D(mid_c, mid_c, emb_dim, use_attn=True, attn_token_dim=emb_dim, attn_heads=attn_heads)
        self.mid2 = BigGANResBlock3D(mid_c, mid_c, emb_dim, use_attn=False)
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for lvl in reversed(range(len(chans))):
            out_c = chans[lvl]
            use_attn = lvl in self.attn_levels
            if lvl != len(chans) - 1:
                self.upsamples.append(BigGANResBlock3D(in_c, in_c, emb_dim, up=True, use_attn=False))
            else:
                self.upsamples.append(nn.Identity())
            self.up_blocks.append(BigGANResBlock3D(in_c + out_c, out_c, emb_dim, use_attn=use_attn, attn_token_dim=emb_dim, attn_heads=attn_heads))
            self.up_blocks.append(BigGANResBlock3D(out_c, out_c, emb_dim, use_attn=use_attn, attn_token_dim=emb_dim, attn_heads=attn_heads))
            in_c = out_c
        self.out_norm = nn.GroupNorm(num_groups=min(8, base_ch), num_channels=base_ch, eps=1e-05, affine=True)
        self.out_conv = nn.Conv3d(base_ch, in_ch, kernel_size=3, padding=1)
        self.config = {'arch': 'biggan_unet_rf_3d', 'in_ch': self.in_ch, 'base_ch': self.base_ch, 'ch_mult': self.ch_mult, 'emb_dim': self.emb_dim, 'pa_dim': self.pa_dim, 'n_parent_tokens': self.n_parent_tokens, 'attn_levels': self.attn_levels, 'attn_heads': self.attn_heads, 'cfg_drop_prob': self.cfg_drop_prob}

    def _make_time_emb(self, t: torch.Tensor) -> torch.Tensor:
        te = timestep_embedding(t, dim=self.emb_dim)
        return self.time_mlp(te)

    def forward(self, x: torch.Tensor, pa: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self._make_time_emb(t)
        pa_vec, pa_tokens = self.cond(pa)
        emb = t_emb + 5.0 * pa_vec
        h = self.in_conv(x)
        skips: List[torch.Tensor] = []
        bi = 0
        for lvl in range(len(self.ch_mult)):
            h = self.down_blocks[bi + 0](h, emb, pa_tokens)
            h = self.down_blocks[bi + 1](h, emb, pa_tokens)
            bi += 2
            skips.append(h)
            ds = self.downsamples[lvl]
            if not isinstance(ds, nn.Identity):
                h = ds(h, emb, pa_tokens)
        h = self.mid1(h, emb, pa_tokens)
        h = self.mid2(h, emb, pa_tokens)
        ui = 0
        for lvl_rev, lvl in enumerate(reversed(range(len(self.ch_mult)))):
            up = self.upsamples[lvl_rev]
            if not isinstance(up, nn.Identity):
                h = up(h, emb, pa_tokens)
            skip = skips[lvl]
            h = torch.cat([h, skip], dim=1)
            h = self.up_blocks[ui + 0](h, emb, pa_tokens)
            h = self.up_blocks[ui + 1](h, emb, pa_tokens)
            ui += 2
        out = self.out_norm(h)
        out = F.silu(out)
        return self.out_conv(out)

def euler_solve(ode_func, y0: torch.Tensor, tspan: torch.Tensor) -> torch.Tensor:
    y = y0
    for i in range(1, len(tspan)):
        h = (tspan[i] - tspan[i - 1]).to(dtype=y.dtype)
        y = y + h * ode_func(tspan[i - 1], y)
    return y

def _filter_state_dict_by_shape(model: torch.nn.Module, sd: dict) -> dict:
    msd = model.state_dict()
    kept = {}
    skipped = []
    for k, v in sd.items():
        if k not in msd:
            skipped.append((k, tuple(v.shape), None))
            continue
        if tuple(v.shape) != tuple(msd[k].shape):
            skipped.append((k, tuple(v.shape), tuple(msd[k].shape)))
            continue
        kept[k] = v
    print(f'[ckpt] shape-filter: kept {len(kept)}/{len(sd)} tensors; skipped {len(skipped)}')
    if skipped:
        print('[ckpt] skipped examples (up to 20):')
        for k, sh_ck, sh_model in skipped[:20]:
            print(f'  - {k}: ckpt={sh_ck} model={sh_model}')
    return kept

@torch.no_grad()
def rf_sample_euler(model: BigGANUNet3D_RF, y0: torch.Tensor, pa: torch.Tensor, *, T: int=60, forward: bool=True, cfg_scale: float=1.0) -> torch.Tensor:
    model.eval()
    B = y0.shape[0]
    device = y0.device
    dtype = y0.dtype
    if forward:
        tspan = torch.linspace(0.0, 1.0, int(T) + 1, device=device, dtype=dtype)
    else:
        tspan = torch.linspace(1.0, 0.0, int(T) + 1, device=device, dtype=dtype)
    pa_null = model.cond.null_batch(B, device=device, dtype=pa.dtype)

    def ode(t_scalar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tt = t_scalar.repeat(B).view(B, 1).to(device=device, dtype=dtype)
        s = float(cfg_scale)
        if s == 1.0:
            return model(y, pa, tt)
        v_u = model(y, pa_null, tt)
        v_c = model(y, pa, tt)
        return v_u + s * (v_c - v_u)
    return euler_solve(ode, y0, tspan)
import re
from collections import OrderedDict

def _strip_module_prefix(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith('module.'):
            out[k[len('module.'):]] = v
        else:
            out[k] = v
    return out

def _strip_spectral_norm(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith('.weight_u') or k.endswith('.weight_v'):
            continue
        if k.endswith('.weight_orig'):
            k2 = k[:-len('.weight_orig')] + '.weight'
            out.setdefault(k2, v)
        else:
            out[k] = v
    return out

def _remap_legacy_keys_to_current(sd: dict, *, n_levels: int=4) -> dict:
    out = OrderedDict()

    def _submap(rest: str) -> str:
        rest = rest.replace('n1.', 'norm1.').replace('n2.', 'norm2.')
        rest = rest.replace('c1.', 'conv1.').replace('c2.', 'conv2.')
        rest = rest.replace('c_sc.', 'skip.')
        rest = rest.replace('f1.proj.', 'film1.proj.').replace('f2.proj.', 'film2.proj.')
        return rest
    for k, v in sd.items():
        k2 = k
        if k2.startswith('t_mlp.'):
            k2 = 'time_mlp.' + k2[len('t_mlp.'):]
        if k2.startswith('pa_mlp.'):
            k2 = 'cond.pa_mlp.' + k2[len('pa_mlp.'):]
        if k2 == 'null_pa':
            k2 = 'cond.null_pa'
        if k2.startswith('cond.null_pa.'):
            pass
        m = re.match('^(d|u|m)(\\d+)\\.(.+)$', k2)
        if m:
            typ, idx, rest = (m.group(1), int(m.group(2)), m.group(3))
            rest = _submap(rest)
            if typ == 'd':
                lvl = idx - 1
                base = 2 * lvl
                for bi in (base, base + 1):
                    out.setdefault(f'down_blocks.{bi}.{rest}', v)
                continue
            if typ == 'm':
                if idx == 1:
                    out.setdefault(f'mid1.{rest}', v)
                elif idx == 2:
                    out.setdefault(f'mid2.{rest}', v)
                continue
            if typ == 'u':
                lvl = idx - 1
                base = 2 * lvl
                for bi in (base, base + 1):
                    out.setdefault(f'up_blocks.{bi}.{rest}', v)
                continue
        out[k2] = v
    return dict(out)

def _infer_base_ch_and_ch_mult_from_legacy(sd: dict) -> tuple[int, tuple[int, ...]]:
    base_ch = int(sd['in_conv.weight'].shape[0])
    outs = []
    i = 1
    while f'd{i}.c1.weight' in sd:
        outs.append(int(sd[f'd{i}.c1.weight'].shape[0]))
        i += 1
    if outs:
        ch_mult = tuple((max(1, int(round(o / base_ch))) for o in outs))
    else:
        ch_mult = (1, 2, 4, 8)
    return (base_ch, ch_mult)

def load_model_from_ckpt_smart(ckpt_path: Path, device: torch.device):
    ckpt_path = Path(ckpt_path)
    ck = torch.load(str(ckpt_path), map_location='cpu')
    sd = ck.get('state_dict', ck)
    sd = _strip_module_prefix(sd)
    sd = _strip_spectral_norm(sd)
    stats_ref = ck.get('stats_npz', '') or ck.get('stats', '')
    if not stats_ref:
        raise KeyError("Checkpoint missing stats reference key: expected 'stats_npz' or 'stats'")
    sp = resolve_stats_path(stats_ref, ckpt_path)
    stats = Stats.load(sp)
    is_legacy = any((k.startswith('d1.') for k in sd)) and 't_mlp.0.weight' in sd
    cfg = ck.get('config', {}) or {}
    base_ch = int(cfg.get('base_ch', 48))
    ch_mult = tuple(cfg.get('ch_mult', (1, 2, 4, 8)))
    if is_legacy:
        base_ch, ch_mult = _infer_base_ch_and_ch_mult_from_legacy(sd)
    model = BigGANUNet3D_RF(in_ch=int(cfg.get('in_ch', 2)), base_ch=base_ch, ch_mult=ch_mult, emb_dim=int(cfg.get('emb_dim', 256)), pa_dim=int(cfg.get('pa_dim', len(FEATURE_NAMES))), n_parent_tokens=int(cfg.get('n_parent_tokens', 8)), attn_levels=tuple(cfg.get('attn_levels', (2, 3))), attn_heads=int(cfg.get('attn_heads', 4)), cfg_drop_prob=float(cfg.get('cfg_drop_prob', 0.15))).to(device)
    model = BigGANUNet3D_RF(in_ch=int(cfg.get('in_ch', 2)), base_ch=int(cfg.get('base_ch', 48)), ch_mult=tuple(cfg.get('ch_mult', (1, 2, 4, 8))), emb_dim=int(cfg.get('emb_dim', 256)), pa_dim=int(cfg.get('pa_dim', len(FEATURE_NAMES))), n_parent_tokens=int(cfg.get('n_parent_tokens', 8)), attn_levels=tuple(cfg.get('attn_levels', (2, 3))), attn_heads=int(cfg.get('attn_heads', 4)), cfg_drop_prob=float(cfg.get('cfg_drop_prob', 0.15))).to(device)
    try:
        model.load_state_dict(sd, strict=True)
        print(f'[ckpt] strict load OK: {ckpt_path}')
        return (model, stats, ck)
    except RuntimeError as e:
        print(f'[ckpt] strict load failed, attempting compat remap...\n  {type(e).__name__}: {e}')
    n_levels = len(getattr(model, 'ch_mult', (1, 2, 4, 8)))
    sd2 = _remap_legacy_keys_to_current(sd, n_levels=n_levels)
    sd2 = _filter_state_dict_by_shape(model, sd2)
    missing, unexpected = model.load_state_dict(sd2, strict=False)
    missing, unexpected = model.load_state_dict(sd2, strict=False)
    total = len(model.state_dict())
    loaded = total - len(missing)
    print(f'[ckpt] compat load: loaded ~{loaded}/{total} tensors')
    if unexpected:
        print(f'[ckpt] unexpected (showing up to 20): {unexpected[:20]}')
    if missing:
        print(f'[ckpt] missing (showing up to 20): {missing[:20]}')
    return (model, stats, ck)

def _find_pa_for_npz(crops_csv: Path, npz_path: Path) -> Optional[np.ndarray]:
    if not crops_csv or not Path(crops_csv).exists():
        return None
    target = Path(npz_path).name
    with open(str(crops_csv), 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            if Path(r['crop_npz']).name == target:
                return np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
    return None

def _parse_cf_spec(spec: str) -> Dict[str, float]:
    spec = (spec or '').strip()
    if not spec:
        return {}
    out: Dict[str, float] = {}
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    for p in parts:
        if '=' not in p:
            raise ValueError(f"Bad --cf item '{p}'. Use feature=value,feature2=value2")
        k, v = p.split('=', 1)
        k = k.strip()
        v = v.strip()
        if k not in FEATURE_NAMES:
            raise ValueError(f"Unknown feature '{k}'. Must be one of: {FEATURE_NAMES}")
        out[k] = float(v)
    return out

def _apply_interventions(pa_raw: np.ndarray, interventions: Dict[str, float]) -> np.ndarray:
    pa2 = pa_raw.copy().astype(np.float32)
    name_to_i = {n: i for i, n in enumerate(FEATURE_NAMES)}
    for k, v in interventions.items():
        pa2[name_to_i[k]] = np.float32(v)
    return pa2

def _fmt_interventions(interventions: Dict[str, float]) -> str:
    if not interventions:
        return 'no intervention'
    return ', '.join([f'{k}={v:g}' for k, v in interventions.items()])

def save_mid_png(mask: np.ndarray, hu: np.ndarray, out_png: Path, title: str):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print('[warn] matplotlib not available; skipping PNG save.')
        return
    ensure_dir(out_png.parent)
    z = int(mask.shape[0] // 2)
    fig = plt.figure(figsize=(9, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(hu[z], cmap='gray')
    ax1.imshow(mask[z].astype(np.float32), cmap='Reds', alpha=0.25, vmin=0, vmax=1)
    ax1.set_title(f'{title} (HU mid)')
    ax1.axis('off')
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(mask[z].astype(np.float32), cmap='gray', vmin=0, vmax=1)
    ax2.set_title(f'{title} (mask mid)')
    ax2.axis('off')
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=160)
    plt.close(fig)

def save_cf_tile_png(factual_mask: np.ndarray, factual_hu: np.ndarray, cf_mask: np.ndarray, cf_hu: np.ndarray, out_png: Path, *, title: str):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print('[warn] matplotlib not available; skipping tile PNG save.')
        return
    ensure_dir(out_png.parent)
    z = int(factual_mask.shape[0] // 2)
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    ax[0, 0].imshow(factual_hu[z], cmap='gray')
    ax[0, 0].imshow(factual_mask[z].astype(np.float32), cmap='Reds', alpha=0.25, vmin=0, vmax=1)
    ax[0, 0].set_title('FACTUAL')
    ax[0, 0].axis('off')
    ax[0, 1].imshow(cf_hu[z], cmap='gray')
    ax[0, 1].imshow(cf_mask[z].astype(np.float32), cmap='Reds', alpha=0.25, vmin=0, vmax=1)
    ax[0, 1].set_title('COUNTERFACTUAL')
    ax[0, 1].axis('off')
    ax[1, 0].imshow(factual_mask[z].astype(np.float32), cmap='gray', vmin=0, vmax=1)
    ax[1, 0].set_title('Factual mask (mid)')
    ax[1, 0].axis('off')
    ax[1, 1].imshow(cf_mask[z].astype(np.float32), cmap='gray', vmin=0, vmax=1)
    ax[1, 1].set_title('Counterfactual mask (mid)')
    ax[1, 1].axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=170)
    plt.close(fig)

def save_ckpt(path: Path, model: nn.Module, stats_path: Path, args_dict: dict, step: int):
    ensure_dir(path.parent)
    ckpt = {'state_dict': model.state_dict(), 'config': getattr(model, 'config', {}), 'stats_npz': str(stats_path), 'feature_names': FEATURE_NAMES, 'args': args_dict, 'step': int(step)}
    torch.save(ckpt, str(path))
import os
import numpy as np
import torch
from pathlib import Path
from typing import Tuple

@dataclass
class Stats:
    x_mean: np.ndarray
    x_std: np.ndarray
    pa_mean: np.ndarray
    pa_std: np.ndarray

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(path), x_mean=self.x_mean.astype(np.float32), x_std=self.x_std.astype(np.float32), pa_mean=self.pa_mean.astype(np.float32), pa_std=self.pa_std.astype(np.float32))

    @staticmethod
    def load(path: Path) -> 'Stats':
        z = np.load(str(path))
        return Stats(x_mean=z['x_mean'].astype(np.float32), x_std=z['x_std'].astype(np.float32), pa_mean=z['pa_mean'].astype(np.float32), pa_std=z['pa_std'].astype(np.float32))

    @staticmethod
    def from_dict(d: dict) -> 'Stats':
        return Stats(x_mean=np.asarray(d['x_mean'], dtype=np.float32), x_std=np.asarray(d['x_std'], dtype=np.float32), pa_mean=np.asarray(d['pa_mean'], dtype=np.float32), pa_std=np.asarray(d['pa_std'], dtype=np.float32))
from pathlib import Path

def resolve_stats_path(stats_ref: str, ckpt_path: Path) -> Path:
    sp = Path(stats_ref)
    candidates = []
    if sp.is_absolute():
        candidates.append(sp)
    else:
        candidates.append(sp)
        candidates.append(ckpt_path.parent / sp)
        candidates.append(ckpt_path.parent / sp.name)
        if len(sp.parts) >= 2 and sp.parts[0] == ckpt_path.parent.name:
            candidates.append(ckpt_path.parent / Path(*sp.parts[1:]))
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f'Could not find stats file. Tried:\n  ' + '\n  '.join((str(c) for c in candidates)))

def load_model_from_ckpt(ckpt_path: Path, device: torch.device):
    ckpt_path = Path(ckpt_path)
    ck = torch.load(str(ckpt_path), map_location='cpu')
    stats_ref = ck.get('stats_npz', '') or ck.get('stats', '')
    if not stats_ref:
        raise KeyError("Checkpoint missing stats reference key: expected 'stats_npz' or 'stats'")
    sp = resolve_stats_path(stats_ref, ckpt_path)
    stats = Stats.load(sp)
    cfg = ck.get('config', {})
    model = BigGANUNet3D_RF(in_ch=int(cfg.get('in_ch', 2)), base_ch=int(cfg.get('base_ch', 48)), ch_mult=tuple(cfg.get('ch_mult', (1, 2, 4, 8))), emb_dim=int(cfg.get('emb_dim', 256)), pa_dim=int(cfg.get('pa_dim', len(FEATURE_NAMES))), n_parent_tokens=int(cfg.get('n_parent_tokens', 8)), attn_levels=tuple(cfg.get('attn_levels', (2, 3))), attn_heads=int(cfg.get('attn_heads', 4)), cfg_drop_prob=float(cfg.get('cfg_drop_prob', 0.15))).to(device)
    model.load_state_dict(ck['state_dict'], strict=True)
    return (model, stats, ck)

def _make_scaler(use_amp: bool):
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        try:
            return torch.amp.GradScaler('cuda', enabled=use_amp)
        except Exception:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)

def _autocast_ctx(use_amp: bool, device: torch.device):
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda', enabled=use_amp) if device.type == 'cuda' else torch.amp.autocast('cpu', enabled=False)
    return torch.cuda.amp.autocast(enabled=use_amp)

def cmd_train(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    crop_dir = out_root / 'crops'
    crops_csv = out_root / 'crops.csv'
    if not crop_dir.exists():
        raise SystemExit(f'Missing crops dir: {crop_dir}')
    if not crops_csv.exists():
        raise SystemExit(f'Missing crops CSV: {crops_csv}')
    ensure_dir(out_root)
    stats_path = out_root / 'cf_rf_biggan_stats.npz'
    if stats_path.exists() and (not args.recompute_stats):
        stats = Stats.load(stats_path)
        print(f'[cf] loaded stats: {stats_path}')
    else:
        stats = estimate_stats(crop_dir=crop_dir, crops_csv=crops_csv, hu_clip=tuple(args.hu_clip), max_samples=int(args.stats_samples))
        stats.save(stats_path)
        print(f'[cf] saved stats:  {stats_path}')
    ds = CropCSVDataset(crop_dir, crops_csv, hu_clip=tuple(args.hu_clip))
    if args.use_ot:
        pa_mat = torch.tensor([[float(r[k]) for k in FEATURE_NAMES] for r in ds.rows], dtype=torch.float32)
        batch_sampler = JointBinSampler(data=pa_mat, batch_size=int(args.batch), num_bins=int(args.joint_bins), weighted=True, use_quantiles=True, min_count=1)
        dl = torch.utils.data.DataLoader(ds, batch_sampler=batch_sampler, num_workers=0)
    else:
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        model, stats_from_ckpt, ck = load_model_from_ckpt_smart(Path(args.init_ckpt), device=device)
        if args.use_ckpt_stats:
            stats = stats_from_ckpt
            print(f"[cf] using ckpt stats: {ck.get('stats_npz', ck.get('stats', ''))}")
        print(f"[cf] init from ckpt: {args.init_ckpt} (step={ck.get('step', 'NA')})")
    else:
        model = BigGANUNet3D_RF(in_ch=2, base_ch=args.base_ch, ch_mult=tuple(args.ch_mult), emb_dim=args.emb_dim, pa_dim=len(FEATURE_NAMES), n_parent_tokens=args.n_parent_tokens, attn_levels=tuple(args.attn_levels), attn_heads=args.attn_heads, cfg_drop_prob=args.cfg_drop_prob).to(device)
        print('[cf] training from scratch.')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    use_amp = bool(args.amp and device.type == 'cuda')
    scaler = _make_scaler(use_amp)
    step = 0
    running = 0.0
    model.train()
    out_ckpt = out_root / 'cf_rf_biggan2.pt'
    if args.use_ot and (not _HAS_SCIPY):
        print('[cf] WARNING: --use_ot requested but SciPy not available; OT matching will be skipped.')
    while step < args.steps:
        for x, pa in dl:
            if step >= args.steps:
                break
            x = x.to(device=device, dtype=torch.float32)
            pa = pa.to(device=device, dtype=torch.float32)
            x_n, pa_n = normalize_x_pa(x, pa, stats)
            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(use_amp, device):
                loss = flow_matching_loss(model, x_n, pa_n, use_ot=bool(args.use_ot), ot_pool=int(args.ot_pool))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
            step += 1
            if step % args.log_every == 0:
                print(f'[cf] step {step}/{args.steps} loss={running / args.log_every:.6f}')
                running = 0.0
            if step % args.ckpt_every == 0 or step == args.steps:
                save_ckpt(out_ckpt, model, stats_path, vars(args), step)
                print(f'[cf] saved: {out_ckpt}')
    print('[cf] done.')
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

def _timestep_embedding_01(t01: torch.Tensor, dim: int, max_period: int=10000) -> torch.Tensor:
    if t01.dim() == 2:
        t01 = t01[:, 0]
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=t01.device, dtype=torch.float32) / half)
    args = t01.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb

class FiLM(nn.Module):

    def __init__(self, emb_dim: int, ch: int):
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * ch)

    def forward(self, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, b = self.proj(emb).chunk(2, dim=1)
        return (s, b)

class LegacyResBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, *, down: bool, up: bool, down_k: int=3):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.down = bool(down)
        self.up = bool(up)
        self.norm1 = nn.GroupNorm(num_groups=min(8, self.in_ch), num_channels=self.in_ch)
        self.conv1 = nn.Conv3d(self.in_ch, self.out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=min(8, self.out_ch), num_channels=self.out_ch)
        self.conv2 = nn.Conv3d(self.out_ch, self.out_ch, kernel_size=3, padding=1)
        self.film1 = FiLM(emb_dim, self.in_ch)
        self.film2 = FiLM(emb_dim, self.out_ch)
        self.skip = nn.Conv3d(self.in_ch, self.out_ch, kernel_size=1) if self.in_ch != self.out_ch else nn.Identity()
        if self.down:
            k = int(down_k)
            p = k // 2
            self.downsample = nn.Conv3d(self.out_ch, self.out_ch, kernel_size=k, stride=2, padding=p)
        else:
            self.downsample = None
        self.upsample = nn.Conv3d(self.out_ch, self.out_ch, kernel_size=3, padding=1) if self.up else None

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        s1, b1 = self.film1(emb)
        h = h * (1.0 + s1[:, :, None, None, None]) + b1[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        s2, b2 = self.film2(emb)
        h = h * (1.0 + s2[:, :, None, None, None]) + b2[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv2(h)
        h = h + self.skip(x)
        if self.down and self.downsample is not None:
            h = self.downsample(h)
        if self.up and self.upsample is not None:
            h = F.interpolate(h, scale_factor=2, mode='trilinear', align_corners=False)
            h = self.upsample(h)
        return h

def _pick_heads(token_dim: int) -> int:
    for h in (8, 4, 2, 1):
        if token_dim % h == 0:
            return h
    return 1

class LegacyCondCrossAttention3D_Linear(nn.Module):

    def __init__(self, *, ch: int, cond_dim: int, token_dim: int, token_in_dim: int, n_tokens: int, hidden: int, n_heads: int):
        super().__init__()
        self.ch = int(ch)
        self.cond_dim = int(cond_dim)
        self.token_dim = int(token_dim)
        self.token_in_dim = int(token_in_dim)
        self.n_tokens = int(n_tokens)
        self.n_heads = int(n_heads)
        assert self.token_dim % self.n_heads == 0
        self.dh = self.token_dim // self.n_heads
        self.norm = nn.GroupNorm(num_groups=min(8, self.ch), num_channels=self.ch)
        self.to_q = nn.Linear(self.ch, self.token_dim, bias=False)
        self.to_k = nn.Linear(self.token_in_dim, self.token_dim, bias=False)
        self.to_v = nn.Linear(self.token_in_dim, self.token_dim, bias=False)
        self.to_out = nn.Linear(self.token_dim, self.ch, bias=False)
        self.cond_to_tokens = nn.Sequential(nn.Linear(self.cond_dim, int(hidden)), nn.SiLU(), nn.Linear(int(hidden), int(self.n_tokens) * int(self.token_in_dim)))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        N = D * H * W
        h = self.norm(x)
        h_flat = h.permute(0, 2, 3, 4, 1).reshape(B, N, C)
        q = self.to_q(h_flat)
        toks = self.cond_to_tokens(cond).view(B, self.n_tokens, self.token_in_dim)
        k = self.to_k(toks)
        v = self.to_v(toks)
        q = q.view(B, N, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(B, self.n_tokens, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(B, self.n_tokens, self.n_heads, self.dh).transpose(1, 2)
        attn = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(self.dh))
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, N, self.token_dim)
        out = self.to_out(out).view(B, D, H, W, C).permute(0, 4, 1, 2, 3)
        return x + out

class LegacyCondHelper:

    def __init__(self, null_pa_param: torch.nn.Parameter):
        self._null_pa = null_pa_param

    def null_batch(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._null_pa.view(1, -1).to(device=device, dtype=dtype).expand(B, -1)

class BigGANUNet3D_RF_Legacy(nn.Module):

    def __init__(self, *, sd: Dict[str, torch.Tensor]):
        super().__init__()
        self.in_ch = int(sd['in_conv.weight'].shape[1])
        stem_out = int(sd['in_conv.weight'].shape[0])
        emb_in_dim = int(sd['t_mlp.0.weight'].shape[1])
        emb_dim = int(sd['t_mlp.2.weight'].shape[0])
        self.pa_dim = int(sd['null_pa'].numel())
        pa_hidden = int(sd['pa_mlp.0.weight'].shape[0])
        pa_out_dim = int(sd['pa_mlp.2.weight'].shape[0])
        pa_to_t_in = int(sd['pa_to_t.weight'].shape[1])
        pa_to_t_out = int(sd['pa_to_t.weight'].shape[0])
        assert pa_to_t_out == emb_dim, 'Expected pa_to_t output to match emb_dim'
        self.in_conv = nn.Conv3d(self.in_ch, stem_out, kernel_size=3, padding=1)
        self.t_mlp = nn.Sequential(nn.Linear(emb_in_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.pa_mlp = nn.Sequential(nn.Linear(self.pa_dim, pa_hidden), nn.SiLU(), nn.Linear(pa_hidden, pa_out_dim))
        self.pa_to_t = nn.Linear(pa_to_t_in, pa_to_t_out)
        self.null_pa = nn.Parameter(torch.zeros(self.pa_dim))
        self.cond = LegacyCondHelper(self.null_pa)

        def infer_block(name: str) -> Dict[str, Any]:
            in_c = int(sd[f'{name}.norm1.weight'].shape[0])
            out_c = int(sd[f'{name}.conv1.weight'].shape[0])
            has_down = f'{name}.downsample.weight' in sd
            has_up = f'{name}.upsample.weight' in sd
            down_k = int(sd[f'{name}.downsample.weight'].shape[2]) if has_down else 3
            return {'in_ch': in_c, 'out_ch': out_c, 'down': has_down, 'up': has_up, 'down_k': down_k}
        b = {k: infer_block(k) for k in ['down1', 'down2', 'down3', 'down4', 'mid1', 'mid2', 'up4', 'up3', 'up2', 'up1']}
        self.down1 = LegacyResBlock3D(b['down1']['in_ch'], b['down1']['out_ch'], emb_dim, down=b['down1']['down'], up=False, down_k=b['down1']['down_k'])
        self.down2 = LegacyResBlock3D(b['down2']['in_ch'], b['down2']['out_ch'], emb_dim, down=b['down2']['down'], up=False, down_k=b['down2']['down_k'])
        self.down3 = LegacyResBlock3D(b['down3']['in_ch'], b['down3']['out_ch'], emb_dim, down=b['down3']['down'], up=False, down_k=b['down3']['down_k'])
        self.down4 = LegacyResBlock3D(b['down4']['in_ch'], b['down4']['out_ch'], emb_dim, down=b['down4']['down'], up=False, down_k=b['down4']['down_k'])
        self.mid1 = LegacyResBlock3D(b['mid1']['in_ch'], b['mid1']['out_ch'], emb_dim, down=False, up=False)
        self.mid2 = LegacyResBlock3D(b['mid2']['in_ch'], b['mid2']['out_ch'], emb_dim, down=False, up=False)
        self.up4 = LegacyResBlock3D(b['up4']['in_ch'], b['up4']['out_ch'], emb_dim, down=False, up=b['up4']['up'])
        self.up3 = LegacyResBlock3D(b['up3']['in_ch'], b['up3']['out_ch'], emb_dim, down=False, up=b['up3']['up'])
        self.up2 = LegacyResBlock3D(b['up2']['in_ch'], b['up2']['out_ch'], emb_dim, down=False, up=b['up2']['up'])
        self.up1 = LegacyResBlock3D(b['up1']['in_ch'], b['up1']['out_ch'], emb_dim, down=False, up=b['up1']['up'])

        def infer_attn(name: str) -> Optional[Dict[str, int]]:
            if f'{name}.norm.weight' not in sd:
                return None
            ch = int(sd[f'{name}.norm.weight'].shape[0])
            token_dim = int(sd[f'{name}.to_q.weight'].shape[0])
            token_in_dim = int(sd[f'{name}.to_k.weight'].shape[1])
            cond_dim = int(sd[f'{name}.cond_to_tokens.0.weight'].shape[1])
            hidden = int(sd[f'{name}.cond_to_tokens.0.weight'].shape[0])
            out_features = int(sd[f'{name}.cond_to_tokens.2.weight'].shape[0])
            n_tokens = int(out_features // token_in_dim)
            n_heads = _pick_heads(token_dim)
            return dict(ch=ch, cond_dim=cond_dim, token_dim=token_dim, token_in_dim=token_in_dim, n_tokens=n_tokens, hidden=hidden, n_heads=n_heads)

        def make_attn(name: str) -> nn.Module:
            cfg = infer_attn(name)
            if cfg is None:
                return nn.Identity()
            return LegacyCondCrossAttention3D_Linear(**cfg)
        self.attn16 = make_attn('attn16')
        self.attn8 = make_attn('attn8')
        self.mid_attn = make_attn('mid_attn')
        self.up_attn8 = make_attn('up_attn8')
        self.up_attn16 = make_attn('up_attn16')
        if 'out_norm.weight' in sd:
            out_ch = int(sd['out_norm.weight'].shape[0])
            self.out_norm = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch, eps=1e-05, affine=True)
        else:
            self.out_norm = nn.Identity()
        out_conv_in = int(sd['out_conv.weight'].shape[1])
        self.out_conv = nn.Conv3d(out_conv_in, self.in_ch, kernel_size=3, padding=1)

    def _merge_for_block(self, h: torch.Tensor, skip: torch.Tensor, expect_in: int) -> torch.Tensor:
        if h.shape[1] == expect_in:
            return h
        if h.shape[1] + skip.shape[1] == expect_in:
            return torch.cat([h, skip], dim=1)
        if skip.shape[1] == expect_in:
            return skip
        raise RuntimeError(f'Cannot match expect_in={expect_in} with h={h.shape[1]} skip={skip.shape[1]}')

    def forward(self, x: torch.Tensor, pa: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        t01 = t[:, 0] if t.dim() == 2 else t
        t01 = t01.clamp(0.0, 1.0)
        te = _timestep_embedding_01(t01, dim=self.t_mlp[0].in_features)
        te = self.t_mlp(te)
        pe = self.pa_mlp(pa)
        pe = self.pa_to_t(pe)
        emb = te + pe
        h0 = self.in_conv(x)
        d1 = self.down1(h0, emb)
        d2 = self.down2(d1, emb)
        d2 = self.attn16(d2, emb) if not isinstance(self.attn16, nn.Identity) else d2
        d3 = self.down3(d2, emb)
        d3 = self.attn8(d3, emb) if not isinstance(self.attn8, nn.Identity) else d3
        d4 = self.down4(d3, emb)
        h = self.mid1(d4, emb)
        h = self.mid_attn(h, emb) if not isinstance(self.mid_attn, nn.Identity) else h
        h = self.mid2(h, emb)
        h = self.up4(self._merge_for_block(h, d4, self.up4.in_ch), emb)
        h = self.up_attn8(h, emb) if not isinstance(self.up_attn8, nn.Identity) else h
        h = self.up3(self._merge_for_block(h, d3, self.up3.in_ch), emb)
        h = self.up_attn16(h, emb) if not isinstance(self.up_attn16, nn.Identity) else h
        h = self.up2(self._merge_for_block(h, d2, self.up2.in_ch), emb)
        h = self.up1(self._merge_for_block(h, d1, self.up1.in_ch), emb)
        h = self.out_norm(h)
        h = F.silu(h) if not isinstance(self.out_norm, nn.Identity) else h
        return self.out_conv(h)

def load_model_from_ckpt_compat(ckpt_path: Path, device: torch.device):
    ckpt_path = Path(ckpt_path)
    try:
        return load_model_from_ckpt(ckpt_path, device=device)
    except Exception as e:
        print(f'[compat] modern loader failed: {type(e).__name__}: {e}')
    ck = torch.load(str(ckpt_path), map_location='cpu')
    sd = ck.get('state_dict', ck)
    stats_ref = ck.get('stats_npz', '') or ck.get('stats', '')
    if not stats_ref:
        raise KeyError("Checkpoint missing stats reference key: expected 'stats_npz' or 'stats'")
    sp = resolve_stats_path(stats_ref, ckpt_path)
    stats = Stats.load(sp)
    if 'cond.null_pa' in sd and 'null_pa' not in sd:
        sd = dict(sd)
        sd['null_pa'] = sd.pop('cond.null_pa')
    model = BigGANUNet3D_RF_Legacy(sd=sd).to(device)
    model.load_state_dict(sd, strict=True)
    return (model, stats, ck)

@torch.no_grad()
def cmd_sample(args):
    outdir = Path(args.outdir)
    ensure_dir(outdir)
    device = torch.device(args.device)
    seed_all(args.seed)
    model, stats, ck = load_model_from_ckpt_compat(Path(args.ckpt), device=device)
    model.eval()
    P = len(FEATURE_NAMES)
    crops_csv = Path(args.crops_csv) if args.crops_csv else Path(args.ckpt).parent / 'crops.csv'
    pm = torch.tensor(stats.pa_mean, device=device, dtype=torch.float32).view(1, -1)
    ps = torch.tensor(stats.pa_std, device=device, dtype=torch.float32).view(1, -1)
    if args.factual_npz:
        f_npz = Path(args.factual_npz)
        if not f_npz.exists():
            raise SystemExit(f'Missing factual_npz: {f_npz}')
        z = np.load(str(f_npz))
        if 'hu' not in z or 'mask' not in z:
            raise SystemExit(f"{f_npz} must contain arrays 'hu' and 'mask'.")
        factual_hu = z['hu'].astype(np.float32)
        factual_mask = (z['mask'].astype(np.uint8) > 0).astype(np.uint8)
        hn = hu_to_hunorm(factual_hu, tuple(args.hu_clip))
        x_data = np.stack([factual_mask.astype(np.float32), hn.astype(np.float32)], axis=0)
        x_t = torch.from_numpy(x_data[None]).to(device=device, dtype=torch.float32)
        pa_raw = _find_pa_for_npz(crops_csv, f_npz)
        if pa_raw is None:
            if args.factual_pa_values and len(args.factual_pa_values) == P:
                pa_raw = np.array(args.factual_pa_values, dtype=np.float32)
            else:
                raise SystemExit(f'Could not find parents for {f_npz.name} in {crops_csv}. Provide --factual_pa_values ({P} floats) or set --crops_csv correctly.')
        pa_raw = pa_raw.astype(np.float32)
        pa_t = torch.from_numpy(pa_raw[None]).to(device=device, dtype=torch.float32)
        pa_n = (pa_t - pm) / ps
        x_n, _ = normalize_x_pa(x_t, pa_t, stats)
        z0 = rf_sample_euler(model, y0=x_n, pa=pa_n, T=int(args.gen_T), forward=False, cfg_scale=float(args.cfg_scale_abd))
        base_tag = Path(f_npz).stem
        np.savez_compressed(str(outdir / f'{base_tag}_FACTUAL.npz'), mask=factual_mask.astype(np.uint8), hu=factual_hu.astype(np.float32), pa_raw=pa_raw.astype(np.float32), pa_norm=pa_n.detach().cpu().numpy().astype(np.float32))
        save_json(outdir / f'{base_tag}_FACTUAL.json', {'kind': 'factual', 'factual_npz': str(f_npz), 'feature_names': FEATURE_NAMES, 'pa_raw': pa_raw.tolist(), 'hu_clip': list(map(float, args.hu_clip)), 'gen_T': int(args.gen_T), 'cfg_scale_abd': float(args.cfg_scale_abd)})
        cf_specs = list(args.cf) if args.cf else ['']
        for j, spec in enumerate(cf_specs):
            interventions = _parse_cf_spec(spec)
            pa_cf_raw = _apply_interventions(pa_raw, interventions)
            pa_cf_t = torch.from_numpy(pa_cf_raw[None]).to(device=device, dtype=torch.float32)
            pa_cf_n = (pa_cf_t - pm) / ps
            x_cf_n = rf_sample_euler(model, y0=z0, pa=pa_cf_n, T=int(args.gen_T), forward=True, cfg_scale=float(args.cfg_scale))
            x_cf = denormalize_x(x_cf_n, stats)[0].detach().cpu().numpy()
            cf_mask = (x_cf[0] > float(args.mask_thresh)).astype(np.uint8)
            cf_hu = hunorm_to_hu(x_cf[1], tuple(args.hu_clip)).astype(np.float32)
            tag = f'{base_tag}_CF{j:02d}'
            np.savez_compressed(str(outdir / f'{tag}.npz'), mask=cf_mask.astype(np.uint8), hu=cf_hu.astype(np.float32), pa_factual_raw=pa_raw.astype(np.float32), pa_cf_raw=pa_cf_raw.astype(np.float32), pa_cf_norm=pa_cf_n.detach().cpu().numpy().astype(np.float32), interventions_json=json.dumps(interventions), cfg_scale=float(args.cfg_scale), cfg_scale_abd=float(args.cfg_scale_abd), gen_T=int(args.gen_T), mask_thresh=float(args.mask_thresh), hu_clip=np.array(args.hu_clip, dtype=np.float32))
            title = f'FACTUAL vs COUNTERFACTUAL | {f_npz.name} | do({_fmt_interventions(interventions)})'
            save_json(outdir / f'{tag}.json', {'kind': 'counterfactual', 'tag': tag, 'factual_npz': str(f_npz), 'feature_names': FEATURE_NAMES, 'interventions': interventions, 'interventions_text': _fmt_interventions(interventions), 'pa_factual_raw': pa_raw.tolist(), 'pa_cf_raw': pa_cf_raw.tolist(), 'cfg_scale': float(args.cfg_scale), 'cfg_scale_abd': float(args.cfg_scale_abd), 'gen_T': int(args.gen_T), 'mask_thresh': float(args.mask_thresh), 'hu_clip': list(map(float, args.hu_clip))})
            if args.save_tile:
                save_cf_tile_png(factual_mask=factual_mask, factual_hu=factual_hu, cf_mask=cf_mask, cf_hu=cf_hu, out_png=outdir / f'{tag}_TILE.png', title=title)
            if args.save_png:
                save_mid_png(cf_mask, cf_hu, outdir / f'{tag}.png', title=title)
            print(f'[cf {tag}] saved (do({_fmt_interventions(interventions)}))')
        print('[sample] counterfactual generation complete.')
        return
    rows: List[dict] = []
    if crops_csv.exists():
        with open(crops_csv, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    rng = np.random.RandomState(args.seed + 1234)

    def get_pa_raw(i: int) -> Tuple[np.ndarray, dict]:
        if args.pa_values and len(args.pa_values) > 0:
            if len(args.pa_values) != P:
                raise SystemExit(f'--pa_values must have {P} floats in FEATURE_NAMES order: {FEATURE_NAMES}')
            pa_raw = np.array(args.pa_values, dtype=np.float32)
            return (pa_raw, {'pa_source': 'manual', 'pa_values': pa_raw.tolist(), 'feature_names': FEATURE_NAMES})
        if rows:
            r = rows[int(rng.randint(0, len(rows)))]
            pa_raw = np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
            return (pa_raw, {'pa_source': 'random_row', 'pa_values': pa_raw.tolist(), 'feature_names': FEATURE_NAMES})
        pa_raw = (stats.pa_mean + stats.pa_std * rng.normal(size=(P,)).astype(np.float32)).astype(np.float32)
        return (pa_raw, {'pa_source': 'stats_noise', 'pa_values': pa_raw.tolist(), 'feature_names': FEATURE_NAMES})
    for i in range(int(args.n_samples)):
        pa_raw, meta = get_pa_raw(i)
        pa_t = torch.from_numpy(pa_raw[None]).to(device=device, dtype=torch.float32)
        pa_n = (pa_t - pm) / ps
        y0 = torch.randn(1, 2, args.crop_size, args.crop_size, args.crop_size, device=device, dtype=torch.float32)
        x_n = rf_sample_euler(model, y0=y0, pa=pa_n, T=int(args.gen_T), forward=True, cfg_scale=float(args.cfg_scale))
        x = denormalize_x(x_n, stats)[0].detach().cpu().numpy()
        mask = (x[0] > float(args.mask_thresh)).astype(np.uint8)
        hu = hunorm_to_hu(x[1], tuple(args.hu_clip)).astype(np.float32)
        tag = f's{i:04d}'
        np.savez_compressed(str(outdir / f'{tag}.npz'), mask=mask.astype(np.uint8), hu=hu.astype(np.float32), pa_raw=pa_raw.astype(np.float32), pa_norm=pa_n.detach().cpu().numpy().astype(np.float32), cfg_scale=float(args.cfg_scale), gen_T=int(args.gen_T), mask_thresh=float(args.mask_thresh), hu_clip=np.array(args.hu_clip, dtype=np.float32))
        save_json(outdir / f'{tag}.json', {'kind': 'sample', 'sample': i, **meta, 'cfg_scale': float(args.cfg_scale), 'gen_T': int(args.gen_T), 'mask_thresh': float(args.mask_thresh), 'hu_clip': list(map(float, args.hu_clip))})
        if args.save_png:
            save_mid_png(mask, hu, outdir / f'{tag}.png', title=f'{tag} cfg={float(args.cfg_scale):.2f}')
        print(f'[sample {tag}] saved')
    print('[sample] done.')

def build_parser():
    p = argparse.ArgumentParser(description='Train/finetune: counterfactual rectified-flow BigGAN U-Net (3D) with FiLM + cross-attn to parents + optional OT training, + sampling with CFG, + counterfactuals from factual crops.')
    sub = p.add_subparsers(dest='cmd', required=True)
    tr = sub.add_parser('train', help='Train or finetune the counterfactual RF model (BigGAN U-Net)')
    tr.add_argument('--out_root', type=str, default='out_rf_cfsecond', help='Folder containing crops/ and crops.csv (and where ckpts are written)')
    tr.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    tr.add_argument('--recompute_stats', action='store_true')
    tr.add_argument('--stats_samples', type=int, default=256)
    tr.add_argument('--steps', type=int, default=1000)
    tr.add_argument('--batch', type=int, default=4)
    tr.add_argument('--lr', type=float, default=0.0002)
    tr.add_argument('--wd', type=float, default=0.0001)
    tr.add_argument('--grad_clip', type=float, default=1.0)
    tr.add_argument('--amp', action='store_true')
    tr.add_argument('--log_every', type=int, default=50)
    tr.add_argument('--ckpt_every', type=int, default=100)
    tr.add_argument('--use_ot', action='store_true', help='Use minibatch OT matching (Hungarian) between x0 and x1 (batch should be small)')
    tr.add_argument('--ot_pool', type=int, default=4, help='AvgPool factor before OT cost computation (bigger = cheaper)')
    tr.add_argument('--init_ckpt', type=str, default='', help='Optional ckpt path to finetune from')
    tr.add_argument('--use_ckpt_stats', action='store_true', help='If set, use stats embedded in init_ckpt')
    tr.add_argument('--joint_bins', type=int, default=12, help='Bins per feature for JointBinSampler (used when --use_ot).')
    tr.add_argument('--base_ch', type=int, default=16)
    tr.add_argument('--ch_mult', type=int, nargs='+', default=[1, 2, 4, 8])
    tr.add_argument('--emb_dim', type=int, default=256)
    tr.add_argument('--n_parent_tokens', type=int, default=8)
    tr.add_argument('--attn_levels', type=int, nargs='+', default=[1, 2, 3], help='Which resolution levels use cross-attn (0=highest res)')
    tr.add_argument('--attn_heads', type=int, default=4)
    tr.add_argument('--cfg_drop_prob', type=float, default=0.15, help='Parent-drop probability for CFG training')
    sp = sub.add_parser('sample', help='Sample from trained RF model OR generate counterfactuals from a factual crop')
    sp.add_argument('--ckpt', type=str, required=True)
    sp.add_argument('--outdir', type=str, default='rf_samples')
    sp.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    sp.add_argument('--seed', type=int, default=0)
    sp.add_argument('--crop_size', type=int, default=64)
    sp.add_argument('--n_samples', type=int, default=8)
    sp.add_argument('--gen_T', type=int, default=60)
    sp.add_argument('--cfg_scale', type=float, default=2.5, help='CFG scale for forward sampling/prediction (0=uncond, 1=cond, >1 stronger)')
    sp.add_argument('--cfg_scale_abd', type=float, default=0.0, help='CFG scale used during abduction (reverse ODE) for factual->noise')
    sp.add_argument('--mask_thresh', type=float, default=0.5)
    sp.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    sp.add_argument('--save_png', action='store_true', help='Save per-sample mid-slice PNGs')
    sp.add_argument('--save_tile', action='store_true', help='Save FACTUAL vs COUNTERFACTUAL tiled PNGs (only in factual mode)')
    sp.add_argument('--crops_csv', type=str, default='', help='Optional crops.csv path used to draw random parent vectors and factual lookup')
    sp.add_argument('--pa_values', type=float, nargs='*', default=[], help=f'Optional explicit parents vector in FEATURE_NAMES order: {FEATURE_NAMES}')
    sp.add_argument('--factual_npz', type=str, default='', help='If set: generate counterfactuals from this factual crop .npz (must contain hu, mask)')
    sp.add_argument('--factual_pa_values', type=float, nargs='*', default=[], help=f'Optional RAW parents for factual (if CSV lookup fails). Must be len={len(FEATURE_NAMES)} in FEATURE_NAMES order.')
    sp.add_argument('--cf', type=str, action='append', default=[], help="Counterfactual interventions like 'volume=1200,sphericity=0.82'. Repeat --cf for multiple CFs.")
    return p

def main():
    args = build_parser().parse_args()
    if args.cmd == 'train':
        cmd_train(args)
    elif args.cmd == 'sample':
        cmd_sample(args)
    else:
        raise SystemExit('Unknown cmd')
if __name__ == '__main__':
    main()
