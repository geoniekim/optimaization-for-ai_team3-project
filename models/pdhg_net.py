"""PDHG-Net (Li et al., ICML 2024, "PDHG-Unrolled Learning-to-Optimize Method for Large-Scale LP").

A 4-layer unrolled PDHG network on the bipartite variable/constraint graph.  Its output is used as a warm
start for PDLP ("PDHG-Net + PDLP") or for the GPU restarted PDHG ("PDHG-Net + GPU-PDHG").

Layer (channel width d, G/h/c in network coordinates):
    x <- ReLU( U x - tau (c - G^T U' y) )
    y <- ReLU( V y + sigma (h - 2 G W x_new + G V' x_old) )        (no ReLU on the duals of equality rows)
Inputs (paper App. D, Table 7): variables (lb, ub, c), constraints (one-hot [<=, =, >=], rhs), each scalar
encoded by 16 sin/cos channels -> 48 / 64 input features.

Two input variants (only diagonal rescalings that keep the LP solution set):
  * 'pagerank' : q = n x and rows R = diag(-1, ..., -1, 1/n);  dual head starts at 0 (min-norm dual y* = 0)
  * 'general'  : <= rows negated, rows divided by their l2 norm and the whole matrix by kappa = ||G||_2,
                 objective divided by ||c||_inf   (used for IP / WA)
"""
import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from models.sparse_ops import spmm, torch_csr

UB_SENTINEL = 10.0          # finite stand-in for an infinite upper bound in the input features


# ----------------------------------------------------------------------------- network
class PDHGLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.Ukx, self.Uky, self.Vky, self.Wkx, self.Vkx = (nn.Linear(width, width) for _ in range(5))
        for lin in (self.Ukx, self.Uky, self.Vky, self.Wkx, self.Vkx):
            nn.init.eye_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.raw_tau = nn.Parameter(torch.tensor(math.log(math.expm1(0.03))))      # softplus -> 0.03
        self.raw_sigma = nn.Parameter(torch.tensor(math.log(math.expm1(0.05))))    # softplus -> 0.05

    def forward(self, x, y, batch):
        tau, sigma = F.softplus(self.raw_tau), F.softplus(self.raw_sigma)
        G, GT = batch['G'], batch['GT']
        x_new = F.relu(self.Ukx(x) - tau * (batch['c'] - spmm(GT, G, self.Uky(y))))
        y_pre = self.Vky(y) + sigma * (batch['h'] - 2.0 * spmm(G, GT, self.Wkx(x_new)) + spmm(G, GT, self.Vkx(x)))
        y_new = torch.where(batch['ineq_mask'], F.relu(y_pre), y_pre)
        return x_new, y_new


class PDHGNet(nn.Module):
    """forward(batch) -> (primal, dual) in network coordinates; see `predict_initial` for original coordinates."""

    def __init__(self, width=64, depth=4, variant='general'):
        super().__init__()
        if variant not in ('general', 'pagerank'):
            raise ValueError(variant)
        self.width, self.depth, self.variant = int(width), int(depth), variant
        head_bias = variant == 'general'
        self.var_embedding = nn.Sequential(nn.Linear(48, width), nn.ReLU())
        self.cons_embedding = nn.Sequential(nn.Linear(64, width), nn.ReLU())
        self.layers = nn.ModuleList(PDHGLayer(width) for _ in range(depth))
        self.primal_head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1, bias=head_bias))
        self.dual_head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1, bias=head_bias))
        if variant == 'pagerank':
            nn.init.zeros_(self.dual_head[-1].weight)          # start at the minimum-norm dual optimum y = 0

    def forward(self, batch):
        x = self.var_embedding(batch['var_feat'])
        y = self.cons_embedding(batch['con_feat'])
        for layer in self.layers:
            x, y = layer(x, y, batch)
        return self.primal_head(x), self.dual_head(y) / batch['kappa']

    def config(self):
        return dict(model='PDHGNet', width=self.width, depth=self.depth, variant=self.variant)


def variant_for(family):
    return 'pagerank' if family == 'PR' else 'general'


# ----------------------------------------------------------------------------- input features
def fourier_features(values, dim=16):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('input features contain NaN/inf')
    freqs = 10000.0 ** (2.0 * np.arange(dim // 2) / dim)
    ang = 0.5 * values[..., None] / freqs
    enc = np.empty(values.shape + (dim,), dtype=np.float64)
    enc[..., 0::2] = np.sin(ang)
    enc[..., 1::2] = np.cos(ang)
    return enc.reshape(values.shape[0], -1).astype(np.float32)


def _spectral_norm(G, iters=30):
    v = np.random.default_rng(0).standard_normal(G.shape[1])
    v /= np.linalg.norm(v)
    s = 1.0
    for _ in range(iters):
        w = G.T @ (G @ v)
        nw = max(np.linalg.norm(w), 1e-300)
        s, v = math.sqrt(nw), w / nw
    return max(s, 1e-12)


def _prepare_pagerank(lp, device, include_targets):
    n = int(lp['n'])
    A = sp.csr_matrix(lp['A'], dtype=np.float64)
    m = A.shape[0]
    if A.shape != (n + 1, n):
        raise ValueError(f'PageRank LP must have A of shape (n+1, n), got {A.shape}')
    b = np.asarray(lp['con_hi'], dtype=np.float64)
    c = np.asarray(lp['c'], dtype=np.float64)
    scale = float(n)
    row_scale = -np.ones(m)
    row_scale[-1] = 1.0 / scale
    G = sp.diags(row_scale) @ A
    h = scale * row_scale * b
    c_net = c / scale
    dual_back = scale * row_scale
    var_s = np.column_stack((np.zeros(n), np.full(n, UB_SENTINEL), c_net))
    con_s = np.zeros((m, 4))
    con_s[:-1, 2] = 1.0                       # >= rows (after negation)
    con_s[-1, 1] = 1.0                        # equality row sum(x) = 1
    con_s[:, 3] = h
    ineq = np.ones((m, 1), dtype=bool)
    ineq[-1, 0] = False
    batch = dict(n=n, m=m, G=torch_csr(G, device), GT=torch_csr(G.T, device),
                 c=torch.as_tensor(c_net[:, None], dtype=torch.float32, device=device),
                 h=torch.as_tensor(h[:, None], dtype=torch.float32, device=device),
                 var_feat=torch.as_tensor(fourier_features(var_s), device=device),
                 con_feat=torch.as_tensor(fourier_features(con_s), device=device),
                 ineq_mask=torch.as_tensor(ineq, device=device), kappa=1.0, primal_scale=scale,
                 dual_back=torch.as_tensor(dual_back[:, None], dtype=torch.float32, device=device))
    if include_targets:
        batch['x_target'] = torch.as_tensor((scale * lp['x_star'])[:, None], dtype=torch.float32, device=device)
        batch['y_target'] = torch.as_tensor((lp['y_star'] / dual_back)[:, None], dtype=torch.float32, device=device)
    return batch


def _prepare_general(lp, device, include_targets):
    A = sp.csr_matrix(lp['A'], dtype=np.float64)
    lo, hi = np.asarray(lp['con_lo'], float), np.asarray(lp['con_hi'], float)
    eq = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
    ge = np.isfinite(lo) & ~np.isfinite(hi)
    le = ~np.isfinite(lo) & np.isfinite(hi)
    if not np.all(eq | ge | le):
        raise ValueError('ranged rows (both sides finite and different) are not supported')
    R = np.where(le, -1.0, 1.0)
    h0 = np.where(le, -hi, lo)
    row_norm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    D = 1.0 / np.where(row_norm > 0, row_norm, 1.0)
    c = np.asarray(lp['c'], float)
    s_c = float(np.abs(c).max()) if np.abs(c).max() > 0 else 1.0
    G = (sp.diags(R * D) @ A).tocsr()
    kappa = _spectral_norm(G)          # unrolled layers stay stable (tau*sigma*||G||^2 < 1) for any problem size
    G = (G / kappa).tocsr()
    h = R * D * h0 / kappa
    c_net = c / s_c
    dual_back = R * s_c * D
    lb, ub = np.asarray(lp['var_lo'], float), np.asarray(lp['var_hi'], float)
    var_s = np.column_stack((lb, np.where(np.isfinite(ub), ub, UB_SENTINEL), c_net))
    con_s = np.column_stack((le, eq, ge, h)).astype(np.float64)
    batch = dict(n=int(lp['n']), m=int(lp['m']), G=torch_csr(G, device), GT=torch_csr(G.T, device),
                 c=torch.as_tensor(c_net[:, None], dtype=torch.float32, device=device),
                 h=torch.as_tensor(h[:, None], dtype=torch.float32, device=device),
                 var_feat=torch.as_tensor(fourier_features(var_s), device=device),
                 con_feat=torch.as_tensor(fourier_features(con_s), device=device),
                 ineq_mask=torch.as_tensor(~eq[:, None], device=device), kappa=float(kappa), primal_scale=1.0,
                 lb=torch.as_tensor(lb[:, None], dtype=torch.float32, device=device),
                 ub=torch.as_tensor(np.where(np.isfinite(ub), ub, np.finfo(np.float32).max)[:, None],
                                    dtype=torch.float32, device=device),
                 dual_back=torch.as_tensor(dual_back[:, None], dtype=torch.float32, device=device))
    if include_targets:
        batch['x_target'] = torch.as_tensor(lp['x_star'][:, None], dtype=torch.float32, device=device)
        batch['y_target'] = torch.as_tensor((lp['y_star'] / dual_back)[:, None], dtype=torch.float32, device=device)
    return batch


def prepare_input(lp, device, include_targets=False):
    """LP dict (data/dataset.py format) -> network input batch."""
    prep = _prepare_pagerank if lp['family'] == 'PR' else _prepare_general
    return prep(lp, device, include_targets)


# ----------------------------------------------------------------------------- output -> warm start
def project_simplex(v):
    """Euclidean projection onto {x >= 0, sum x = 1} (PageRank primal feasibility)."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    o = np.sort(v)[::-1]
    cs = np.cumsum(o) - 1.0
    act = o - cs / np.arange(1, v.size + 1) > 0
    if not act.any():
        return np.full(v.size, 1.0 / v.size)
    rho = int(np.flatnonzero(act)[-1])
    p = np.maximum(v - cs[rho] / (rho + 1.0), 0.0)
    s = p.sum()
    return p / s if s > 0 and np.isfinite(s) else np.full(v.size, 1.0 / v.size)


@torch.no_grad()
def predict_initial(model, lp, device):
    """PDHG-Net warm start (x0, y0) in ORIGINAL LP coordinates (input build + forward + post-processing).

    PageRank: x0 projected onto the simplex, y0 <= 0 on the <= rows.
    General : x0 clipped to [lb, ub], y0 >= 0 on >= rows and <= 0 on <= rows.
    """
    batch = prepare_input(lp, device, include_targets=False)
    q, v = model(batch)
    if lp['family'] == 'PR':
        x0 = (q / batch['primal_scale']).cpu().numpy().reshape(-1).astype(np.float64)
        y0 = (v * batch['dual_back']).cpu().numpy().reshape(-1).astype(np.float64)
        x0 = project_simplex(x0)
        y0[:-1] = np.minimum(y0[:-1], 0.0)
    else:
        x = torch.minimum(torch.maximum(q, batch['lb']), batch['ub'])
        x0 = x.cpu().numpy().reshape(-1).astype(np.float64)
        y0 = (v * batch['dual_back']).cpu().numpy().reshape(-1).astype(np.float64)
        lo, hi = np.asarray(lp['con_lo']), np.asarray(lp['con_hi'])
        y0 = np.where(~np.isfinite(hi), np.maximum(y0, 0.0), y0)
        y0 = np.where(~np.isfinite(lo), np.minimum(y0, 0.0), y0)
    del batch
    return x0, y0
