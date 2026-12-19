"""DU-PDHG-Net: deep-unrolled PDHG network (4 stages x 8 layers = 32 layers).

Each layer updates two streams together.
  * latent stream z (width 64): a PDHG-Net layer + LayerNorm, with residual feedback
        [x, c - G^T y, x at lower bound, x at upper bound]  and  [y, h - G x, is-inequality]
  * explicit stream (x, y): an exact PDHG step plus a bounded learned correction
        x+ = clip_[l,u]( x - tau_k (c - G^T y) + beta_k tanh(P_x z_x) ),   u = x+ + theta_k (x+ - x),  theta_k in [0.5, 1]
        y+ = Pi_Y( y + sigma_k (h - G u) + gamma_k tanh(P_y z_y) )          (Pi_Y: y >= 0 on inequality rows)
        tau_k = rho_k / omega_k,  sigma_k = rho_k omega_k,  rho_k = 0.99 sigmoid(a_k)  ->  tau sigma < 1 (||G|| <= 1)
        omega_k = omega_0 exp(b_k),  omega_0 = ||c~|| / ||h~||  (instance-dependent primal weight)
  * initialisation beta = gamma = 0, theta ~ 1: the untrained network is exactly 32 PDHG steps.
  * output of a stage: softmax-weighted average of its 8 iterates (no MLP head).  The next stage starts from
    the last iterate.  Weights of the 5 latent matrices are shared inside a stage.
Coordinates: the GpuLP scaling of solvers/gpu_pdhg.py (Ruiz + l2 + kappa + rhs/objective normalisation).

Losses (used by training/train_du_pdhg_net.py)
  * sup_loss : relative MSE to the scaled labels
  * kkt_loss : sum of log10(1e-6 + r), r in {primal, dual, gap} of the ORIGINAL-coordinate PDLP measure
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.sparse_ops import spmm

UB_SENTINEL = 10.0


def _csr(crow, col, val, shape):
    return torch.sparse_csr_tensor(crow, col, val, size=shape)


def fourier(values, dim=16):
    """16 sin/cos channels per scalar feature (same frequencies as PDHG-Net)."""
    freqs = 10000.0 ** (2.0 * torch.arange(dim // 2, device=values.device, dtype=values.dtype) / dim)
    ang = 0.5 * values[..., None] / freqs
    return torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1).reshape(values.shape[0], -1)


def make_batch(S, lp=None):
    """GpuLP (fp64) -> network input (fp32 values, int32 indices).  With `lp`, scaled labels are added."""
    crow, col, crowT, colT, _ = S._struct
    G = _csr(crow.int(), col.int(), S.G.values().float(), (S.m, S.n))
    GT = _csr(crowT.int(), colT.int(), S.GT.values().float(), (S.n, S.m))
    l, u = S.l.float()[:, None], S.u.float()[:, None]
    lf, uf = torch.isfinite(l), torch.isfinite(u)
    c, h = S.c.float()[:, None], S.h.float()[:, None]
    is_le = (~S.lo_f & S.hi_f).float()[:, None]
    hn, cn = float(S.h.norm()), float(S.c.norm())
    B = dict(n=S.n, m=S.m, G=G, GT=GT, c=c, h=h, l=l, u=u, lf=lf, uf=uf,
             l0=torch.where(lf, l, 0.0), u0=torch.where(uf, u, 0.0),
             ineq=S.ineq[:, None], ineqf=S.ineq.float()[:, None],
             var_s=torch.cat((torch.where(lf, l, 0.0), torch.where(uf, u, UB_SENTINEL), c), 1),
             con_s=torch.cat((is_le, S.eq.float()[:, None], (S.ineq.float()[:, None] - is_le), h), 1),
             hn=hn, cn=cn, omega0=(cn / hn if hn > 1e-12 and cn > 1e-12 else 1.0),
             # diagonal weights that map scaled residuals back to the original-coordinate KKT measure (exact)
             wp=(S.s_c / S.y_back.abs()).float()[:, None], wd=(S.s_c / S.x_back).float()[:, None],
             s_c=S.s_c, bnorm=S.bnorm, cnorm=S.cnorm)
    if lp is not None:
        dev = S.device
        B['xt'] = (torch.as_tensor(lp['x_star'], dtype=torch.float64, device=dev) / S.x_back).float()[:, None]
        B['yt'] = (torch.as_tensor(lp['y_star'], dtype=torch.float64, device=dev) / S.y_back).float()[:, None]
    return B


def proj_x(x, B):
    return torch.minimum(torch.maximum(x, B['l']), B['u'])


def proj_y(y, B):
    return torch.where(B['ineq'], y.clamp(min=0), y)


class Stage(nn.Module):
    """Latent-stream weights shared by the 8 layers of one stage."""

    def __init__(self, d):
        super().__init__()
        self.U, self.U2, self.V, self.W, self.V2 = (nn.Linear(d, d) for _ in range(5))
        for lin in (self.U, self.U2, self.V, self.W, self.V2):
            nn.init.eye_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.fx, self.fy = nn.Linear(4, d), nn.Linear(3, d)              # residual feedback
        for lin in (self.fx, self.fy):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.px, self.py = nn.Linear(d, 1, bias=False), nn.Linear(d, 1, bias=False)   # corrections P_x, P_y
        self.nx, self.ny = nn.LayerNorm(d), nn.LayerNorm(d)
        nn.init.normal_(self.px.weight, std=0.01)
        nn.init.normal_(self.py.weight, std=0.01)


class DUPDHGNet(nn.Module):
    def __init__(self, width=64, stages=4, layers_per_stage=8):
        super().__init__()
        self.width, self.n_stages, self.lps = int(width), int(stages), int(layers_per_stage)
        d, L = self.width, self.n_stages * self.lps
        self.var_emb = nn.Sequential(nn.Linear(48, d), nn.ReLU())
        self.con_emb = nn.Sequential(nn.Linear(64, d), nn.ReLU())
        self.stages = nn.ModuleList(Stage(d) for _ in range(self.n_stages))
        self.a = nn.Parameter(torch.full((L,), math.log(0.909 / 0.091)))      # rho ~ 0.9
        self.b = nn.Parameter(torch.zeros(L))                                    # omega = omega0 exp(b)
        self.th = nn.Parameter(torch.full((L,), 4.0))                            # theta = 0.5 + 0.5 sigmoid ~ 0.99
        self.beta = nn.Parameter(torch.zeros(L))
        self.gamma = nn.Parameter(torch.zeros(L))
        self.lt = nn.Parameter(torch.full((L,), math.log(math.expm1(0.03))))    # latent tau, sigma
        self.ls = nn.Parameter(torch.full((L,), math.log(math.expm1(0.05))))
        self.avg = nn.Parameter(torch.linspace(-3.0, 3.0, self.lps).repeat(self.n_stages, 1))   # stage averaging

    def config(self):
        return dict(model='DUPDHGNet', width=self.width, stages=self.n_stages, layers_per_stage=self.lps)

    def _layer(self, k, st, zx, zy, x, y, B):
        G, GT = B['G'], B['GT']
        g = B['c'] - spmm(GT, G, y)                 # reduced cost
        r = B['h'] - spmm(G, GT, x)                 # constraint residual
        fx = torch.cat((x, g, (x <= B['l'] + 1e-6).float(), (x >= B['u'] - 1e-6).float()), 1)
        fy = torch.cat((y, r, B['ineqf']), 1)
        zxh, zyh = zx + st.fx(fx), zy + st.fy(fy)
        lt, ls = F.softplus(self.lt[k]), F.softplus(self.ls[k])
        zx2 = st.nx(F.relu(st.U(zxh) - lt * (B['c'] - spmm(GT, G, st.U2(zyh)))))
        zy2 = st.V(zyh) + ls * (B['h'] - spmm(G, GT, 2.0 * st.W(zx2) - st.V2(zxh)))
        zy2 = st.ny(torch.where(B['ineq'], F.relu(zy2), zy2))
        rho = 0.99 * torch.sigmoid(self.a[k])
        om = B['omega0'] * torch.exp(self.b[k])
        xn = proj_x(x - (rho / om) * g + self.beta[k] * torch.tanh(st.px(zx2)), B)
        un = xn + (0.5 + 0.5 * torch.sigmoid(self.th[k])) * (xn - x)
        yn = proj_y(y + (rho * om) * (B['h'] - spmm(G, GT, un)) + self.gamma[k] * torch.tanh(st.py(zy2)), B)
        return zx2, zy2, xn, yn

    def forward(self, B, n_stages=None):
        """Returns the list of stage outputs [(x, y), ...] in scaled coordinates; the last one is the prediction."""
        n_stages = self.n_stages if n_stages is None else int(n_stages)
        zx = self.var_emb(fourier(B['var_s']))
        zy = self.con_emb(fourier(B['con_s']))
        x = proj_x(torch.zeros(B['n'], 1, device=zx.device), B)
        y = torch.zeros(B['m'], 1, device=zx.device)
        outs = []
        for s in range(n_stages):
            st, xs, ys = self.stages[s], [], []
            for j in range(self.lps):
                k = s * self.lps + j
                if self.training:
                    zx, zy, x, y = checkpoint(self._layer, k, st, zx, zy, x, y, B, use_reentrant=False)
                else:
                    zx, zy, x, y = self._layer(k, st, zx, zy, x, y, B)
                xs.append(x)
                ys.append(y)
            w = torch.softmax(self.avg[s], 0)
            outs.append((sum(wi * xi for wi, xi in zip(w, xs)), sum(wi * yi for wi, yi in zip(w, ys))))
        return outs


# ----------------------------------------------------------------------------- losses
def sup_loss(x, y, B, dual_weight=1.0):
    lx = ((x - B['xt']) ** 2).mean() / ((B['xt'] ** 2).mean() + 1e-12)
    m2 = (B['yt'] ** 2).mean()
    ly = ((y - B['yt']) ** 2).mean() / (1.01 * m2 if float(m2) > 0 else 1.0)   # y* = 0 (PageRank) -> denominator 1
    return lx + float(dual_weight) * ly


def kkt_parts(x, y, B):
    """Original-coordinate relative (primal, dual, gap) residuals, differentiable (= PDLP termination measure)."""
    G, GT = B['G'], B['GT']
    Gx = spmm(G, GT, x)
    viol = torch.where(B['ineq'], F.relu(B['h'] - Gx), (B['h'] - Gx).abs())
    rp = (B['wp'] * viol).norm() / (1.0 + B['bnorm'])
    g = B['c'] - spmm(GT, G, y)
    use_lo = g >= 0
    bfin = torch.where(use_lo, B['lf'], B['uf'])
    bval = torch.where(use_lo, B['l0'], B['u0'])
    lam = torch.where(bfin & ((x - bval).abs() <= x.abs()), g, torch.zeros_like(g))
    rd = (B['wd'] * (g - lam)).norm() / (1.0 + B['cnorm'])
    p = B['s_c'] * (B['c'] * x).sum()
    dval = B['s_c'] * ((B['h'] * y).sum() + (torch.where(lam > 0, B['l0'], B['u0']) * lam).sum())
    gap = (p - dval).abs() / (1.0 + p.abs() + dval.abs())
    return rp, rd, gap


def kkt_loss(x, y, B):
    return sum(torch.log10(1e-6 + r) for r in kkt_parts(x, y, B))


@torch.no_grad()
def predict_scaled(model, S):
    """DU-PDHG-Net output for GpuLP `S`, projected, in scaled coordinates (fp64, 1-D)."""
    B = make_batch(S)
    xo, yo = model(B)[-1]
    x, y = S.proj_x(xo.double().reshape(-1)), S.proj_y(yo.double().reshape(-1))
    del B
    return x, y
