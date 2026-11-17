"""PINN 反演：从顶面测到的 φ 反演局部压痕载荷参数 (x_center, sigma, F0)。

这是「力 → 电」的逆问题：已知 PVDF 材料 + 几何，以及薄膜顶面若干传感器点测到的
电势 φ(x, z=H)，反推是「什么位置 / 什么宽度 / 什么幅值」的局部压痕产生了它。

方法（Raissi 式反演 PINN）：
  1. 载荷参数作为可训练 torch 参数，与网络权重一起由梯度下降更新；
  2. 损失 = 8 场一阶 PDE 残差 + 边界条件 + 数据失配 (φ_pred - φ_meas)；
  3. 好处：无需每步重跑一次正演求解器，端到端可微。

与正演的差别仅两处：
  * 顶面牵引力从「固定 load」换成可训练的 load_from_params；
  * 多一个数据失配项。
其余（8 场混合 + 特征尺度归一化）完全复用正演。
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

from ..geometry.square import sample_interior, boundary_points
from ..physics.materials import Materials
from .losses import characteristic_scales
from .losses_mixed import mixed_residuals


def load_from_params(params, L, sigma0):
    """raw 参数 -> (x_center, sigma, F0)，带正定/边界约束。

    params[0] -> x_center = L·sigmoid(·) ∈ (0, L)
    params[1] -> sigma    = (L/10)·exp(·) > 0
    params[2] -> F0       = sigma0·exp(·)   > 0
    """
    x_center = L * torch.sigmoid(params[0])
    sigma = (L / 10.0) * torch.exp(params[1])
    F0 = sigma0 * torch.exp(params[2])
    return x_center, sigma, F0


def params_from_load(load, L, sigma0):
    """把物理猜测 load 转成 raw 参数（初始化用，避免手算 logit/log）。"""
    xc = float(np.clip(load["x_center"] / L, 1e-3, 1.0 - 1e-3))
    t_xc = float(np.log(xc / (1.0 - xc)))
    t_sig = float(np.log(max(float(load["sigma"]), 1e-12) / (L / 10.0)))
    t_F0 = float(np.log(max(float(load["F0"]), 1e-12) / sigma0))
    return [t_xc, t_sig, t_F0]


def loss_mixed_inverse(model, xy_int, bc_pts, data_xy, data_phi, mat, sigma0,
                       L, H, load_params, w_data=10.0):
    """总损失 = PDE 残差 + 边界条件（牵引力用可训练载荷）+ 数据失配。"""
    sc = characteristic_scales(mat, sigma0, L, H)
    SIGMA, D = sc["SIGMA"], sc["D"]
    Ux, Uz, PHI = sc["Ux"], sc["Uz"], sc["PHI"]
    x_center, sigma, F0 = load_from_params(load_params, L, sigma0)
    dev = next(model.parameters()).device

    def t(a):
        return torch.tensor(a, dtype=torch.float32, device=dev, requires_grad=True)

    def t_bc(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    # ---- 内部一阶残差（与正演一致）----
    xy = t(xy_int)
    r = mixed_residuals(model, xy, mat)
    loss_pde = (torch.mean((r[0] / SIGMA) ** 2) + torch.mean((r[1] / SIGMA) ** 2)
                + torch.mean((r[2] / SIGMA) ** 2)
                + torch.mean((r[3] / D) ** 2) + torch.mean((r[4] / D) ** 2)
                + torch.mean((r[5] * H / SIGMA) ** 2)
                + torch.mean((r[6] * H / SIGMA) ** 2)
                + torch.mean((r[7] * H / D) ** 2))

    # ---- 边界条件 ----
    def fields(xy_pts):
        o = model(xy_pts)
        return (o[:, 0:1], o[:, 1:2], o[:, 2:3], o[:, 3:4],
                o[:, 4:5], o[:, 5:6], o[:, 6:7], o[:, 7:8])

    loss_bc = 0.0
    u, v, phi, sxx, szz, txz, Dx, Dz = fields(t_bc(bc_pts["left"]))
    loss_bc += torch.mean((u / Ux) ** 2) + torch.mean((Dx / D) ** 2)
    u, v, phi, sxx, szz, txz, Dx, Dz = fields(t_bc(bc_pts["right"]))
    loss_bc += (torch.mean((sxx / SIGMA) ** 2) + torch.mean((txz / SIGMA) ** 2)
                + torch.mean((Dx / D) ** 2))
    u, v, phi, sxx, szz, txz, Dx, Dz = fields(t_bc(bc_pts["bottom"]))
    loss_bc += torch.mean((v / Uz) ** 2) + torch.mean((phi / PHI) ** 2)
    top = t_bc(bc_pts["top"])
    u, v, phi, sxx, szz, txz, Dx, Dz = fields(top)
    traction = F0 * torch.exp(-((top[:, 0:1] - x_center) ** 2) / (2.0 * sigma ** 2))
    loss_bc += (torch.mean(((szz + traction) / SIGMA) ** 2)
                + torch.mean((txz / SIGMA) ** 2) + torch.mean((Dz / D) ** 2))

    # ---- 数据失配（顶面传感器 φ）----
    phi_pred = model(t_bc(data_xy))[:, 2:3]
    phi_meas = t_bc(data_phi).view(-1, 1)
    loss_data = torch.mean(((phi_pred - phi_meas) / PHI) ** 2)

    total = loss_pde + loss_bc + w_data * loss_data
    return total, {"pde": float(loss_pde.detach().cpu()),
                   "bc": float(loss_bc.detach().cpu()),
                   "data": float(loss_data.detach().cpu())}


def train_inverse(model, mat, sigma0, L, H, *, load_init_raw, data_xy, data_phi,
                  epochs=4000, n_int=2000, n_bc=200, lr=1e-3, seed=0,
                  w_data=10.0, lbfgs=True, lbfgs_steps=200, log_every=500,
                  device=None):
    """联合训练网络权重 + 载荷参数。

    返回 (hist, recovered_dict, param_hist)：
      hist        每步总损失
      recovered   {"x_center", "sigma", "F0"}（SI 单位）
      param_hist  [(ep, xc, sigma, F0), ...]（每 log_every 记录一次，供收敛图）
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    load_params = nn.Parameter(torch.tensor(load_init_raw, dtype=torch.float32,
                                            device=device))
    rng = np.random.default_rng(seed)
    hist, param_hist = [], []

    def _recovered():
        xc, sg, f0 = load_from_params(load_params, L, sigma0)
        return (float(xc.detach().cpu()), float(sg.detach().cpu()),
                float(f0.detach().cpu()))

    opt = torch.optim.Adam(list(model.parameters()) + [load_params], lr=lr)
    for ep in range(1, epochs + 1):
        xy_int = sample_interior(n_int, L, H, generator=rng)
        bc = boundary_points(n_bc, L, H, generator=rng)
        total, comps = loss_mixed_inverse(model, xy_int, bc, data_xy, data_phi,
                                          mat, sigma0, L, H, load_params, w_data)
        opt.zero_grad()
        total.backward()
        opt.step()
        hist.append(float(total.detach().cpu()))
        if ep % log_every == 0:
            xc, sg, f0 = _recovered()
            print("epoch %6d/%d loss=%.3e (pde=%.3e bc=%.3e data=%.3e) "
                  "xc=%.3e sigma=%.3e F0=%.3e"
                  % (ep, epochs, hist[-1], comps["pde"], comps["bc"],
                     comps["data"], xc, sg, f0))
            param_hist.append((ep, xc, sg, f0))

    if lbfgs:
        xy_int = sample_interior(n_int * 2, L, H, generator=rng)
        bc = boundary_points(n_bc * 2, L, H, generator=rng)
        opt = torch.optim.LBFGS(list(model.parameters()) + [load_params], lr=1.0,
                                max_iter=20, history_size=100,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            total, _ = loss_mixed_inverse(model, xy_int, bc, data_xy, data_phi,
                                          mat, sigma0, L, H, load_params, w_data)
            total.backward()
            return total

        for s in range(1, lbfgs_steps + 1):
            total = opt.step(closure)
            hist.append(float(total.detach().cpu()))
            if s == 1 or s % 20 == 0:
                xc, sg, f0 = _recovered()
                print("lbfgs %4d/%d loss=%.3e xc=%.3e sigma=%.3e F0=%.3e"
                      % (s, lbfgs_steps, hist[-1], xc, sg, f0))
                param_hist.append((epochs + s, xc, sg, f0))

    xc, sg, f0 = _recovered()
    return hist, {"x_center": xc, "sigma": sg, "F0": f0}, param_hist
