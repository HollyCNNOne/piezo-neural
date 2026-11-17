"""消融 exp003：反演鲁棒性 —— 噪声 × 传感器稀疏度 扫描（+ 初猜敏感性）。

问题：baseline 反演（φ → 局部压痕载荷 xc/σ/F0）在 41 传感器 / 0 噪声下
xc 0.07% / σ 1.64% / F0 9.63%（φ 重建 2.8e-4）。这个精度对观测噪声和传感器数量
的鲁棒性如何？F0 的 ~10% 误差是「幅值-宽度近退化」的结构性病态还是算法缺陷？

三件事：
  Mode 1（默认）噪声 × 稀疏度扫描：
      noise   ∈ {0, 0.01, 0.05, 0.10}（相对 φ 峰值）
      n_sensor ∈ {41, 21, 11, 5}
      共 16 次反演，记录 (err_xc, err_sigma, err_F0)。
  Mode 2（--guess-sweep）初猜敏感性：
      固定 noise=0 / n_sensor=41，随机 N 组初猜，看是否都收敛到同一真值（排除局部最优）。

需要 torch（服务器 pzneuro env）。真值 φ 由正演 PINN 生成一次（同 run_inverse_load.py）。

用法（服务器）：
    cd /root/autodl-tmp/pzneuro
    python -u run_inverse_ablation.py                 # 噪声×稀疏度
    python -u run_inverse_ablation.py --guess-sweep   # 初猜敏感性
输出：
    outputs/inverse_ablation/results.csv
    outputs/inverse_ablation/results.png
"""
import os, sys, argparse
from functools import partial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pzneuro.physics.materials import PVDF
from pzneuro.models.mlp_mixed import MLPMixed
from pzneuro.pde.losses import characteristic_scales
from pzneuro.pde.losses_mixed import loss_mixed
from pzneuro.pde.train import train
from pzneuro.pde.inverse import train_inverse, params_from_load

p = argparse.ArgumentParser()
p.add_argument("--L", type=float, default=2.0e-3)
p.add_argument("--H", type=float, default=2.0e-4)
p.add_argument("--sigma0", type=float, default=1.0e6)
p.add_argument("--true-xc", type=float, default=None)
p.add_argument("--true-sigma", type=float, default=None)
p.add_argument("--true-F0", type=float, default=None)
p.add_argument("--truth-epochs", type=int, default=4000)
p.add_argument("--nx", type=int, default=401)
p.add_argument("--noises", default="0,0.01,0.05,0.10")
p.add_argument("--n-sensors", default="41,21,11,5")
p.add_argument("--epochs", type=int, default=4000, help="反演 Adam epochs")
p.add_argument("--lbfgs-steps", type=int, default=200)
p.add_argument("--w-data", type=float, default=10.0)
p.add_argument("--guess-sweep", action="store_true")
p.add_argument("--n-guess", type=int, default=6)
p.add_argument("--out", default="outputs/inverse_ablation")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

MAT = PVDF
L, H, SIGMA0 = args.L, args.H, args.sigma0
true_load = {"x_center": args.true_xc if args.true_xc is not None else L / 2.0,
             "sigma": args.true_sigma if args.true_sigma is not None else L / 10.0,
             "F0": args.true_F0 if args.true_F0 is not None else SIGMA0}

sc = characteristic_scales(MAT, SIGMA0, L, H)


def make_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    return MLPMixed(u_scale=sc["Ux"], v_scale=sc["Uz"], phi_scale=sc["PHI"],
                    sigma_scale=sc["SIGMA"], d_scale=sc["D"], L=L, H=H,
                    hidden=64, layers=4)


# ---------------- Step 1：真值 φ（正演一次） ----------------
print("=== exp003 反演鲁棒性消融 ===")
print("真载荷: xc=%.4e sigma=%.4e F0=%.4e" % (true_load["x_center"], true_load["sigma"], true_load["F0"]))
torch.manual_seed(0); np.random.seed(0)
model_fwd = make_model(0)
loss_fn = partial(loss_mixed, load=true_load)
print("--- 正演（造真值） ---")
train(model_fwd, MAT, SIGMA0, L, H, epochs=args.truth_epochs, n_int=2000, n_bc=200,
      lr=1e-3, seed=0, loss_fn=loss_fn, lbfgs=True, lbfgs_steps=100)
dev = next(model_fwd.parameters()).device
x_m = np.linspace(0.0, L, args.nx)
xy = np.stack([x_m, np.full_like(x_m, H)], axis=1)
with torch.no_grad():
    phi_truth = model_fwd(torch.tensor(xy, dtype=torch.float32, device=dev))[:, 2].cpu().numpy()
peak = np.abs(phi_truth).max()
print("真值 φ peak = %.3e V" % peak)


def sensor_data(n_sensor, noise, seed):
    idx = np.unique(np.linspace(0, len(x_m) - 1, n_sensor).astype(int))
    data_xy = np.stack([x_m[idx], np.full_like(x_m[idx], H)], axis=1)
    data_phi = phi_truth[idx].copy()
    if noise > 0:
        rng = np.random.default_rng(seed)
        data_phi = data_phi + noise * peak * rng.standard_normal(data_phi.shape)
    return data_xy, data_phi


def run_one(data_xy, data_phi, guess_load, seed=123):
    model_inv = make_model(seed)
    load_init_raw = params_from_load(guess_load, L, SIGMA0)
    _, rec, _ = train_inverse(model_inv, MAT, SIGMA0, L, H, load_init_raw=load_init_raw,
                              data_xy=data_xy, data_phi=data_phi, epochs=args.epochs,
                              w_data=args.w_data, lbfgs=True, lbfgs_steps=args.lbfgs_steps,
                              seed=seed)
    err_xc = abs(rec["x_center"] - true_load["x_center"]) / L
    err_sigma = abs(rec["sigma"] - true_load["sigma"]) / true_load["sigma"]
    err_F0 = abs(rec["F0"] - true_load["F0"]) / true_load["F0"]
    return err_xc, err_sigma, err_F0, rec


rows = []
if args.guess_sweep:
    print("\n=== 初猜敏感性（noise=0, n_sensor=41, %d 组随机初猜） ===" % args.n_guess)
    data_xy, data_phi = sensor_data(41, 0.0, 1)
    rng = np.random.default_rng(7)
    for k in range(args.n_guess):
        gx = L * (0.2 + 0.6 * rng.random())
        gs = (L / 10.0) * 10 ** rng.uniform(-0.7, 0.7)
        gF = SIGMA0 * 10 ** rng.uniform(-0.5, 0.5)
        guess = {"x_center": gx, "sigma": gs, "F0": gF}
        ex, es, ef, rec = run_one(data_xy, data_phi, guess, seed=123 + k)
        rows.append(("guess%d" % k, 0.0, 41, ex, es, ef, rec, gx, gs, gF))
        print("  guess%d 初猜(xc=%.2e σ=%.2e F0=%.2e) -> 反演 err(xc=%.3f%% σ=%.3f%% F0=%.3f%%)"
              % (k, gx, gs, gF, ex * 100, es * 100, ef * 100))
else:
    noises = [float(s) for s in args.noises.split(",") if s.strip()]
    sensors = [int(s) for s in args.n_sensors.split(",") if s.strip()]
    print("\n=== 噪声 × 稀疏度扫描（%d×%d=%d 次反演） ==="
          % (len(noises), len(sensors), len(noises) * len(sensors)))
    for noise in noises:
        for ns in sensors:
            data_xy, data_phi = sensor_data(ns, noise, 1)
            ex, es, ef, rec = run_one(data_xy, data_phi,
                                     {"x_center": L / 3.0, "sigma": L / 5.0, "F0": 0.5 * SIGMA0})
            rows.append(("sweep", noise, ns, ex, es, ef, rec, np.nan, np.nan, np.nan))
            print("  noise=%5.1f%% n_sensor=%2d -> err(xc=%.3f%% σ=%.3f%% F0=%.3f%%)"
                  % (noise * 100, ns, ex * 100, es * 100, ef * 100))

# ---------------- 落盘 CSV ----------------
with open(os.path.join(args.out, "results.csv"), "w") as f:
    f.write("mode,noise,n_sensor,err_xc,err_sigma,err_F0,rec_xc,rec_sigma,rec_F0,gx,gs,gF\n")
    for mode, noise, ns, ex, es, ef, rec, gx, gs, gF in rows:
        f.write("%s,%.4f,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n"
                % (mode, noise, ns, ex, es, ef,
                   rec["x_center"], rec["sigma"], rec["F0"], gx, gs, gF))

# ---------------- 图 ----------------
if not args.guess_sweep:
    noises = [float(s) for s in args.noises.split(",") if s.strip()]
    sensors = [int(s) for s in args.n_sensors.split(",") if s.strip()]
    import itertools
    arr = np.array([[r[3], r[4], r[5]] for r in rows]).reshape(len(noises), len(sensors), 3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, i, name in [(axes[0], 0, "x_center"), (axes[1], 1, "sigma"), (axes[2], 2, "F0")]:
        im = ax.imshow(arr[:, :, i] * 100, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(sensors))); ax.set_xticklabels(sensors)
        ax.set_yticks(range(len(noises))); ax.set_yticklabels(["%.0f%%" % (n * 100) for n in noises])
        ax.set_xlabel("n_sensor"); ax.set_ylabel("noise")
        ax.set_title("%s 相对误差 %%" % name)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "results.png"), dpi=150)
    plt.close(fig)

print("\n完成。结果 -> %s/results.csv" % args.out)
