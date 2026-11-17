"""神经算子数据生成（exp004）：随机 φe 场 → MRG 放电阈值标签（并行版）。

学习目标（见 docs/research_question.md）：归一化 φe(x) 场形状 → 放电阈值 A* (mV)。
标签方法：对每个随机场，log-bisection 找最小场幅值 A 使 MRG 纤维放电（V.max>0）。

并行策略：每场独立、顺序无关 seed（seed*100000+idx）；OMP_NUM_THREADS=1 关掉 BLAS
多线程（480×480 稠密 LU 并行效率极低），用 nproc 个进程并行（18 核配额 → --nproc 18）。

固定纤维（同 run_ablation_diameter v2 定案）：MRG a=1.7µm、fiber 长度自适应(>=40 节点)、
passive_end_nodes=8。纯 numpy/scipy，服务器跑。

输出：outputs/operator_data/fields.npz -> fields(N, m), thresholds(N)

用法（服务器）：
    cd /root/autodl-tmp/pzneuro
    python -u run_operator_data.py --n 200 --nproc 18 --seed 0
"""
import os
# 必须在 import numpy/scipy 之前关掉 BLAS 多线程（否则单进程吃满 18 核，并行反而超订）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys, argparse
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
from pzneuro.neural.cable import solve_cable

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=200, help="带标签场数量")
p.add_argument("--nproc", type=int, default=18, help="并行进程数（18 核配额）")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--a-um", type=float, default=1.7)
p.add_argument("--m", type=int, default=512, help="算子输入的场采样点数")
p.add_argument("--n-bisect", type=int, default=12)
p.add_argument("--t-end", type=float, default=20.0)
p.add_argument("--s-min", type=float, default=0.4, help="高斯凸起最小宽度 mm")
p.add_argument("--s-max", type=float, default=3.0, help="高斯凸起最大宽度 mm")
p.add_argument("--out", default="outputs/operator_data")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

A_UM = args.a_um
INTER_UM = 100.0 * (2.0 * A_UM) / 0.6              # 结间长度 = 100×纤维直径
FIBER_MM = max(12.0, 40.0 * INTER_UM / 1000.0)     # 保证 >=40 节点
NX_M = max(400, int(round(FIBER_MM / 0.02)))       # 0.02mm 网格（BDF 用，与 v2 一致）
XF = np.linspace(0.0, FIBER_MM / 10.0, NX_M)       # cm

LO, HI = 10.0, 5.0e4                              # 阈值幅值 bisection 范围 mV
HI_FIRE = HI * 0.98


def fires(field):
    out = solve_cable(XF, field, a_um=A_UM, fiber_type="mrg",
                      passive_end_nodes=8, t_span=(0.0, args.t_end),
                      dt_eval=0.05, rtol=1e-4, atol=1e-4)
    return out["V"].max() > 0.0


def threshold(field):
    lo, hi = LO, HI
    for _ in range(args.n_bisect):
        mid = np.sqrt(lo * hi)
        if fires(field * mid):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


def random_field(rng):
    """1-3 个高斯凸起（中心/宽度/幅值随机），归一到单位幅值。"""
    x_mm = XF * 10.0
    center = FIBER_MM / 2.0
    n = int(rng.integers(1, 4))
    f = np.zeros_like(x_mm)
    for _ in range(n):
        c = center + rng.uniform(-2.0, 2.0)
        s = rng.uniform(args.s_min, args.s_max)
        a = rng.uniform(0.3, 1.0)
        f += a * np.exp(-((x_mm - c) ** 2) / (2.0 * s ** 2))
    f /= np.abs(f).max()
    return f


xs = np.linspace(0.0, 1.0, args.m)                 # 归一化坐标，算子输入


def gen_one(idx):
    """生成第 idx 个场并返回 (下采样场, 阈值)。seed 由 idx 决定，与 nproc 无关。"""
    rng = np.random.default_rng(args.seed * 100000 + idx)
    for _ in range(10):                            # 最多重抽 10 次保证可放电
        f = random_field(rng)
        t = threshold(f)
        if t < HI_FIRE:
            return np.interp(xs, XF / XF[-1], f), t
    return np.interp(xs, XF / XF[-1], f), t        # 极端情况返回饱和值


fields = np.zeros((args.n, args.m))
thr = np.zeros(args.n)
print("=== exp004 神经算子数据生成 (MRG a=%.1fµm, fiber=%.1fmm, nproc=%d) ==="
      % (A_UM, FIBER_MM, args.nproc), flush=True)
print("目标 %d 个带标签场，bisect %d 次，幅值范围 [%.0f, %.0f] mV"
      % (args.n, args.n_bisect, LO, HI), flush=True)

if args.nproc > 1:
    from multiprocessing import Pool
    with Pool(args.nproc) as pool:
        for i, (f, t) in enumerate(pool.imap(gen_one, range(args.n), chunksize=1)):
            fields[i], thr[i] = f, t
            if (i + 1) % 10 == 0 or i == args.n - 1:
                print("  [%4d/%d] 最新 thr=%.1f mV" % (i + 1, args.n, t), flush=True)
else:
    for i in range(args.n):
        fields[i], thr[i] = gen_one(i)
        if (i + 1) % 5 == 0 or i == args.n - 1:
            print("  [%4d/%d] thr=%.1f mV" % (i + 1, args.n, thr[i]), flush=True)

np.savez(os.path.join(args.out, "fields.npz"),
         fields=fields, thresholds=thr, m=args.m, a_um=A_UM,
         fiber_mm=FIBER_MM, n_bisect=args.n_bisect, seed=args.seed)
print("完成 -> %s/fields.npz" % args.out, flush=True)
print("阈值分布: min=%.1f  median=%.1f  max=%.1f mV"
      % (thr.min(), np.median(thr), thr.max()), flush=True)
