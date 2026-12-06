"""exp01：采样与 FFT 谱分析 —— 白噪声激励 HH/MRG，Welch 功率谱对比。

对应论文章节 3.1；实验声明见 ../实验管理档案.md 的 exp01。
输入 = 高斯白噪声电流 I_app（零阶保持）；输出 = 中心膜电位；指标 = Welch 功率谱。

用法：python exp01_fft.py
"""
import sys, os
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from pzneuro.neural.cable import solve_cable

# ---------------- 输入信号规格（见实验管理档案 exp01） ----------------
F_S = 20000.0            # 采样率 Hz
T = 1.0                  # 时长 s
N = int(F_S * T)         # 样本数
SIGMA = 5.0              # 白噪声电流幅值 µA/cm²（待标定）
SEED = 0
DT = 1.0 / F_S

rng = np.random.default_rng(SEED)
noise = rng.normal(0.0, SIGMA, N)


def I_app(t):
    """零阶保持：把离散白噪声注入连续 ODE。"""
    n = int(np.floor(t * F_S))
    if n < 0 or n >= N:
        return 0.0
    return noise[n]


# ---------------- HH（无髓，短纤维近似空间钳制） ----------------
x_hh = np.linspace(0.0, 0.005, 3)               # cm，~0.05mm 极短纤维（接近空间钳制）
phi_hh = np.zeros_like(x_hh)
out_hh = solve_cable(x_hh, phi_hh, a_um=1.7, fiber_type="hh",
                     t_span=(0.0, T), dt_eval=DT, I_app=I_app,
                     rtol=1e-5, atol=1e-5)
V_hh = out_hh["V"][len(x_hh) // 2, :]           # 中心隔室膜电位
print("HH  subthreshold check max|V-V0| = %.3f mV" % np.abs(V_hh - V_hh[0]).max())

# ---------------- MRG（有髓，约 5 个节点） ----------------
A_UM = 1.7
inter_um = 100.0 * (2.0 * A_UM) / 0.6           # 结间长度 µm
L_mrg_cm = 5.0 * inter_um * 1e-4                # 5 个节点对应的纤维长度 cm
x_mrg = np.linspace(0.0, L_mrg_cm, 200)
phi_mrg = np.zeros_like(x_mrg)
out_mrg = solve_cable(x_mrg, phi_mrg, a_um=A_UM, fiber_type="mrg",
                      passive_end_nodes=0,
                      t_span=(0.0, T), dt_eval=DT, I_app=I_app,
                      rtol=1e-5, atol=1e-5)
ic = len(out_mrg["x_comp"]) // 2                # 中心节点索引
V_mrg = out_mrg["V"][ic, :]                     # 中心节点轴膜电位
print("MRG subthreshold check max|V-V0| = %.3f mV" % np.abs(V_mrg - V_mrg[0]).max())

# ---------------- Welch 功率谱 ----------------
M = 4096
f_hh, P_hh = welch(V_hh, fs=F_S, nperseg=M, noverlap=M // 2)
f_mrg, P_mrg = welch(V_mrg, fs=F_S, nperseg=M, noverlap=M // 2)
f_in, P_in = welch(noise, fs=F_S, nperseg=M, noverlap=M // 2)   # 输入的功率谱

# ---------------- 图 1：输入信号（白噪声 + 零阶保持） ----------------
n_show = 200
t_show = np.arange(n_show) * DT
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(t_show, noise[:n_show], 'o', ms=3, label="white-noise samples")
ax.step(t_show, noise[:n_show], where="post", lw=1.2, color="C1", label="zero-order hold I_app(t)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("I_app (uA/cm^2)")
ax.set_title("Gaussian white-noise current (zero-order hold)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
out_in = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp01_input.png")
os.makedirs(os.path.dirname(out_in), exist_ok=True)
fig.savefig(out_in, dpi=150)
plt.close(fig)
print("input figure ->", os.path.abspath(out_in))

# ---------------- 诊断 ----------------
i_hh_peak = int(np.argmax(P_hh[1:])) + 1
print("HH  peak freq = %.1f Hz" % f_hh[i_hh_peak])
for fq in (10.0, 50.0, 2000.0):
    i_hh = int(np.argmin(np.abs(f_hh - fq)))
    i_mrg = int(np.argmin(np.abs(f_mrg - fq)))
    print("  @%5.0f Hz   |H|_HH=%.3e   |H|_MRG=%.3e   MRG/HH=%.2f"
          % (fq, np.sqrt(P_hh[i_hh] / P_in[i_hh]), np.sqrt(P_mrg[i_mrg] / P_in[i_mrg]),
             np.sqrt(P_mrg[i_mrg] / P_hh[i_hh])))

# ---------------- 图 2：传输函数 |H(f)| = sqrt(PSD_out / PSD_in) ----------------
H_hh = np.sqrt(P_hh / P_in)
H_mrg = np.sqrt(P_mrg / P_in)
fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(f_hh, H_hh, label="HH (unmyelinated)", lw=1.5)
ax.loglog(f_mrg, H_mrg, label="MRG (myelinated)", lw=1.5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("|H(f)|  (transfer function magnitude)")
ax.set_title("HH vs MRG membrane transfer function (white-noise system identification)")
ax.legend()
ax.grid(alpha=0.3, which="both")
ax.set_xlim([1.0, F_S / 2])
fig.tight_layout()
out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp01_power_spectrum.png")
os.makedirs(os.path.dirname(out_png), exist_ok=True)
fig.savefig(out_png, dpi=150)
plt.close(fig)
print("figure saved ->", os.path.abspath(out_png))
