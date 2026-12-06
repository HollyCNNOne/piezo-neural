"""exp01 HH 动画（几何法版）：点沿虚轴 jω 移动，连线到极点，看距离变化 → |H| 峰。

经典几何法：|H(jω)| ∝ (到零点距离之积)/(到极点距离之积)。
点靠近共轭复极点(61Hz)时距离最短 → |H| 谐振峰。在谐振点停一下并标注。

用法：python exp01_anim.py   （输出 exp01_anim.gif）
"""
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.signal import ss2tf
from pzneuro.neural.membrane_hh import ion_current, gate_rhs, steady_state, V_REST

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


# ---- HH 线性化 ----
def rhs_hh(y):
    V, m, h, n = y
    i = ion_current(V, m, h, n)
    dm, dh, dn = gate_rhs(V, m, h, n)
    return np.array([-i / 1.0, dm, dh, dn])

m0, h0, n0 = steady_state(V_REST)
A = jacobian(rhs_hh, np.array([V_REST, m0, h0, n0]))
B = np.array([1.0, 0, 0, 0]).reshape(-1, 1)
C = np.array([1.0, 0, 0, 0]).reshape(1, -1)

poles = np.linalg.eigvals(A)
num, den = ss2tf(A, B, C, 0)
num = np.array(num, dtype=float).flatten()
while len(num) > 1 and abs(num[0]) < 1e-12:
    num = num[1:]
zeros = np.roots(num)


def hz(s):
    return np.imag(s) / (2 * np.pi) * 1000.0


def xy(s):   # 极点的绘图坐标 (x=Re in 1/ms, y=Im in Hz)
    return np.real(s), hz(s)


# ---- 频响 ----
freq_full = np.logspace(0, 3.5, 500)
Hmag = np.empty_like(freq_full)
for i, f in enumerate(freq_full):
    s = 1j * 2 * np.pi * f * 1e-3
    Hmag[i] = abs((C @ np.linalg.solve(s * np.eye(4) - A, B))[0, 0])

# ---- 动画频率序列（61Hz 处停 20 帧）----
f_lo = np.logspace(0, np.log10(61), 80)
f_pause = np.full(20, 61.0)
f_hi = np.logspace(np.log10(61), 3, 70)
f_anim = np.concatenate([f_lo, f_pause, f_hi])

# ---- 图（放大）----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：s 平面（极点真实位置）
ax1.set_xlim([-6, 1]); ax1.set_ylim([-80, 80])
ax1.axhline(0, color="gray", lw=0.6); ax1.axvline(0, color="gray", lw=0.6)
for p in poles:
    x, y = xy(p)
    ax1.plot(x, y, "x", color="C0", ms=15, mew=3)
for z in zeros:
    x, y = xy(z)
    ax1.plot(x, y, "o", color="C0", ms=11, mfc="none", mew=2.5)
ax1.set_xlabel("Re(s)  [1/ms]", fontsize=11)
ax1.set_ylabel("Im(s) = f  [Hz]", fontsize=11)
ax1.set_title("s-plane: point on jω axis, lines to poles (geometric method)", fontsize=11)
ax1.grid(alpha=0.3)

# 距离线（点到每个极点）；复极点线高亮
line_list = []
for p in poles:
    x, y = xy(p)
    lw = 1.8 if hz(p) > 1 else 1.0
    color = "C3" if hz(p) > 1 else "C0"
    ln, = ax1.plot([], [], "-", color=color, lw=lw, alpha=0.7)
    line_list.append(ln)
point, = ax1.plot([], [], "ro", ms=10, zorder=6)

# 谐振点英文标注（初始隐藏）
res_txt = ax1.text(0.4, 0.75, "", transform=ax1.transAxes, fontsize=12,
                   color="C3", weight="bold", ha="center")

# 右：|H(f)|
ax2.loglog(freq_full, Hmag, color="C0", lw=2.2)
ax2.set_xlabel("Frequency [Hz]", fontsize=11)
ax2.set_ylabel("|H(f)|", fontsize=11)
ax2.set_title("|H(f)| response", fontsize=11)
ax2.grid(alpha=0.3, which="both")
marker, = ax2.plot([], [], "ro", ms=10, zorder=6)
res_marker, = ax2.plot([], [], "C3", ls="--", lw=1.5, alpha=0.8)

# H(s) + 极点 文本（图下方）
Htxt = ("H(s) = C(sI-A)^-1 B\n"
        "poles: -0.203 ± j0.383 (complex pair),  -4.675, -0.121 (real)\n"
        "zeros: -4.224, -0.183, -0.117 (real)\n"
        "f0 = 0.383/2π · 1000 ≈ 61 Hz    ζ = 0.203/0.433 ≈ 0.47")
fig.text(0.5, 0.005, Htxt, ha="center", va="bottom", fontsize=9,
         family="monospace", color="0.25")
fig.subplots_adjust(bottom=0.22)


def update(i):
    f = f_anim[i]
    point.set_data([0.0], [f])
    for ln, p in zip(line_list, poles):
        x, y = xy(p)
        ln.set_data([0.0, x], [f, y])
    marker.set_data([f], [np.interp(f, freq_full, Hmag)])
    if abs(f - 61.0) < 0.5:
        res_txt.set_text("← resonance point:\nmin distance to complex pole pair\n→ |H| peaks")
        res_marker.set_data([61.0], [np.interp(61.0, freq_full, Hmag)])
    else:
        res_txt.set_text("")
        res_marker.set_data([], [])
    return [point, marker] + line_list + [res_txt, res_marker]


ani = animation.FuncAnimation(fig, update, frames=len(f_anim), interval=50, blit=True)
out = os.path.join(FIG, "exp01_anim.gif")
ani.save(out, writer="pillow", fps=20)
plt.close(fig)
print("animation ->", os.path.abspath(out))
