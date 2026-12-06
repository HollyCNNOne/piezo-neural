"""exp01 输入信号图（正弦电流版）：画各频率的正弦注入电流 I(t)=I0 sin(2πft)。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

FREQS = [10.0, 66.0, 500.0, 2000.0]
I0 = 1.0      # µA/cm²

fig, axes = plt.subplots(2, 2, figsize=(9, 5))
for ax, f in zip(axes.flat, FREQS):
    T_show = 3.0 / f                    # 显示 3 个周期（秒）
    t = np.linspace(0.0, T_show, 800)
    ax.plot(t * 1000.0, I0 * np.sin(2 * np.pi * f * t), lw=1.5, color="C0")
    ax.set_title("f = %.0f Hz" % f)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("I(t) (uA/cm^2)")
    ax.grid(alpha=0.3)
    ax.set_ylim([-1.3, 1.3])
fig.suptitle("Input signal: sinusoidal injected current I(t) = I0 sin(2πft)  (I0=1 uA/cm^2)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_input_sine.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_input_sine.png"))
