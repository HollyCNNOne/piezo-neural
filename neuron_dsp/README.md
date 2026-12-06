# 从频率响应反推神经膜参数 —— HH/MRG 系统辨识与逆向滤波器设计

> 数字信号处理课程设计 · **DSP 是主角，神经科学是背景**
> 交老师用 MATLAB，交 GitHub 用 Python（同一套逻辑两个实现）

## 一句话

神经元膜（无髓 HH / 有髓 MRG）是一个**非线性滤波器**。本课设用系统辨识的方法，从它测得的频率响应**逆向反推出电路与生物参数**。

## 三个模块

| # | 模块 | DSP 技法 | 回答的问题 |
|---|---|---|---|
| 1 | 系统辨识 | 线性化 → 传递函数 H(s) → Bode 图 | 神经膜是**什么类型**的滤波器 |
| 2 | 逆向滤波器设计 | 频响 H(f) → 反解参数 | 膜的电学/生物参数**是多少** |
| 3 | 相干函数定边界 | 白噪声 + 相干 | 反推在**哪个频段可信** |

## 核心结果

> ⬜ 待填：hero 图 = HH（带通）vs MRG（高通）的 Bode 图 + 反演误差表

- 无髓 HH → 带通（有谐振）；有髓 MRG → 高通（f_c ≈ 1.6 kHz）
- 从频响反推的参数（门控时间常数 τ、等效电感 L、髓鞘 g-ratio）误差：⬜

## 为什么值得做

「从频率响应反推参数」是系统辨识的逆问题，它有一个直接的应用：**髓鞘的滤波特性会随脱髓鞘而改变，反过来，测出频响就能反推髓鞘状态**——给神经损伤诊断提供了一个可量化的信号处理视角。同时它也是后续「神经算子」数据驱动方法的**解析 ground-truth**。

## 目录结构

```
neuron_dsp/
├── README.md           ← 门面（本文件）
├── docs/
│   ├── 课程设计论文.md  ← 成果本体（小论文，规划中）
│   └── 论文阅读日志.md  ← 文献轨迹
├── matlab/             ← 交老师的 MATLAB 版（规划中）
├── python/             ← 交 GitHub 的 Python 版（规划中）
└── figures/            ← 结果图（Bode/相干/反演）
```

## 怎么跑（规划中）

**MATLAB**：`Signal Processing Toolbox`（pwelch/cohere/findpeaks）+ `Control Toolbox`（tf/bode）+ `ode15s` 解刚性 HH/MRG。

**Python**：`scipy.signal`（welch/coherence/find_peaks）+ `control`（tf/bode）+ `solve_ivp(method='BDF')`。

## 完整论文

本 README 只是**门面**，真正的成果在 [docs/课程设计论文.md](docs/课程设计论文.md)（待写）。文献阅读的完整轨迹见 [docs/论文阅读日志.md](docs/论文阅读日志.md)。
