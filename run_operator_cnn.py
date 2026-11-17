"""神经算子（exp004）：1D CNN branch 学「场 → 阈值」，对比 MLP。

动机：阈值由激活函数 d²φe/dx²（局部曲率）决定，卷积天然算局部特征，应比全连接 MLP 更高效。
与 run_operator_train.py（MLP）同样数据/划分/目标，直接对比 test 误差。

用法（服务器）：
    cd /root/autodl-tmp/pzneuro
    python -u run_operator_cnn.py
"""
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", default="outputs/operator_data/fields.npz")
p.add_argument("--epochs", type=int, default=3000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--test-frac", type=float, default=0.2)
p.add_argument("--out", default="outputs/operator_cnn")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

torch.manual_seed(args.seed); np.random.seed(args.seed)
d = np.load(args.data)
F, T = d["fields"], d["thresholds"]
N, m = F.shape
Y = np.log(T)
dev = "cuda" if torch.cuda.is_available() else "cpu"

idx = np.random.permutation(N)
n_test = int(N * args.test_frac)
te_idx = idx[:n_test]; va_idx = idx[n_test:2 * n_test]; tr_idx = idx[2 * n_test:]

def tt(a):
    return torch.tensor(a, dtype=torch.float32)

Xtr, Ytr = tt(F[tr_idx]).to(dev), tt(Y[tr_idx]).to(dev)
Xva, Yva = tt(F[va_idx]).to(dev), tt(Y[va_idx]).to(dev)
Xte, Yte = tt(F[te_idx]).to(dev), tt(Y[te_idx]).to(dev)


class CNNBranch(nn.Module):
    """1D 卷积 + 全局平均池化 → 标量。卷积提取局部曲率特征。"""
    def __init__(self, m):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, padding=4), nn.Tanh(),
            nn.Conv1d(32, 64, kernel_size=9, padding=4), nn.Tanh(),
            nn.Conv1d(64, 128, kernel_size=9, padding=4), nn.Tanh(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1),
        )

    def forward(self, u):                       # u: (B, m)
        return self.head(self.conv(u.unsqueeze(1))).squeeze(-1)


model = CNNBranch(m).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)


@torch.no_grad()
def rel_err(model, X, Y):
    model.eval()
    pred = model(X)
    return ((torch.exp(pred) - torch.exp(Y)).abs() / torch.exp(Y)).cpu().numpy()


print("=== exp004 CNN branch：%d 样本 (%d train / %d val / %d test) ==="
      % (N, len(tr_idx), len(va_idx), len(te_idx)), flush=True)
for ep in range(args.epochs):
    model.train()
    pred = model(Xtr)
    loss = nn.functional.mse_loss(pred, Ytr)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep == 0 or (ep + 1) % 500 == 0:
        va = rel_err(model, Xva, Yva)
        print("  ep %4d  loss=%.4f  val median rel=%.2f%%" % (ep + 1, loss.item(), np.median(va) * 100), flush=True)

te = rel_err(model, Xte, Yte)
print("=== CNN 测试集相对误差: median=%.2f%%  RMSE=%.2f%%  max=%.2f%% ==="
      % (np.median(te) * 100, np.sqrt(np.mean(te ** 2)) * 100, te.max() * 100))
print("（MLP 对照：median=8.92%%  RMSE=14.10%%  max=42.44%%）")
torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
