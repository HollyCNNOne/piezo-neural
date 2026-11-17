"""学习曲线（exp004 诊断）：测试误差 vs 训练样本数。

回答「缺数据还是缺模型」：固定测试集(60)，训练样本数从 60→240 递增，
看测试误差是否还在下降。仍在降 → 加数据有效；已平 → 得换模型/表征。

用法（服务器）：
    cd /root/autodl-tmp/pzneuro
    python -u run_operator_learncurve.py --sizes 60,120,180,240
"""
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", default="outputs/operator_data/fields.npz")
p.add_argument("--epochs", type=int, default=2000)
p.add_argument("--sizes", default="60,120,180,240")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
d = np.load(args.data)
F, T = d["fields"], d["thresholds"]
N = len(T)
Y = np.log(T)
dev = "cuda" if torch.cuda.is_available() else "cpu"

idx = np.random.permutation(N)
te_idx = idx[:60]                 # 固定测试集
train_pool = idx[60:]
Xte = torch.tensor(F[te_idx], dtype=torch.float32, device=dev)
Yte = torch.tensor(Y[te_idx], dtype=torch.float32, device=dev)


class Branch(nn.Module):
    def __init__(self, m, h=256, p=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(m, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(),
                                 nn.Linear(h, h), nn.Tanh(), nn.Linear(h, p))
        self.head = nn.Linear(p, 1)

    def forward(self, u):
        return self.head(self.net(u)).squeeze(-1)


def train_eval(n_train):
    tr_idx = train_pool[:n_train]
    Xtr = torch.tensor(F[tr_idx], dtype=torch.float32, device=dev)
    Ytr = torch.tensor(Y[tr_idx], dtype=torch.float32, device=dev)
    model = Branch(F.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(args.epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(Xtr), Ytr)
        loss.backward(); opt.step()
    with torch.no_grad():
        rel = ((torch.exp(model(Xte)) - torch.exp(Yte)).abs() / torch.exp(Yte)).cpu().numpy()
    return np.median(rel) * 100, np.sqrt(np.mean(rel ** 2)) * 100


print("=== 学习曲线：测试误差 vs 训练样本数（固定测试集 60） ===", flush=True)
for n in [int(s) for s in args.sizes.split(",") if s.strip()]:
    med, rmse = train_eval(n)
    print("  train=%3d  test median=%.2f%%  RMSE=%.2f%%" % (n, med, rmse), flush=True)
