"""神经算子训练（exp004）：φe 场 → MRG 放电阈值（branch MLP 学 log 阈值）。

加载 run_operator_data.py 生成的 fields.npz。函数→标量：branch 编码场 → latent → 标量。
目标 y = log(A*)（自然对数），MSE 在 log 空间 ≈ 相对误差（阈值跨 2 个数量级）。

用法（服务器）：
    cd /root/autodl-tmp/pzneuro
    python -u run_operator_train.py --data outputs/operator_data/fields.npz
"""
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--data", default="outputs/operator_data/fields.npz")
p.add_argument("--epochs", type=int, default=3000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--p", type=int, default=128, help="branch latent 维数")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--test-frac", type=float, default=0.2)
p.add_argument("--out", default="outputs/operator_model")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

torch.manual_seed(args.seed); np.random.seed(args.seed)
d = np.load(args.data)
F, T = d["fields"], d["thresholds"]            # (N, m) 场, (N,) mV
N, m = F.shape
Y = np.log(T)                                   # 目标：log 阈值

idx = np.random.permutation(N)
n_test = int(N * args.test_frac)
te_idx = idx[:n_test]; va_idx = idx[n_test:2 * n_test]; tr_idx = idx[2 * n_test:]
dev = "cuda" if torch.cuda.is_available() else "cpu"

def tt(a):
    return torch.tensor(a, dtype=torch.float32)

Xtr, Ytr = tt(F[tr_idx]).to(dev), tt(Y[tr_idx]).to(dev)
Xva, Yva = tt(F[va_idx]).to(dev), tt(Y[va_idx]).to(dev)
Xte, Yte = tt(F[te_idx]).to(dev), tt(Y[te_idx]).to(dev)


class Branch(nn.Module):
    def __init__(self, in_dim, hidden, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, p),
        )
        self.head = nn.Linear(p, 1)

    def forward(self, u):
        return self.head(self.net(u)).squeeze(-1)


model = Branch(m, args.hidden, args.p).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)


@torch.no_grad()
def rel_err(model, X, Y):
    model.eval()
    pred = model(X)
    return ((torch.exp(pred) - torch.exp(Y)).abs() / torch.exp(Y)).cpu().numpy()


print("=== exp004 神经算子训练：%d 样本 (%d train / %d val / %d test) ==="
      % (N, len(tr_idx), len(va_idx), len(te_idx)))
for ep in range(args.epochs):
    model.train()
    pred = model(Xtr)
    loss = nn.functional.mse_loss(pred, Ytr)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep == 0 or (ep + 1) % 500 == 0:
        va = rel_err(model, Xva, Yva)
        print("  ep %4d  loss=%.4f  val median rel=%.2f%%" % (ep + 1, loss.item(), np.median(va) * 100), flush=True)

te = rel_err(model, Xte, Yte)
print("=== 测试集相对误差: median=%.2f%%  RMSE=%.2f%%  max=%.2f%% ==="
      % (np.median(te) * 100, np.sqrt(np.mean(te ** 2)) * 100, te.max() * 100))

# 常数基线（预测训练均值 log 阈值）
base = np.full(Yte.shape[0], Ytr.cpu().numpy().mean())
base_err = np.abs(np.exp(base) - np.exp(Yte.cpu().numpy())) / np.exp(Yte.cpu().numpy())
print("=== 常数基线: median=%.2f%% ===" % (np.median(base_err) * 100))

# 图：pred vs true（log 空间）
model.eval()
with torch.no_grad():
    pred_te = model(Xte).cpu().numpy()
Yte_np = Yte.cpu().numpy()
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(Yte_np, pred_te, s=8, alpha=0.6)
lo, hi = min(Yte_np.min(), pred_te.min()), max(Yte_np.max(), pred_te.max())
ax.plot([lo, hi], [lo, hi], "r--", lw=1)
ax.set_xlabel("true log threshold"); ax.set_ylabel("pred log threshold")
ax.set_title("test: pred vs true (log A*)")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(args.out, "pred_vs_true.png"), dpi=150); plt.close(fig)

torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
np.savez(os.path.join(args.out, "test_pred.npz"), true=Yte_np, pred=pred_te)
print("完成 -> %s/" % args.out)
