"""路线 B：原始惯性信号 (C x 128) 上的深度模型与训练循环。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# 通道顺序见 har_data.RAW_SIGNALS
CHANNELS = {
    "全部9通道": list(range(9)),
    "仅加速度(身体+总)": [0, 1, 2, 6, 7, 8],
    "仅陀螺仪": [3, 4, 5],
    "身体加速度+陀螺仪(无重力)": [0, 1, 2, 3, 4, 5],
    "仅身体加速度": [0, 1, 2],
}


def _blk(i, o, k):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())


class CNN1D(nn.Module):
    def __init__(self, c_in, n_cls=6):
        super().__init__()
        self.net = nn.Sequential(_blk(c_in, 64, 7), _blk(64, 64, 5), nn.MaxPool1d(2),
                                 _blk(64, 128, 5), _blk(128, 128, 3), nn.MaxPool1d(2),
                                 _blk(128, 128, 3), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                 nn.Dropout(0.5), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.net(x)


class CNNLSTM(nn.Module):
    def __init__(self, c_in, n_cls=6, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(_blk(c_in, 64, 5), nn.MaxPool1d(2), _blk(64, 64, 5), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(2 * hidden, n_cls))

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)          # (B, T', 64)
        o, _ = self.lstm(h)
        return self.head(o.mean(1))


ARCH = {"1D-CNN": CNN1D, "CNN-LSTM": CNNLSTM}


def standardize(train, *others):
    mu = train.mean(axis=(0, 2), keepdims=True); sd = train.std(axis=(0, 2), keepdims=True) + 1e-8
    return [(a - mu) / sd for a in (train, *others)]


def predict(model, X, bs=1024):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.as_tensor(X[i:i + bs]).to(DEV)).argmax(1).cpu())
    return torch.cat(out).numpy()


def train(arch, Xt, yt, Xv=None, yv=None, epochs=60, seed=0, lr=1e-3, bs=64):
    """有验证集时按验证 Macro-F1 保存最佳权重（早停）；否则训练固定轮数。返回 (model, best_epoch, best_val_f1)。"""
    torch.manual_seed(seed); np.random.seed(seed)
    m = ARCH[arch](Xt.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt_t, yt_t = torch.as_tensor(Xt), torch.as_tensor(yt)
    best, best_ep, state = -1.0, epochs, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt_t), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = Xt_t[idx].to(DEV)
            xb = xb * (1 + 0.1 * torch.randn(xb.size(0), xb.size(1), 1, device=DEV))  # 幅值扰动增广
            loss = lossf(m(xb), yt_t[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if Xv is not None:
            vf = f1_score(yv, predict(m, Xv), average="macro")
            if vf > best:
                best, best_ep = vf, ep + 1
                state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if state is not None:
        m.load_state_dict(state)
    return m, best_ep, best
