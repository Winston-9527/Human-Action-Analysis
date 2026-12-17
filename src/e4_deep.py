"""E4 路线 B：原始惯性信号上的 1D-CNN / CNN-LSTM（5 个种子），以及 1D-CNN 的输入通道消融（3 个种子，供 E6 使用）。
早停验证集 = P2 第 1 折的受试者（来自训练集），测试集不参与任何选择。
"""
import json
import time

import numpy as np
import pandas as pd

from deep import CHANNELS, DEV, predict, standardize, train
from har_data import load_raw, load_split
from protocols import RES, metrics, p2_folds, per_class_f1

OUT = RES / "e4"; (OUT / "preds").mkdir(parents=True, exist_ok=True)
Rtr, Rte = load_raw("train"), load_raw("test")
_, ytr, str_ = load_split("train")
_, yte, ste = load_split("test")
Rtr, Rte = standardize(Rtr, Rte)
tr_idx, va_idx = p2_folds(str_)[0]
print("device", DEV, "val subjects", sorted(set(str_[va_idx])), flush=True)

rows = []
plan = [(a, "全部9通道", 5) for a in ["1D-CNN", "CNN-LSTM"]] + \
       [("1D-CNN", c, 3) for c in CHANNELS if c != "全部9通道"]
for arch, ch_name, n_seeds in plan:
    ch = CHANNELS[ch_name]
    for seed in range(n_seeds):
        t0 = time.time()
        m, ep, vf = train(arch, Rtr[tr_idx][:, ch], ytr[tr_idx], Rtr[va_idx][:, ch], ytr[va_idx], seed=seed)
        fit_s = time.time() - t0
        t1 = time.time(); p = predict(m, Rte[:, ch]); pred_ms = (time.time() - t1) / len(p) * 1000
        np.save(OUT / "preds" / f"{arch}_{ch_name}_s{seed}.npy", p)
        r = dict(model=arch, channels=ch_name, seed=seed, best_epoch=ep, val_f1=vf, **metrics(yte, p),
                 fit_seconds=fit_s, predict_ms_per_sample=pred_ms,
                 n_params=sum(x.numel() for x in m.parameters()))
        r.update({f"f1_c{k}": v for k, v in enumerate(per_class_f1(yte, p))})
        rows.append(r)
        print(arch, ch_name, seed, ep, round(vf, 4), round(r["macro_f1"], 4), f"{fit_s:.0f}s", flush=True)
        pd.DataFrame(rows).round(5).to_csv(OUT / "deep_results.csv", index=False)
