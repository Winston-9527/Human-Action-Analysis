"""E5 中深度模型的 LOSO（30 折）。单独进程运行：macOS 上 PyTorch 与 LightGBM 同进程会因两份 OpenMP 运行库冲突而崩溃。
用法：python e5_loso_deep.py <模型名> <训练轮数>
"""
import json
import sys
import time

import numpy as np

from deep import predict, standardize, train
from har_data import load_raw, load_split
from protocols import RES, p3_loso

arch, ep = sys.argv[1], int(sys.argv[2])
R = np.concatenate([load_raw("train"), load_raw("test")])
y = np.r_[load_split("train")[1], load_split("test")[1]]
s = np.r_[load_split("train")[2], load_split("test")[2]]
p = np.empty_like(y); t0 = time.time()
for i, (tr, te) in enumerate(p3_loso(s)):
    Rt, Rv = standardize(R[tr], R[te])
    m, _, _ = train(arch, Rt, y[tr], epochs=ep, seed=0)
    p[te] = predict(m, Rv)
    print(f"fold {i + 1}/30 subject {s[te][0]} acc {(p[te] == y[te]).mean():.4f}", flush=True)
(RES / "e5" / f"loso_preds_{arch}.json").write_text(json.dumps(p.tolist()))
print("done", round(time.time() - t0), "s")
