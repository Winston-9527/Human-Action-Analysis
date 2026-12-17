"""E7 评估协议对比：全部 10299 条数据上，随机分层 5 折 vs 按受试者分组 5 折（P4）。"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from har_data import load_all
from models import ZH, make_model
from plot_style import CAT, TEXT2, plt, save
from protocols import RES, p4_group, p4_random

OUT = RES / "e7"; OUT.mkdir(parents=True, exist_ok=True)
Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
X = pd.concat([Xtr_df, Xte_df]).values; y = np.r_[ytr, yte]; s = np.r_[str_, ste]
rows = []
for m in ["LogReg", "LinearSVM", "kNN", "RandomForest", "LightGBM"]:
    for proto, folds in [("随机分层5折", p4_random(y)), ("按受试者分组5折", p4_group(s))]:
        acc, f1 = [], []
        for tr, te in folds:
            p = make_model(m).fit(X[tr], y[tr]).predict(X[te])
            acc.append(accuracy_score(y[te], p)); f1.append(f1_score(y[te], p, average="macro"))
        rows.append(dict(model=ZH[m], protocol=proto, acc_mean=np.mean(acc), acc_std=np.std(acc),
                         f1_mean=np.mean(f1), f1_std=np.std(f1)))
        print(m, proto, round(np.mean(acc), 4), flush=True)
r = pd.DataFrame(rows); r.round(4).to_csv(OUT / "protocol_comparison.csv", index=False)
w = r.pivot(index="model", columns="protocol", values="acc_mean")
w["差值(百分点)"] = (w["随机分层5折"] - w["按受试者分组5折"]) * 100
w.round(4).to_csv(OUT / "protocol_gap.csv"); print(w.round(4))

models = list(dict.fromkeys(r.model))
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(models)); bw = 0.38
for i, (proto, c) in enumerate([("随机分层5折", CAT[1]), ("按受试者分组5折", CAT[0])]):
    g = r[r.protocol == proto].set_index("model").loc[models]
    ax.bar(x + (i - 0.5) * (bw + 0.02), g.acc_mean, bw, yerr=g.acc_std, color=c, label=proto,
           error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
for j, m in enumerate(models):
    ax.text(j, max(r[r.model == m].acc_mean) + 0.012, f"−{w.loc[m, '差值(百分点)']:.1f}", ha="center", fontsize=8, color=TEXT2)
ax.set_xticks(x, models); ax.set_ylim(0.8, 1.01); ax.set_ylabel("准确率（5 折均值 ± 标准差）")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15)); ax.grid(axis="x", visible=False)
save(fig, "e7_protocol_comparison")
