"""E5 模型评估与对比：总表、每类 F1 热图、混淆矩阵、按受试者 bootstrap 置信区间、McNemar 检验、LOSO。"""
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from har_data import load_all
from models import ZH, make_model
from plot_style import ACT_ZH, CAT, TEXT2, plt, save
from protocols import RES, mcnemar, metrics, p3_loso, subject_bootstrap_ci

OUT = RES / "e5"; OUT.mkdir(parents=True, exist_ok=True)
E4 = RES / "e4"
Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
cls = pd.read_csv(E4 / "classical_results.csv")
deep = pd.read_csv(E4 / "deep_results.csv")
deep9 = deep[deep.channels == "全部9通道"]

# ---------- 1. 总表 ----------
preds = {r.model: np.load(E4 / "preds" / f"{r.model}.npy") for r in cls.itertuples()}
rows = []
for r in cls.itertuples():
    pt, lo, hi = subject_bootstrap_ci(yte, preds[r.model], ste)
    rows.append(dict(模型=ZH[r.model], key=r.model, 类型="手工特征", CV_F1=f"{r.cv_f1_mean:.4f}±{r.cv_f1_std:.4f}",
                     Acc=r.acc, Macro_P=r.macro_p, Macro_R=r.macro_r, Macro_F1=r.macro_f1,
                     F1_95CI=f"[{lo:.4f}, {hi:.4f}]", 训练秒=r.fit_seconds, 推理ms每样本=r.predict_ms_per_sample))
for arch, g in deep9.groupby("model"):
    # 代表性种子：测试 F1 为中位数的那次（用于 CI / 混淆矩阵 / McNemar）
    med = g.iloc[(g.macro_f1 - g.macro_f1.median()).abs().argsort().iloc[0]]
    preds[arch] = np.load(E4 / "preds" / f"{arch}_全部9通道_s{int(med.seed)}.npy")
    pt, lo, hi = subject_bootstrap_ci(yte, preds[arch], ste)
    rows.append(dict(模型=arch, key=arch, 类型="原始信号", CV_F1=f"验证折 {g.val_f1.mean():.4f}",
                     Acc=f"{g.acc.mean():.4f}±{g.acc.std():.4f}", Macro_P=f"{g.macro_p.mean():.4f}±{g.macro_p.std():.4f}",
                     Macro_R=f"{g.macro_r.mean():.4f}±{g.macro_r.std():.4f}", Macro_F1=f"{g.macro_f1.mean():.4f}±{g.macro_f1.std():.4f}",
                     F1_95CI=f"[{lo:.4f}, {hi:.4f}]（种子{int(med.seed)}）", 训练秒=g.fit_seconds.mean(), 推理ms每样本=g.predict_ms_per_sample.mean()))
table = pd.DataFrame(rows)
table.to_csv(OUT / "model_summary.csv", index=False)
print(table.drop(columns="key").to_string())

# ---------- 2. 每类 F1 热图 ----------
order = list(cls.sort_values("cv_f1_mean", ascending=False).model) + ["1D-CNN", "CNN-LSTM"]
pc = pd.DataFrame([f1_score(yte, preds[m], average=None) for m in order],
                  index=[ZH.get(m, m) for m in order], columns=ACT_ZH)
for arch in ["1D-CNN", "CNN-LSTM"]:  # 深度模型用 5 个种子平均
    g = deep9[deep9.model == arch]
    pc.loc[arch] = [g[f"f1_c{k}"].mean() for k in range(6)]
pc.round(4).to_csv(OUT / "per_class_f1.csv")
fig, ax = plt.subplots(figsize=(6.6, 4.8))
im = ax.imshow(pc.values, cmap="Blues", vmin=0.75, vmax=1.0, aspect="auto"); ax.grid(False)
for i in range(pc.shape[0]):
    for j in range(6):
        v = pc.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > 0.93 else "#191919")
ax.set_xticks(range(6), ACT_ZH); ax.set_yticks(range(len(pc)), pc.index)
fig.colorbar(im, ax=ax, shrink=0.8, label="F1"); ax.set_title("各模型在六类活动上的 F1（测试集）", fontsize=10)
save(fig, "e5_per_class_f1_heatmap")

# ---------- 3. 混淆矩阵 ----------
best_lin = cls.sort_values("cv_f1_mean", ascending=False).iloc[0].model
best_tree = cls[cls.model.isin(["DecisionTree", "RandomForest", "LightGBM"])].sort_values("cv_f1_mean", ascending=False).iloc[0].model
best_deep = deep9.groupby("model").val_f1.mean().idxmax()
chosen = list(dict.fromkeys([best_lin, "LinearSVM", best_tree, best_deep]))
fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2)); axes = axes.ravel()
for ax, m in zip(axes, chosen):
    cm = confusion_matrix(yte, preds[m])
    pd.DataFrame(cm, index=ACT_ZH, columns=ACT_ZH).to_csv(OUT / f"confusion_{m}.csv")
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] / cm[i].sum() > 0.6 else ("#191919" if cm[i, j] else "#bbbbbb"))
    ax.set_xticks(range(6), ACT_ZH); ax.set_yticks(range(6), ACT_ZH)
    ax.set_xlabel("预测类别"); ax.set_title(f"{ZH.get(m, m)}（Macro-F1 {f1_score(yte, preds[m], average='macro'):.4f}）", fontsize=10)
for ax in axes[::2]: ax.set_ylabel("真实类别")
fig.tight_layout(); save(fig, "e5_confusion_matrices")

# ---------- 4. McNemar 两两检验 ----------
cmp_models = order
mc = []
for i, a in enumerate(cmp_models):
    for b in cmp_models[i + 1:]:
        bb, cc, p = mcnemar(yte, preds[a], preds[b])
        mc.append(dict(A=ZH.get(a, a), B=ZH.get(b, b), A对B错=bb, A错B对=cc, p值=p))
mc = pd.DataFrame(mc); mc.to_csv(OUT / "mcnemar_pairwise.csv", index=False)
top2 = cls.sort_values("cv_f1_mean", ascending=False).model.iloc[:2].tolist()
print("McNemar top2", top2, mcnemar(yte, preds[top2[0]], preds[top2[1]]))

# ---------- 5. 官方测试集上每个受试者的表现 ----------
ps = pd.DataFrame({ZH.get(m, m): [f1_score(yte[ste == s], preds[m][ste == s], average="macro") for s in np.unique(ste)]
                   for m in order}, index=np.unique(ste))
ps.round(4).to_csv(OUT / "test_per_subject_f1.csv")

# ---------- 6. LOSO（30 折） ----------
Xall = pd.concat([Xtr_df, Xte_df]).values; yall = np.r_[ytr, yte]; sall = np.r_[str_, ste]
folds = p3_loso(sall)
loso_path = OUT / "loso_preds.json"
loso = json.loads(loso_path.read_text()) if loso_path.exists() else {}
for m in dict.fromkeys([best_lin, "LinearSVM", "LightGBM"]):
    if m in loso: continue
    t0 = time.time(); p = np.empty_like(yall)
    for tr, te in folds:
        p[te] = make_model(m).fit(Xall[tr], yall[tr]).predict(Xall[te])
    loso[m] = p.tolist(); loso_path.write_text(json.dumps(loso))
    print("LOSO", m, round(time.time() - t0), "s", flush=True)
if best_deep not in loso:
    # 深度模型 LOSO 在子进程中运行（见 e5_loso_deep.py 说明）；训练轮数取 E4 早停轮数的中位数
    ep = int(deep9[deep9.model == best_deep].best_epoch.median())
    dp = OUT / f"loso_preds_{best_deep}.json"
    if not dp.exists():
        subprocess.run([sys.executable, "-u", str(RES.parent / "src" / "e5_loso_deep.py"), best_deep, str(ep)], check=True)
    loso[best_deep] = json.loads(dp.read_text()); loso_path.write_text(json.dumps(loso))

subs = np.unique(sall)
lrows = []
for m, p in loso.items():
    p = np.array(p)
    for s in subs:
        k = sall == s
        lrows.append(dict(model=ZH.get(m, m), subject=int(s), split="train" if s in set(str_) else "test",
                          acc=(p[k] == yall[k]).mean(), macro_f1=f1_score(yall[k], p[k], average="macro")))
lr = pd.DataFrame(lrows); lr.round(4).to_csv(OUT / "loso_per_subject.csv", index=False)
lsum = lr.groupby("model")[["acc", "macro_f1"]].agg(["mean", "std", "min", "median"]).round(4)
for m, p in loso.items():
    lsum.loc[ZH.get(m, m), ("pooled", "macro_f1")] = round(f1_score(yall, np.array(p), average="macro"), 4)
lsum.to_csv(OUT / "loso_summary.csv"); print(lsum)

fig, ax = plt.subplots(figsize=(7, 3.8))
names = list(lr.model.unique())
data = [lr[lr.model == n].acc.values for n in names]
ax.boxplot(data, tick_labels=names, widths=0.45, showfliers=False, medianprops=dict(color="#191919"))
rng = np.random.RandomState(0)
for i, d in enumerate(data):
    ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(d)), d, s=14, color=CAT[0], alpha=0.75, zorder=3)
worst = lr[lr.model == names[0]].nsmallest(3, "acc")
for i, r in enumerate(worst.sort_values("acc").itertuples()):
    ax.annotate(f"S{r.subject}", (1.0, r.acc), xytext=(14 + 22 * (i % 2), -3), textcoords="offset points", fontsize=8, color=TEXT2)
ax.tick_params(axis="x", labelsize=8)
ax.set_ylabel("单个受试者准确率"); ax.set_title("留一受试者交叉验证（30 折）", fontsize=10)
save(fig, "e5_loso_boxplot")

# 最差受试者的主要错误
worst_rows = []
for m, p in loso.items():
    p = np.array(p)
    w = lr[lr.model == ZH.get(m, m)].nsmallest(3, "acc")
    for r in w.itertuples():
        k = sall == r.subject
        cm = confusion_matrix(yall[k], p[k], labels=range(6)); np.fill_diagonal(cm, 0)
        i, j = np.unravel_index(cm.argmax(), cm.shape)
        worst_rows.append(dict(model=ZH.get(m, m), subject=r.subject, acc=round(r.acc, 4),
                               main_error=f"{ACT_ZH[i]}→{ACT_ZH[j]}", count=int(cm[i, j]), total_errors=int(cm.sum())))
pd.DataFrame(worst_rows).to_csv(OUT / "loso_worst_subjects.csv", index=False)
print(pd.DataFrame(worst_rows))
