"""E6 特征贡献与误差分析：传感器 × 域 消融、信号族逐个去掉、CNN 通道消融汇总、混淆分析、两阶段分类。"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV

from har_data import feature_meta, load_all
from models import BASE, ZH, make_model
from plot_style import ACT_ZH, CAT, GRAY, TEXT2, plt, save
from protocols import RES, metrics, p2_folds, per_class_f1

OUT = RES / "e6"; OUT.mkdir(parents=True, exist_ok=True)
Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
Xtr, Xte = Xtr_df.values, Xte_df.values
meta = feature_meta(list(Xtr_df.columns))
folds = p2_folds(str_)


def cv_and_test(name, cols, tune=False):
    """返回 (CV-F1 均值, 测试指标, 测试每类 F1, 预测)。tune=True 时在 P2 上重新选线性 SVM 的 C。"""
    if tune:
        gs = GridSearchCV(BASE[name](), {"clf__C": [0.001, 0.01, 0.05, 0.1, 1]}, cv=folds, scoring="f1_macro", n_jobs=5)
        gs.fit(Xtr[:, cols], ytr); est = gs.best_estimator_; cvf = gs.best_score_
    else:
        cvf = np.mean([f1_score(ytr[va], make_model(name).fit(Xtr[tr][:, cols], ytr[tr]).predict(Xtr[va][:, cols]), average="macro")
                       for tr, va in folds])
        est = make_model(name).fit(Xtr[:, cols], ytr)
    p = est.predict(Xte[:, cols])
    return cvf, metrics(yte, p), per_class_f1(yte, p), p


# ---------- 1. 传感器 × 域 消融 ----------
acc, gyro = meta.sensor.eq("acc").values, meta.sensor.eq("gyro").values
tim, frq, ang = meta.domain.eq("time").values, meta.domain.eq("freq").values, meta.domain.eq("angle").values
subsets = {
    "全部特征": np.ones(561, bool), "仅加速度": acc, "仅陀螺仪": gyro,
    "仅时域(含angle)": tim | ang, "仅频域": frq,
    "加速度-时域": acc & (tim | ang), "加速度-频域": acc & frq,
    "陀螺仪-时域": gyro & (tim | ang), "陀螺仪-频域": gyro & frq,
}
rows = []
for sname, msk in subsets.items():
    cols = np.where(msk)[0]
    for mname, tune in [("LinearSVM", True), ("LightGBM", False)]:
        cvf, m, pc, _ = cv_and_test(mname, cols, tune)
        rows.append(dict(subset=sname, n_features=len(cols), model=ZH[mname], cv_f1=cvf, **m,
                         **{f"F1_{ACT_ZH[k]}": pc[k] for k in range(6)}))
        print(sname, mname, round(cvf, 4), round(m["macro_f1"], 4), flush=True)
abl = pd.DataFrame(rows); abl.round(4).to_csv(OUT / "ablation_sensor_domain.csv", index=False)

lin = abl[abl.model == "线性SVM"].set_index("subset")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
ax = axes[0]
x = np.arange(len(subsets)); w = 0.4
for i, (mn, c) in enumerate([("线性SVM", CAT[0]), ("LightGBM", CAT[1])]):
    v = abl[abl.model == mn].macro_f1.values
    ax.barh(x + (i - 0.5) * w, v, w * 0.95, color=c, label=mn)
ax.set_yticks(x, list(subsets)); ax.invert_yaxis(); ax.set_xlim(0.6, 1); ax.set_xlabel("Macro-F1（测试集）")
ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
ax = axes[1]
H = lin[[f"F1_{a}" for a in ACT_ZH]].values
im = ax.imshow(H, cmap="Blues", vmin=0.3, vmax=1, aspect="auto"); ax.grid(False)
for i in range(H.shape[0]):
    for j in range(6):
        ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if H[i, j] > 0.85 else "#191919")
ax.set_xticks(range(6), ACT_ZH); ax.set_yticks(range(len(lin)), lin.index); ax.set_title("线性SVM 各类 F1", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); save(fig, "e6_ablation_sensor_domain")

# ---------- 2. 信号族：逐个去掉 / 只保留 ----------
fam = meta.signal.copy()
fam[fam.str.endswith("Mag")] = "Mag(幅值族)"
fam_names = ["BodyAcc", "GravityAcc", "BodyAccJerk", "BodyGyro", "BodyGyroJerk", "Mag(幅值族)", "angle"]
base_cv, base_m, base_pc, _ = cv_and_test("LinearSVM", np.arange(561))
frows = []
for f in fam_names:
    msk = (fam == f).values
    for mode, cols in [("去掉该族", np.where(~msk)[0]), ("只用该族", np.where(msk)[0])]:
        cvf, m, pc, _ = cv_and_test("LinearSVM", cols)
        frows.append(dict(family=f, mode=mode, n_features=len(cols), cv_f1=cvf, test_f1=m["macro_f1"],
                          dCV=cvf - base_cv, dTest=m["macro_f1"] - base_m["macro_f1"],
                          **{f"dF1_{ACT_ZH[k]}": pc[k] - base_pc[k] for k in range(6)}))
fr = pd.DataFrame(frows); fr.round(4).to_csv(OUT / "signal_family.csv", index=False)
print(fr[["family", "mode", "n_features", "cv_f1", "test_f1", "dTest"]].round(4))

drop = fr[fr["mode"] == "去掉该族"].set_index("family")
fig, ax = plt.subplots(figsize=(8, 3.6))
D = drop[[f"dF1_{a}" for a in ACT_ZH]].values * 100
lim = max(abs(D.min()), abs(D.max()))
im = ax.imshow(D, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
for i in range(D.shape[0]):
    for j in range(6):
        ax.text(j, i, f"{D[i, j]:+.1f}", ha="center", va="center", fontsize=8)
ax.set_xticks(range(6), ACT_ZH)
ax.set_yticks(range(len(drop)), [f"{f}（{int(n)}维）" for f, n in zip(drop.index, 561 - drop.n_features)])
fig.colorbar(im, ax=ax, shrink=0.85, label="F1 变化（百分点）")
ax.set_title("去掉某一信号族后各类 F1 的变化（线性SVM，测试集）", fontsize=10)
save(fig, "e6_signal_family_drop")

# ---------- 3. CNN 通道消融汇总 ----------
deep = pd.read_csv(RES / "e4" / "deep_results.csv")
ch = deep[deep.model == "1D-CNN"].groupby("channels").agg(
    n=("seed", "count"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
    **{f"F1_{ACT_ZH[k]}": (f"f1_c{k}", "mean") for k in range(6)})
ch.round(4).to_csv(OUT / "cnn_channel_ablation.csv"); print(ch.round(4))

# ---------- 4. 误差分析（最优模型） ----------
cls = pd.read_csv(RES / "e4" / "classical_results.csv")
best = cls.sort_values("cv_f1_mean", ascending=False).iloc[0].model
p = np.load(RES / "e4" / "preds" / f"{best}.npy")
cm = confusion_matrix(yte, p); off = cm.copy(); np.fill_diagonal(off, 0)
pairs = sorted([(off[i, j], ACT_ZH[i], ACT_ZH[j]) for i in range(6) for j in range(6) if off[i, j] > 0], reverse=True)
pd.DataFrame(pairs, columns=["count", "真实", "预测"]).assign(占全部错误=lambda d: d["count"] / off.sum()).round(4) \
    .to_csv(OUT / "error_pairs.csv", index=False)
# 错误按受试者分布
err = pd.DataFrame({"subject": ste, "true": yte, "pred": p})
err["wrong"] = err.true != err.pred
by_sub = err.groupby("subject").agg(n=("wrong", "size"), errors=("wrong", "sum"))
by_sub["坐→站"] = err[(err.true == 3) & (err.pred == 4)].groupby("subject").size()
by_sub["站→坐"] = err[(err.true == 4) & (err.pred == 3)].groupby("subject").size()
by_sub["上楼→步行"] = err[(err.true == 1) & (err.pred == 0)].groupby("subject").size()
by_sub = by_sub.fillna(0).astype(int); by_sub["错误率"] = (by_sub.errors / by_sub.n).round(4)
by_sub.to_csv(OUT / "errors_by_subject.csv"); print(by_sub)

# 坐/站错分样本在重力特征平面上的位置
f1n, f2n = "tGravityAcc-mean()-Y", "tGravityAcc-mean()-Z"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
for ax, k, other in [(axes[0], 3, 4), (axes[1], 4, 3)]:
    bg = np.isin(ytr, [3, 4])
    ax.scatter(Xtr_df[f1n][ytr == other], Xtr_df[f2n][ytr == other], s=3, color=GRAY, alpha=0.4, label=f"训练集-{ACT_ZH[other]}")
    ax.scatter(Xtr_df[f1n][ytr == k], Xtr_df[f2n][ytr == k], s=3, color=CAT[0], alpha=0.25, label=f"训练集-{ACT_ZH[k]}")
    wrong = (yte == k) & (p == other)
    ax.scatter(Xte_df[f1n][wrong], Xte_df[f2n][wrong], s=22, color=CAT[1], edgecolor="white", linewidth=0.6,
               label=f"测试集 {ACT_ZH[k]}→{ACT_ZH[other]} 错分（{wrong.sum()}）", zorder=3)
    ax.set_title(f"真实为「{ACT_ZH[k]}」的错分样本", fontsize=10); ax.set_xlabel(f1n); ax.legend(markerscale=2, fontsize=8)
axes[0].set_ylabel(f2n)
fig.tight_layout(); save(fig, "e6_sit_stand_errors")

# ---------- 5. 两阶段分类 ----------
def sub_model(name):
    """子问题只有 2~3 类时，LDA 的维度改为自动（类别数 - 1）。"""
    m = make_model(name)
    return m.set_params(lda__n_components=None) if "lda" in m.named_steps else m


dyn_tr, dyn_te = ytr < 3, yte < 3
# 第一阶段：动/静二分类（线性 SVM）
s1 = make_model("LinearSVM").fit(Xtr, dyn_tr.astype(int))
d_hat = s1.predict(Xte).astype(bool)
stage1_acc = (d_hat == dyn_te).mean()
# 第二阶段：动态组用单阶段最优模型；静态组在 P2 上比较几种候选，选 CV 最好的
stat = ~dyn_tr
cand = {"LDA降维+kNN(全部特征)": ("LDA+kNN", np.arange(561)), "线性SVM(全部特征)": ("LinearSVM", np.arange(561)), "RBF-SVM(全部特征)": ("SVM-RBF", np.arange(561)),
        "LightGBM(全部特征)": ("LightGBM", np.arange(561)),
        "线性SVM(重力+angle+陀螺仪时域)": ("LinearSVM", np.where((meta.signal.str.startswith("Gravity") | ang | (gyro & tim)).values)[0])}
crow = []
for cname, (mn, cols) in cand.items():
    f = []
    for tr, va in folds:
        tr_s, va_s = tr[stat[tr]], va[stat[va]]
        f.append(f1_score(ytr[va_s], sub_model(mn).fit(Xtr[tr_s][:, cols], ytr[tr_s]).predict(Xtr[va_s][:, cols]), average="macro"))
    crow.append(dict(candidate=cname, static_cv_f1=np.mean(f), n_features=len(cols)))
crow = pd.DataFrame(crow); crow.round(4).to_csv(OUT / "two_stage_static_candidates.csv", index=False); print(crow)
best_c = crow.sort_values("static_cv_f1", ascending=False).iloc[0].candidate
mn, cols = cand[best_c]
s2d = sub_model(best).fit(Xtr[dyn_tr], ytr[dyn_tr])
s2s = sub_model(mn).fit(Xtr[stat][:, cols], ytr[stat])
p2 = np.empty_like(yte)
p2[d_hat] = s2d.predict(Xte[d_hat]); p2[~d_hat] = s2s.predict(Xte[~d_hat][:, cols])
cm2 = confusion_matrix(yte, p2)
ts = pd.DataFrame([
    dict(方法=f"单阶段 {ZH[best]}", **metrics(yte, p), 坐到站=int(cm[3, 4]), 站到坐=int(cm[4, 3])),
    dict(方法=f"两阶段（静态组：{best_c}）", **metrics(yte, p2), 坐到站=int(cm2[3, 4]), 站到坐=int(cm2[4, 3]),
         第一阶段准确率=stage1_acc)])
ts.round(4).to_csv(OUT / "two_stage_result.csv", index=False); print(ts.round(4))
pd.DataFrame(cm2, index=ACT_ZH, columns=ACT_ZH).to_csv(OUT / "two_stage_confusion.csv")
