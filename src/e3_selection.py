"""E3 相关性分析、降维（PCA / LDA / t-SNE）与特征选择。
所有选择（去冗余阈值、特征数 k）都在训练集按受试者 5 折 (P2) 上完成，测试集只用于最终报告。
"""
import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from har_data import feature_meta, load_all
from plot_style import ACT_ZH, CAT, GRAY, TEXT2, plt, save
from protocols import RES, SEED, metrics, p2_folds

OUT = RES / "e3"; OUT.mkdir(parents=True, exist_ok=True)
Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
Xtr, Xte = Xtr_df.values, Xte_df.values
meta = feature_meta(list(Xtr_df.columns))
folds = p2_folds(str_)
summary = {}


def svm():
    return make_pipeline(StandardScaler(), LinearSVC(C=0.05, max_iter=20000, dual="auto"))


def cv_f1(cols_by_fold, clf=svm):
    """cols_by_fold: 每折使用的列索引（列表）或变换函数。返回 5 折 macro-F1 列表。"""
    out = []
    for (tr, va), cols in zip(folds, cols_by_fold):
        m = clf().fit(Xtr[tr][:, cols], ytr[tr])
        out.append(metrics(ytr[va], m.predict(Xtr[va][:, cols]))["macro_f1"])
    return np.array(out)


# ================= 1. 相关性 =================
corr = np.corrcoef(Xtr.T)
iu = np.triu_indices_from(corr, 1); a = np.abs(corr[iu])
summary["corr_pair_ratio"] = {str(t): float((a > t).mean()) for t in [0.8, 0.9, 0.95, 0.99]}
# 按 传感器-域-信号 排序画热图
order = meta.sort_values(["sensor", "domain", "signal"]).index.values
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(corr[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
ax.grid(False)
blocks = meta.loc[order].reset_index(drop=True).groupby(["sensor", "domain"], sort=False).apply(lambda g: (g.index.min(), g.index.max()))
ZHD = {"time": "时域", "freq": "频域", "angle": "angle"}
ticks, labels = [], []
for (s, d), (lo, hi) in blocks.items():
    ax.add_patch(plt.Rectangle((lo - .5, lo - .5), hi - lo + 1, hi - lo + 1, fill=False, ec="#191919", lw=0.8))
    if hi - lo > 20:
        ticks.append((lo + hi) / 2); labels.append(f"{'加速度' if s == 'acc' else '陀螺仪'}-{ZHD[d]}（{hi - lo + 1}）")
ax.set_xticks([]); ax.set_yticks(ticks, labels, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson 相关系数")
ax.set_title("561 维特征相关系数矩阵（按传感器-域-信号排序）", fontsize=10)
save(fig, "e3_corr_heatmap")

# 同组 / 跨组平均 |r|
grp = (meta.sensor + "-" + meta.domain).values
same = grp[iu[0]] == grp[iu[1]]
summary["mean_abs_r_within_group"] = float(a[same].mean())
summary["mean_abs_r_across_group"] = float(a[~same].mean())
sens = meta.sensor.values
summary["mean_abs_r_acc_gyro"] = float(a[sens[iu[0]] != sens[iu[1]]].mean())


# ================= 2. 相关性去冗余（阈值在 P2 上选） =================
def corr_filter(Xs, ys, thr):
    F, _ = f_classif(Xs, ys); F = np.nan_to_num(F)
    C = np.abs(np.corrcoef(Xs.T))
    keep = []
    for j in np.argsort(-F):
        if not keep or C[j, keep].max() <= thr:
            keep.append(j)
    return np.array(keep)


rows = []
for thr in [0.8, 0.9, 0.95, 0.99, 1.0]:
    if thr == 1.0:
        cols = [np.arange(561)] * 5; n = 561
    else:
        cols = [corr_filter(Xtr[tr], ytr[tr], thr) for tr, _ in folds]
        n = len(corr_filter(Xtr, ytr, thr))
    f = cv_f1(cols)
    rows.append(dict(threshold=thr, n_features=n, cv_f1_mean=f.mean(), cv_f1_std=f.std()))
    print("corr", thr, n, round(f.mean(), 4))
cf = pd.DataFrame(rows); cf.round(4).to_csv(OUT / "corr_filter_cv.csv", index=False)
best_thr = float(cf.iloc[:-1].sort_values("cv_f1_mean", ascending=False).iloc[0].threshold)
keep = corr_filter(Xtr, ytr, best_thr)
m = svm().fit(Xtr[:, keep], ytr)
summary["corr_filter"] = dict(best_threshold=best_thr, n=len(keep), test=metrics(yte, m.predict(Xte[:, keep])))

# ================= 3. PCA =================
sc = StandardScaler().fit(Xtr)
Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
pca = PCA(random_state=SEED).fit(Ztr)
cum = np.cumsum(pca.explained_variance_ratio_)
need = {str(t): int(np.searchsorted(cum, t) + 1) for t in [0.8, 0.9, 0.95, 0.99]}
summary["pca_components_needed"] = need
summary["pca_first2_var"] = pca.explained_variance_ratio_[:2].tolist()
# 载荷：前 5 个主成分里，各 传感器-域 的载荷平方占比
load = pd.DataFrame(pca.components_[:5].T ** 2, columns=[f"PC{i+1}" for i in range(5)])
load["group"] = meta.sensor + "-" + meta.domain
load.groupby("group").sum().round(3).to_csv(OUT / "pca_loading_share.csv")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(np.arange(1, 562), cum, color=CAT[0], lw=2)
for t, k in need.items():
    ax.scatter([k], [float(t)], s=30, color=CAT[1], zorder=3)
    ax.annotate(f"{int(float(t)*100)}%：{k} 个", (k, float(t)), xytext=(8, -12), textcoords="offset points", fontsize=8, color=TEXT2)
ax.set_xscale("log"); ax.set_xlabel("主成分数（对数轴）"); ax.set_ylabel("累计解释方差比例")
save(fig, "e3_pca_variance")


def facet_scatter(P, name, title, xl, yl):
    """6 类小多图：每格高亮一类，其余灰色（避免 6 色散点难以分辨）。"""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    for k, ax in enumerate(axes.ravel()):
        ax.scatter(P[ytr != k, 0], P[ytr != k, 1], s=2, color=GRAY, alpha=0.35, rasterized=True)
        ax.scatter(P[ytr == k, 0], P[ytr == k, 1], s=3, color=CAT[0] if k < 3 else CAT[1], alpha=0.6, rasterized=True)
        ax.set_title(ACT_ZH[k], fontsize=10)
    for ax in axes[1]: ax.set_xlabel(xl)
    for ax in axes[:, 0]: ax.set_ylabel(yl)
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    save(fig, name)


v = pca.explained_variance_ratio_
facet_scatter(pca.transform(Ztr)[:, :2], "e3_pca_scatter", "PCA 前两个主成分（训练集）",
              f"PC1（{v[0]*100:.1f}%）", f"PC2（{v[1]*100:.1f}%）")

# ================= 4. LDA =================
lda = LinearDiscriminantAnalysis(n_components=5).fit(Ztr, ytr)
facet_scatter(lda.transform(Ztr)[:, :2], "e3_lda_scatter", "LDA 前两个判别方向（训练集）", "LD1", "LD2")
lda_rows = []
for nm, clf in [("LDA(5维)+kNN", lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=5), KNeighborsClassifier(15))),
                ("LDA(5维)+线性SVM", lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=5), LinearSVC(C=0.05, dual="auto", max_iter=20000))),
                ("LDA 分类器", lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()))]:
    f = cv_f1([np.arange(561)] * 5, clf)
    m = clf().fit(Xtr, ytr)
    lda_rows.append(dict(method=nm, cv_f1_mean=f.mean(), cv_f1_std=f.std(), **{f"test_{k}": v for k, v in metrics(yte, m.predict(Xte)).items()}))
    print(nm, round(f.mean(), 4))
pd.DataFrame(lda_rows).round(4).to_csv(OUT / "lda_results.csv", index=False)

# ================= 5. t-SNE（仅可视化，训练集抽 3000） =================
rng = np.random.RandomState(SEED); sub = rng.choice(len(ytr), 3000, replace=False)
T = TSNE(2, perplexity=40, random_state=SEED, init="pca").fit_transform(PCA(50, random_state=SEED).fit_transform(Ztr[sub]))
_y = ytr; ytr = ytr[sub]
facet_scatter(T, "e3_tsne", "t-SNE 可视化（训练集随机 3000 条，先 PCA 到 50 维）", "t-SNE 1", "t-SNE 2")
ytr = _y

# ================= 6. 特征选择方法对比（k 在 P2 上选） =================
def rank(method, Xs, ys):
    """返回特征按重要性从高到低的列索引；PCA 返回 None（单独处理）。"""
    if method == "ANOVA-F":
        s = np.nan_to_num(f_classif(Xs, ys)[0])
    elif method == "互信息":
        s = mutual_info_classif(Xs, ys, random_state=SEED, n_neighbors=3)
    elif method == "L1-逻辑回归":
        lr = make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=0.05, solver="saga", max_iter=3000)).fit(Xs, ys)
        s = np.abs(lr[-1].coef_).max(0)
    elif method == "LightGBM重要性":
        g = LGBMClassifier(n_estimators=200, learning_rate=0.1, colsample_bytree=0.5, verbose=-1, random_state=SEED).fit(Xs, ys)
        s = g.booster_.feature_importance("gain")
    return np.argsort(-s, kind="stable")


KS = [10, 20, 40, 80, 150, 300, 561]
METHODS = ["ANOVA-F", "互信息", "L1-逻辑回归", "LightGBM重要性", "PCA"]
curve = []
t0 = time.time()
fold_rank = {m: [rank(m, Xtr[tr], ytr[tr]) for tr, _ in folds] for m in METHODS if m != "PCA"}
print("rankings", round(time.time() - t0, 1), "s")
for k in KS:
    for mth in METHODS:
        if mth == "PCA":
            f = cv_f1([np.arange(561)] * 5, lambda: make_pipeline(StandardScaler(), PCA(min(k, 561), random_state=SEED),
                                                                  LinearSVC(C=0.05, dual="auto", max_iter=20000)))
        else:
            f = cv_f1([r[:k] for r in fold_rank[mth]])
        curve.append(dict(method=mth, k=k, cv_f1_mean=f.mean(), cv_f1_std=f.std()))
    print(k, [round(c["cv_f1_mean"], 4) for c in curve[-5:]])
curve = pd.DataFrame(curve); curve.round(4).to_csv(OUT / "selection_curve_cv.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 4))
for i, mth in enumerate(METHODS):
    g = curve[curve.method == mth]
    ax.plot(g.k, g.cv_f1_mean, marker="o", ms=4, lw=2, color=CAT[i], label=mth)
ax.set_xscale("log"); ax.set_xticks(KS, KS); ax.set_xlabel("特征数 / 主成分数 k")
ax.set_ylabel("Macro-F1（训练集 5 折 CV）"); ax.legend(fontsize=8); ax.set_ylim(0.6, 1)
save(fig, "e3_selection_curve")

# 每种方法：选"不低于全特征 CV-F1 减 0.5 个百分点的最小 k"（1-SE 思路的简化版），再选 CV 最高的 k，两者都在测试集上报告
full = curve[(curve.k == 561)].cv_f1_mean.iloc[0]
final = []
full_rank = {m: rank(m, Xtr, ytr) for m in METHODS if m != "PCA"}
for mth in METHODS:
    g = curve[curve.method == mth]
    for rule, k in [("CV最优", int(g.sort_values("cv_f1_mean", ascending=False).iloc[0].k)),
                    ("最小k(≥全特征-0.005)", int(g[g.cv_f1_mean >= full - 0.005].k.min()))]:
        if mth == "PCA":
            m = make_pipeline(StandardScaler(), PCA(k, random_state=SEED), LinearSVC(C=0.05, dual="auto", max_iter=20000)).fit(Xtr, ytr)
            p = m.predict(Xte)
        else:
            cols = full_rank[mth][:k]
            p = svm().fit(Xtr[:, cols], ytr).predict(Xte[:, cols])
        final.append(dict(method=mth, rule=rule, k=k, cv_f1=float(g[g.k == k].cv_f1_mean.iloc[0]),
                          **{f"test_{a}": b for a, b in metrics(yte, p).items()}))
final = pd.DataFrame(final); final.round(4).to_csv(OUT / "selection_final_test.csv", index=False)
print(final.round(4))

# Top-50 特征构成 + 方法之间重合度
comp, sets = [], {}
for mth, r in full_rank.items():
    t = meta.iloc[r[:50]]
    sets[mth] = set(r[:50])
    comp.append((t.sensor + "-" + t.domain).value_counts().rename(mth))
pd.concat(comp, axis=1).fillna(0).astype(int).T.to_csv(OUT / "top50_composition_by_method.csv")
ms = list(sets)
jac = pd.DataFrame([[len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for b in ms] for a in ms], index=ms, columns=ms)
jac.round(3).to_csv(OUT / "top50_jaccard.csv")
pd.DataFrame({m: meta.name.values[r[:20]] for m, r in full_rank.items()}).to_csv(OUT / "top20_features_by_method.csv", index=False)

(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
