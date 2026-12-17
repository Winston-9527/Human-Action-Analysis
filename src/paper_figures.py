"""论文专用图（不改动 e1–e7 原有输出）。

运行：python src/paper_figures.py
输出到 figures/paper_*.png：
  paper_sit_stand_hist      坐与站在两个重力方向特征上的分布（原 e2 图去掉散点子图）
  paper_corr_groups         按信号来源分组的平均 |r| 热图（替代 561×561 相关矩阵）
  paper_confusion           四个代表模型的混淆矩阵（1D-CNN 用 E001-R3 21 人重训、F1 中位数的种子）
  paper_sit_stand_errors    坐/站错分：(a) 各测试受试者的错分数 (b) 错分样本在重力特征平面上的位置
  paper_loso_subjects       留一受试者交叉验证：每个受试者在四个模型上的准确率
  paper_split_protocols     四种划分方式的 5 折平均准确率（E001-R4）
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score

from har_data import ROOT, load_split, feature_meta
from plot_style import CAT, GRAY, TEXT2, ACT_ZH, save

RES = ROOT / "results"
E001 = ROOT / "tasks/E001-rerun-audit-A001/out"
INK = "#191919"


def sit_stand_hist():
    X, y, _ = load_split("train")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, f in zip(axes, ["tGravityAcc-mean()-Y", "angle(Y,gravityMean)"]):
        v = X[f].values
        bins = np.linspace(v[np.isin(y, [3, 4])].min(), v[np.isin(y, [3, 4])].max(), 50)
        for k, c in [(3, CAT[0]), (4, CAT[1])]:
            ax.hist(v[y == k], bins, color=c, alpha=0.6, label=ACT_ZH[k])
        ax.set_title(f, fontsize=9.5); ax.set_ylabel("样本数")
    axes[0].legend()
    fig.tight_layout(); save(fig, "paper_sit_stand_hist")


SIG_ZH = {"BodyAcc": "身体加速度", "BodyAccJerk": "身体加速度导数", "BodyAccMag": "身体加速度幅值",
          "BodyAccJerkMag": "加速度导数幅值", "GravityAcc": "重力加速度", "GravityAccMag": "重力加速度幅值",
          "BodyGyro": "角速度", "BodyGyroJerk": "角速度导数", "BodyGyroMag": "角速度幅值",
          "BodyGyroJerkMag": "角速度导数幅值", "angle": "角度特征"}


def corr_groups():
    X, y, _ = load_split("train")
    meta = feature_meta(list(X.columns))
    meta["grp"] = [("" if d == "angle" else ("时域-" if d == "time" else "频域-")) + SIG_ZH[s]
                   for d, s in zip(meta.domain, meta.signal)]
    # 角度特征加速度/陀螺仪各几个，合为一组
    order = []
    for sensor in ["acc", "gyro"]:
        for dom in ["time", "freq"]:
            for g in meta[(meta.sensor == sensor) & (meta.domain == dom)].grp.unique():
                if g not in order: order.append(g)
    order.append("角度特征")
    R = np.abs(np.corrcoef(X.values.T))
    idx = {g: np.where(meta.grp.values == g)[0] for g in order}
    n = len(order); M = np.zeros((n, n))
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            sub = R[np.ix_(idx[a], idx[b])]
            if i == j:
                k = len(idx[a]); M[i, j] = (sub.sum() - k) / (k * k - k) if k > 1 else np.nan
            else:
                M[i, j] = sub.mean()
    labels = [f"{i + 1}  {g}（{len(idx[g])}）" for i, g in enumerate(order)]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(n), [str(i + 1) for i in range(n)], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n), labels, fontsize=7.5)
    # 加速度计 / 陀螺仪分界线
    n_acc = sum(1 for g in order if g in set(meta[meta.sensor == "acc"].grp) and g != "角度特征")
    for p in [n_acc - 0.5, n - 1.5]:
        ax.axhline(p, color=INK, lw=0.8); ax.axvline(p, color=INK, lw=0.8)
    fig.colorbar(im, ax=ax, shrink=0.7, label="平均 |r|")
    fig.tight_layout(); save(fig, "paper_corr_groups")
    pd.DataFrame(M, index=order, columns=order).round(3).to_csv(RES / "e3" / "paper_corr_groups.csv")


def _cm_panel(ax, yt, yp, title):
    cm = confusion_matrix(yt, yp, labels=range(6))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] / cm[i].sum() > 0.6 else (INK if cm[i, j] else "#bbbbbb"))
    ax.set_xticks(range(6), ACT_ZH); ax.set_yticks(range(6), ACT_ZH)
    ax.set_xlabel("预测类别"); ax.set_title(f"{title}（Macro-F1 {f1_score(yt, yp, average='macro'):.3f}）", fontsize=10)


def confusion():
    _, yte, _ = load_split("test")
    d = pd.read_csv(E001 / "r3_deep_full21.csv")
    seed = int(d[(d.row_type == "summary") & (d.model == "1D-CNN")].median_f1_seed.iloc[0])
    preds = [("LDA + kNN", np.load(RES / "e4/preds/LDA+kNN.npy")),
             ("线性 SVM", np.load(RES / "e4/preds/LinearSVM.npy")),
             ("LightGBM", np.load(RES / "e4/preds/LightGBM.npy")),
             ("1D-CNN", np.load(E001 / f"r3_preds/1D-CNN_s{seed}.npy"))]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2)); axes = axes.ravel()
    for ax, (name, p) in zip(axes, preds):
        _cm_panel(ax, yte, p, name)
    for ax in axes[::2]: ax.set_ylabel("真实类别")
    fig.tight_layout(); save(fig, "paper_confusion")


def sit_stand_errors():
    Xtr, ytr, _ = load_split("train")
    Xte, yte, ste = load_split("test")
    p = np.load(RES / "e4/preds/LDA+kNN.npy")
    fig = plt.figure(figsize=(11, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.28)
    # (a) 各测试受试者的坐/站错分数
    ax = fig.add_subplot(gs[0])
    subs = np.unique(ste)
    a = np.array([((ste == s) & (yte == 3) & (p == 4)).sum() for s in subs])
    b = np.array([((ste == s) & (yte == 4) & (p == 3)).sum() for s in subs])
    o = np.argsort(a + b)
    yy = np.arange(len(subs))
    ax.barh(yy, a[o], color=CAT[0], height=0.62, label="坐 → 站")
    ax.barh(yy, b[o], left=a[o], color=CAT[1], height=0.62, label="站 → 坐", edgecolor="white", linewidth=1)
    for i, (u, v) in enumerate(zip(a[o], b[o])):
        if u + v: ax.text(u + v + 0.5, i, str(u + v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy, [f"S{s}" for s in subs[o]]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("错分样本数"); ax.set_title("(a) 各测试受试者的坐、站错分数", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5)
    # (b) 错分样本在重力特征平面上的位置（颜色与 (a) 一致：坐=蓝，站=橙）
    ax = fig.add_subplot(gs[1])
    f1n, f2n = "tGravityAcc-mean()-Y", "tGravityAcc-mean()-Z"
    for k, c in [(3, CAT[0]), (4, CAT[1])]:
        m = ytr == k
        ax.scatter(Xtr[f1n][m], Xtr[f2n][m], s=3, color=c, alpha=0.18, label=f"训练集-{ACT_ZH[k]}", rasterized=True)
    for k, other, mk in [(3, 4, "o"), (4, 3, "s")]:
        w = (yte == k) & (p == other)
        ax.scatter(Xte[f1n][w], Xte[f2n][w], s=26, marker=mk, color=INK, edgecolor="white", linewidth=0.6,
                   zorder=3, label=f"测试集 {ACT_ZH[k]}→{ACT_ZH[other]}（{w.sum()}）")
    ax.set_xlabel(f1n); ax.set_ylabel(f2n)
    ax.set_title("(b) 错分样本在重力特征平面上的位置", fontsize=10)
    ax.legend(markerscale=1.6, fontsize=8, loc="lower right")
    save(fig, "paper_sit_stand_errors")


def loso_subjects():
    lr = pd.read_csv(RES / "e5/loso_per_subject.csv")
    piv = lr.pivot(index="subject", columns="model", values="acc")
    models = [("LDA降维+kNN", "LDA + kNN"), ("线性SVM", "线性 SVM"), ("LightGBM", "LightGBM"), ("1D-CNN", "1D-CNN")]
    order = piv.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(11, 3.9))
    x = np.arange(len(order))
    for i, (col, zh) in enumerate(models):
        ax.scatter(x + (i - 1.5) * 0.16, piv.loc[order, col], s=26, color=CAT[i], edgecolor="white",
                   linewidth=0.5, label=zh, zorder=3)
    ax.set_xticks(x, [f"S{s}" for s in order], fontsize=8)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("该受试者的准确率")
    ax.set_xlabel("受试者（按四个模型的平均准确率从低到高排列）")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="lower right", fontsize=8.5)
    save(fig, "paper_loso_subjects")


def split_protocols():
    df = pd.read_csv(E001 / "r4_split_protocols.csv")
    ORDER = [("① 随机划分", "随机划分\n(训练 80%)"), ("①-matched-③", "随机划分\n训练量对齐 67%"),
             ("③ 同一人内", "同人按时间分块\n(训练 67%)"), ("④ 按受试者", "按受试者划分\n(训练 80%)")]
    MODELS = [("LinearSVM", "线性SVM"), ("LDA+kNN", "LDA+kNN"), ("RandomForest", "随机森林"), ("kNN", "kNN")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (m, zh) in enumerate(MODELS):
        ys = [df[(df.model == m) & df.protocol.str.startswith(key)].acc_mean.iloc[0] for key, _ in ORDER]
        ax.plot(range(4), ys, "-o", color=CAT[i], lw=2, ms=7, mec="white", mew=1.5)
        dy = {"LDA+kNN": 6, "LinearSVM": -6}.get(m, 0)
        ax.annotate(f"{zh}  {ys[-1]:.3f}", (3, ys[-1]), xytext=(10, dy), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xticks(range(4), [lab for _, lab in ORDER]); ax.set_xlim(-0.5, 3.9)
    ax.set_ylabel("准确率（5 折均值）"); ax.grid(axis="x", visible=False)
    for x, txt in [(0.5, "只减训练量"), (1.5, "去掉窗口重叠\n与时间相邻"), (2.5, "去掉同一人")]:
        ax.text(x, 0.885, txt, ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_ylim(0.88, 0.99)
    save(fig, "paper_split_protocols")


if __name__ == "__main__":
    for f in [sit_stand_hist, corr_groups, confusion, sit_stand_errors, loso_subjects, split_protocols]:
        f(); print("saved", f.__name__)
