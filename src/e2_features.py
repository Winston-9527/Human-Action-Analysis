"""E2 人体活动特征分析：时域箱线图、频谱、ANOVA 判别力（整体与分层）、坐/站重力特征分布。"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

from har_data import RAW_SIGNALS, feature_meta, load_all, load_raw
from plot_style import ACT_ZH, CAT, GRAY, TEXT2, plt, save
from protocols import RES

OUT = RES / "e2"; OUT.mkdir(parents=True, exist_ok=True)
Xtr, ytr, str_, Xte, yte, ste = load_all()
meta = feature_meta(list(Xtr.columns))
X = pd.concat([Xtr, Xte]); y = np.r_[ytr, yte]

# ---------- 1. 时域 / 频域代表特征 ----------
key = [("tBodyAccMag-mean()", "身体加速度幅值均值"), ("tBodyGyroMag-mean()", "角速度幅值均值"),
       ("tBodyAccJerkMag-std()", "加速度 Jerk 幅值标准差"), ("tGravityAcc-mean()-X", "重力加速度 X 均值"),
       ("angle(X,gravityMean)", "X 轴与重力夹角"), ("tGravityAcc-mean()-Y", "重力加速度 Y 均值"),
       ("fBodyAccMag-meanFreq()", "加速度幅值平均频率"), ("fBodyAcc-energy()-X", "加速度 X 频域能量"),
       ("fBodyAccJerk-entropy()-X", "加速度 Jerk X 频域熵")]
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
for ax, (f, zh) in zip(axes.ravel(), key):
    bp = ax.boxplot([X[f].values[y == k] for k in range(6)], tick_labels=ACT_ZH, showfliers=False,
                    patch_artist=True, widths=0.6, medianprops=dict(color="#191919"))
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor(CAT[0] if k < 3 else CAT[1]); b.set_alpha(0.85); b.set_edgecolor("white")
    ax.set_title(f"{zh}\n{f}", fontsize=9); ax.tick_params(labelsize=8)
fig.text(0.5, -0.01, "蓝色：动态活动；橙色：静态活动（特征值为原数据集归一化到 [-1,1] 后的数值）", ha="center", color=TEXT2, fontsize=9)
fig.tight_layout(); save(fig, "e2_key_features_box")
X.groupby(y)[[k for k, _ in key]].agg(["mean", "std"]).set_axis(ACT_ZH).round(3).to_csv(OUT / "key_features_by_activity.csv")

# ---------- 2. 原始信号频谱 ----------
R = load_raw("train")
mag = np.linalg.norm(R[:, [RAW_SIGNALS.index(f"body_acc_{a}") for a in "xyz"]], axis=1)
gmag = np.linalg.norm(R[:, [RAW_SIGNALS.index(f"body_gyro_{a}") for a in "xyz"]], axis=1)
freqs = np.fft.rfftfreq(128, 1 / 50)
def spec(sig):
    s = sig - sig.mean(1, keepdims=True)
    return (np.abs(np.fft.rfft(s * np.hanning(128), axis=1)) ** 2)
P, G = spec(mag), spec(gmag)
peak = []
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, S, title in [(axes[0], P, "身体加速度幅值功率谱"), (axes[1], G, "角速度幅值功率谱")]:
    for k in range(6):
        m = S[ytr == k].mean(0)
        ax.semilogy(freqs, m, lw=2, color=CAT[k], label=ACT_ZH[k])
        if S is P:
            peak.append({"活动": ACT_ZH[k], "主频Hz": freqs[1:][np.argmax(m[1:])], "总能量": float(m[1:].sum()),
                             "0-3Hz能量占比": float(m[(freqs > 0) & (freqs <= 3)].sum() / m[1:].sum())})
    ax.set_xlabel("频率 (Hz)"); ax.set_title(title, fontsize=10); ax.set_xlim(0, 25)
axes[0].set_ylabel("平均功率（对数）"); axes[1].legend(ncol=2, fontsize=8)
fig.tight_layout(); save(fig, "e2_spectrum")
pd.DataFrame(peak).round(4).to_csv(OUT / "spectrum_peak.csv", index=False)

# ---------- 3. ANOVA F：整体与分层 ----------
def F(Xs, ys):
    f, _ = f_classif(Xs, ys); return np.nan_to_num(f)
meta["F_all"] = F(Xtr, ytr)
dyn = ytr < 3
meta["F_dyn_vs_static"] = F(Xtr, dyn.astype(int))
meta["F_within_dynamic"] = F(Xtr[dyn], ytr[dyn])
meta["F_within_static"] = F(Xtr[~dyn], ytr[~dyn])
sit_stand = np.isin(ytr, [3, 4])
meta["F_sit_vs_stand"] = F(Xtr[sit_stand], ytr[sit_stand])
meta.to_csv(OUT / "feature_F_scores.csv", index=False)

cols = ["F_all", "F_dyn_vs_static", "F_within_dynamic", "F_within_static", "F_sit_vs_stand"]
grp = meta.groupby(["sensor", "domain"])[cols].median().round(1)
grp.to_csv(OUT / "F_median_by_group.csv"); print(grp)
# 每个层级 Top-10 中各传感器/域所占数量
tops = []
for c in cols:
    t = meta.nlargest(10, c)
    for r in t.itertuples():
        tops.append(dict(level=c, name=r.name, sensor=r.sensor, domain=r.domain, F=round(getattr(r, c), 1)))
tops = pd.DataFrame(tops); tops.to_csv(OUT / "top10_by_level.csv", index=False)
print(tops.groupby(["level", "sensor"]).size().unstack(fill_value=0))

# 图：各层级下 Top-50 特征中 加速度/陀螺仪 × 时域/频域/angle 构成
comp = []
for c in cols:
    t = meta.nlargest(50, c)
    comp.append((t.sensor + "-" + t.domain).value_counts().rename(c))
comp = pd.concat(comp, axis=1).fillna(0).astype(int).T
order = [c for c in ["acc-time", "acc-freq", "acc-angle", "gyro-time", "gyro-freq", "gyro-angle"] if c in comp.columns]
comp = comp[order]; comp.to_csv(OUT / "top50_composition.csv")
lab = {"acc-time": "加速度-时域", "acc-freq": "加速度-频域", "acc-angle": "加速度-angle",
       "gyro-time": "陀螺仪-时域", "gyro-freq": "陀螺仪-频域", "gyro-angle": "陀螺仪-angle"}
lvl = {"F_all": "六类整体", "F_dyn_vs_static": "动态 vs 静态", "F_within_dynamic": "动态内部",
       "F_within_static": "静态内部", "F_sit_vs_stand": "坐 vs 站"}
fig, ax = plt.subplots(figsize=(8, 3.4))
left = np.zeros(len(comp))
for i, c in enumerate(order):
    ax.barh(range(len(comp)), comp[c], left=left, color=CAT[i], label=lab[c], edgecolor="white", linewidth=1)
    for j, v in enumerate(comp[c]):
        if v >= 4: ax.text(left[j] + v / 2, j, int(v), ha="center", va="center", fontsize=8, color="white")
    left += comp[c].values
ax.set_yticks(range(len(comp)), [lvl[c] for c in comp.index]); ax.invert_yaxis()
ax.set_xlabel("ANOVA F 值 Top-50 特征中的数量"); ax.grid(axis="y", visible=False)
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.25))
save(fig, "e2_top50_composition")

# ---------- 4. 坐 vs 站：重力特征分布 ----------
f1, f2 = "tGravityAcc-mean()-Y", "angle(Y,gravityMean)"
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, f in zip(axes[:2], [f1, f2]):
    bins = np.linspace(X[f][np.isin(y, [3, 4])].min(), X[f][np.isin(y, [3, 4])].max(), 50)
    for k, c in [(3, CAT[0]), (4, CAT[1])]:
        ax.hist(X[f].values[y == k], bins, color=c, alpha=0.6, label=ACT_ZH[k])
    ax.set_title(f, fontsize=9); ax.set_ylabel("样本数"); ax.legend()
ax = axes[2]
for k, c in [(3, CAT[0]), (4, CAT[1])]:
    m = y == k
    ax.scatter(X[f1].values[m], X["tGravityAcc-mean()-Z"].values[m], s=4, alpha=0.4, color=c, label=ACT_ZH[k])
ax.set_xlabel(f1); ax.set_ylabel("tGravityAcc-mean()-Z"); ax.legend(markerscale=3)
fig.tight_layout(); save(fig, "e2_sit_vs_stand_gravity")
# 重叠程度：两类在 f1 上的分布重叠系数
h3, e = np.histogram(X[f1].values[y == 3], 60, range=(-1, 1), density=True)
h4, _ = np.histogram(X[f1].values[y == 4], 60, range=(-1, 1), density=True)
ov = float(np.minimum(h3, h4).sum() * (e[1] - e[0]))
pd.Series({"overlap_tGravityAcc-mean-Y": ov}).to_csv(OUT / "sit_stand_overlap.csv")
print(pd.DataFrame(peak).round(3)); print("overlap", round(ov, 3))
