"""E1 数据理解与预处理：数据集信息、类别分布、特征构成、原始信号示例、受试者分布。"""
import numpy as np
import pandas as pd

from har_data import ACT_NAMES, RAW_SIGNALS, feature_meta, load_all, load_raw, load_split
from plot_style import ACT_ZH, CAT, TEXT2, plt, save
from protocols import RES

OUT = RES / "e1"; OUT.mkdir(parents=True, exist_ok=True)
Xtr, ytr, str_, Xte, yte, ste = load_all()
meta = feature_meta(list(Xtr.columns))

info = pd.DataFrame([
    ("采集设备", "Samsung Galaxy S II，固定于受试者腰部"),
    ("传感器", "三轴加速度计 + 三轴陀螺仪"),
    ("采样频率", "50 Hz"),
    ("窗口", "2.56 s（128 点），相邻窗口重叠 50%"),
    ("受试者", f"30 人（训练 {len(set(str_))} 人 / 测试 {len(set(ste))} 人）"),
    ("样本数", f"{len(ytr) + len(yte)}（训练 {len(ytr)} / 测试 {len(yte)}）"),
    ("特征数", f"{Xtr.shape[1]}，取值范围 [{Xtr.values.min():.0f}, {Xtr.values.max():.0f}]"),
    ("缺失值 / 重复行", f"{int(Xtr.isna().sum().sum() + Xte.isna().sum().sum())} / "
                     f"{int(Xtr.duplicated().sum() + Xte.duplicated().sum())}"),
    ("重名特征", f"{sum('#' in c for c in Xtr.columns)} 个（bandsEnergy 未标注轴），已按出现顺序加序号去重"),
], columns=["项目", "内容"])
info.to_csv(OUT / "dataset_info.csv", index=False)

dist = pd.DataFrame({"活动": ACT_ZH,
                     "训练": np.bincount(ytr), "测试": np.bincount(yte)})
dist["合计"] = dist.训练 + dist.测试
dist["占比%"] = (dist.合计 / dist.合计.sum() * 100).round(2)
dist.to_csv(OUT / "class_distribution.csv", index=False)

comp = meta.groupby(["sensor", "domain", "signal"]).size().rename("数量").reset_index()
comp.to_csv(OUT / "feature_composition.csv", index=False)
meta.groupby(["sensor", "domain"]).size().unstack(fill_value=0).to_csv(OUT / "feature_sensor_domain.csv")
meta.stat.value_counts().to_csv(OUT / "feature_stats.csv")

subj = pd.crosstab(np.r_[str_, ste], np.r_[ytr, yte]); subj.columns = ACT_ZH
subj["split"] = ["train" if s in set(str_) else "test" for s in subj.index]
subj.to_csv(OUT / "subject_activity_counts.csv")

# ---- 图：类别分布 ----
fig, ax = plt.subplots(figsize=(6.5, 3.4))
x = np.arange(6); w = 0.38
ax.bar(x - w / 2 - 0.01, dist.训练, w, color=CAT[0], label="训练集（21 人）")
ax.bar(x + w / 2 + 0.01, dist.测试, w, color=CAT[1], label="测试集（9 人）")
for i in range(6):
    ax.text(i - w / 2, dist.训练[i] + 15, dist.训练[i], ha="center", fontsize=7.5, color=TEXT2)
    ax.text(i + w / 2, dist.测试[i] + 15, dist.测试[i], ha="center", fontsize=7.5, color=TEXT2)
ax.set_xticks(x, ACT_ZH); ax.set_ylabel("样本数"); ax.legend(loc="upper left", ncol=2)
ax.grid(axis="x", visible=False)
save(fig, "e1_class_distribution")

# ---- 图：受试者样本数 ----
fig, ax = plt.subplots(figsize=(10, 3.4))
bottom = np.zeros(len(subj))
for k in range(6):
    ax.bar(np.arange(len(subj)), subj[ACT_ZH[k]], 0.8, bottom=bottom, color=CAT[k], label=ACT_ZH[k],
           edgecolor="white", linewidth=0.5)
    bottom += subj[ACT_ZH[k]].values
ax.set_xticks(np.arange(len(subj)), [f"{s}{'*' if t == 'test' else ''}" for s, t in zip(subj.index, subj.split)], fontsize=7.5)
ax.set_xlabel("受试者编号（* 为官方测试集）"); ax.set_ylabel("样本数")
ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.12)); ax.grid(axis="x", visible=False)
save(fig, "e1_subject_distribution")

# ---- 图：每类一个典型窗口的原始信号 ----
R = load_raw("train")
t = np.arange(128) / 50
groups = [("total_acc", "总加速度 (g)"), ("body_acc", "身体加速度 (g)"), ("body_gyro", "角速度 (rad/s)")]
fig, axes = plt.subplots(6, 3, figsize=(10, 10), sharex=True)
for k in range(6):
    idx = np.where((ytr == k) & (str_ == 1))[0]
    i = idx[len(idx) // 2]
    for j, (g, lab) in enumerate(groups):
        ax = axes[k, j]
        for a, axis in enumerate("xyz"):
            ax.plot(t, R[i, RAW_SIGNALS.index(f"{g}_{axis}")], lw=1.1, color=CAT[a], label=axis)
        if k == 0: ax.set_title(lab, fontsize=10)
        if j == 0: ax.set_ylabel(ACT_ZH[k], rotation=0, labelpad=18, fontsize=11)
        ax.tick_params(labelsize=7)
for j in range(3):
    axes[-1, j].set_xlabel("时间 (s)")
    lo = min(axes[k, j].get_ylim()[0] for k in range(6)); hi = max(axes[k, j].get_ylim()[1] for k in range(6))
    for k in range(6): axes[k, j].set_ylim(lo, hi)
axes[0, 2].legend(ncol=3, fontsize=8, loc="upper right")
fig.tight_layout()
save(fig, "e1_raw_signal_examples")
print(dist); print(info)
