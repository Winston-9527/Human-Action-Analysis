"""R4：四种 5 折划分对比，并加入训练量匹配的随机划分对照。

输出不写入仓库原 results/ 或 figures/。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "supplementary"
OUT = TASK_DIR / "out"
FIG_OUT = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)
os.environ["HAR_FIGURES"] = str(FIG_OUT)
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from har_data import load_all, load_raw
from models import make_model
from plot_style import CAT, TEXT2, plt, save

CSV_OUT = OUT / "r4_split_protocols.csv"
CHECK_OUT = OUT / "r4_validation.txt"
REF_CSV = TASK_DIR / "split_study.csv"
MODELS = ["LinearSVM", "LDA+kNN", "kNN", "RandomForest"]


def build_segments(y: np.ndarray, s: np.ndarray, R0: np.ndarray):
    """连续片段：同人同活动且相邻窗口后/前 64 点一致。返回 seg、片段内位置、片段长度。"""
    link = np.r_[False, (s[1:] == s[:-1]) & (y[1:] == y[:-1]) & np.isclose(R0[:-1, 64:], R0[1:, :64], atol=1e-6).all(1)]
    seg = np.cumsum(~link) - 1
    pos = np.zeros(len(y), int)
    n_in = np.bincount(seg)
    for g in range(seg.max() + 1):
        idx = np.where(seg == g)[0]
        pos[idx] = np.arange(len(idx))
    return link, seg, pos, n_in


def purge(tr, te, link, n):
    """从训练集中去掉与测试窗口重叠的相邻窗口（同一片段内前后各 1 个）。"""
    te_set = np.zeros(n, bool)
    te_set[te] = True
    prev = np.r_[False, link[1:] & te_set[:-1]]
    nxt = np.r_[link[1:] & te_set[1:], False]
    nb = prev | nxt
    return tr[~nb[tr]]


def evaluate(protocols, X, y):
    rows = []
    t_start = time.time()
    for pname, folds, family in protocols:
        for model in MODELS:
            acc, f1 = [], []
            for fold, (tr, te) in enumerate(folds):
                clf = make_model(model)
                pred = clf.fit(X[tr], y[tr]).predict(X[te])
                acc.append(accuracy_score(y[te], pred))
                f1.append(f1_score(y[te], pred, average="macro"))
            rows.append(dict(
                protocol=pname,
                protocol_family=family,
                model=model,
                acc_mean=float(np.mean(acc)),
                acc_std=float(np.std(acc)),
                f1_mean=float(np.mean(f1)),
                f1_std=float(np.std(f1)),
                train_frac=float(np.mean([len(tr) / len(y) for tr, _ in folds])),
                n_train_mean=float(np.mean([len(tr) for tr, _ in folds])),
            ))
            print(f"{pname} | {model}: acc={np.mean(acc):.4f}, f1={np.mean(f1):.4f}, train_frac={rows[-1]['train_frac']:.4f}", flush=True)
            pd.DataFrame(rows).round(6).to_csv(CSV_OUT, index=False)
    print(f"evaluation finished in {time.time() - t_start:.1f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    Xtr, ytr, s_tr, Xte, yte, s_te = load_all()
    X = np.r_[Xtr.values, Xte.values]
    y = np.r_[ytr, yte]
    s = np.r_[s_tr, s_te]
    R0 = np.concatenate([load_raw("train")[:, 0], load_raw("test")[:, 0]])
    link, seg, pos, n_in = build_segments(y, s, R0)
    print(f"segments={seg.max() + 1}, median_len={np.median(n_in)}", flush=True)

    rnd = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    rnd_purged = [(purge(tr, te, link, len(y)), te) for tr, te in rnd]

    chunk = (pos * 5 // n_in[seg]).astype(int)
    temporal = []
    for k in range(5):
        te = np.where(chunk == k)[0]
        tr = np.where(chunk != k)[0]
        temporal.append((purge(tr, te, link, len(y)), te))

    # 训练量匹配对照：按交接文件，取①的随机训练集，用同一个 RandomState(42)
    # 依次对每一折下采样；测试折仍用①的随机测试折。这样它们衡量的是
    # “随机划分在相同训练量下”的基准，而不是改变测试集。
    rng = np.random.RandomState(42)
    matched2, matched3 = [], []
    for k, (tr_rnd, te_rnd) in enumerate(rnd):
        target2 = len(rnd_purged[k][0])
        target3 = len(temporal[k][0])
        matched2.append((np.sort(rng.choice(tr_rnd, size=target2, replace=False)), te_rnd))
        matched3.append((np.sort(rng.choice(tr_rnd, size=target3, replace=False)), te_rnd))

    protocols = [
        ("① 随机划分（原样）", rnd, "original"),
        ("①-matched-② 随机训练量匹配", matched2, "matched"),
        ("①-matched-③ 随机训练量匹配", matched3, "matched"),
        ("② 随机划分 + 去掉重叠邻居", rnd_purged, "original"),
        ("③ 同一人内按时间分块", temporal, "original"),
        ("④ 按受试者划分", list(GroupKFold(5).split(X, y, s)), "original"),
    ]
    df = evaluate(protocols, X, y)
    df.round(6).to_csv(CSV_OUT, index=False)

    ref = pd.read_csv(REF_CSV)
    got1 = float(df[(df.protocol == "① 随机划分（原样）") & (df.model == "LinearSVM")].acc_mean.iloc[0])
    got4 = float(df[(df.protocol == "④ 按受试者划分") & (df.model == "LinearSVM")].acc_mean.iloc[0])
    ref1 = float(ref[(ref.protocol == "① 随机划分（原样）") & (ref.model == "LinearSVM")].acc.iloc[0])
    ref4 = float(ref[(ref.protocol == "④ 按受试者划分") & (ref.model == "LinearSVM")].acc.iloc[0])
    d1, d4 = abs(got1 - ref1), abs(got4 - ref4)
    lines = [
        "R4 consistency check: LinearSVM accuracy vs split_study.csv",
        f"① random: rerun={got1:.6f}, reference={ref1:.6f}, abs_diff={d1:.6f}, tolerance=0.001",
        f"④ subject: rerun={got4:.6f}, reference={ref4:.6f}, abs_diff={d4:.6f}, tolerance=0.001",
    ]
    ok = d1 <= 0.001 and d4 <= 0.001
    lines.append("PASS" if ok else "FAIL")
    CHECK_OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not ok:
        raise SystemExit(2)

    order = [p for p, _, _ in protocols]
    colors = dict(zip(MODELS, CAT[:len(MODELS)]))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(order))
    bw = 0.19
    for i, model in enumerate(MODELS):
        vals, errs = [], []
        for p in order:
            row = df[(df.protocol == p) & (df.model == model)].iloc[0]
            vals.append(row.acc_mean)
            errs.append(row.acc_std)
        ax.bar(x + (i - 1.5) * bw, vals, bw * 0.92, yerr=errs, color=colors[model], label=model,
               error_kw=dict(ecolor=TEXT2, lw=0.8, capsize=2))
    train_fracs = [df[df.protocol == p].train_frac.iloc[0] for p in order]
    short_names = {
        "① 随机划分（原样）": "①随机",
        "①-matched-② 随机训练量匹配": "①匹配②",
        "①-matched-③ 随机训练量匹配": "①匹配③",
        "② 随机划分 + 去掉重叠邻居": "②去重叠",
        "③ 同一人内按时间分块": "③时间块",
        "④ 按受试者划分": "④按受试者",
    }
    labels = [f"{short_names[p]}\n训练占比 {tf:.2f}" for p, tf in zip(order, train_fracs)]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0.84, 1.0)
    ax.set_ylabel("准确率（5 折均值 ± 标准差）")
    ax.set_title("四种划分方式及训练量匹配对照（全部 30 人）", fontsize=11)
    ax.legend(ncol=4, fontsize=8, loc="lower left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "r4_split_protocols")
    print(f"wrote {CSV_OUT} and figure", flush=True)


if __name__ == "__main__":
    main()
