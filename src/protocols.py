"""评估协议（P1–P4）、指标、按受试者 bootstrap、McNemar 检验。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold

from har_data import ROOT

BASE_RES = ROOT / "results"  # 共享输入（固定折划分、E4 最优超参）始终从这里读
# 输出目录可用环境变量 HAR_RESULTS 改到别处（重跑任务用，避免覆盖原结果）；默认即 results/
RES = Path(os.environ.get("HAR_RESULTS", BASE_RES))
RES.mkdir(parents=True, exist_ok=True)
SEED = 42


def p2_folds(subjects: np.ndarray, n_splits: int = 5):
    """训练集内按受试者分组的固定 5 折。受试者打乱后轮流分配，结果写入 results/folds.json。"""
    path = BASE_RES / "folds.json"
    uniq = np.unique(subjects)
    if path.exists():
        groups = json.loads(path.read_text())
    else:
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(uniq)
        groups = [sorted(int(s) for s in perm[i::n_splits]) for i in range(n_splits)]
        path.write_text(json.dumps(groups))
    folds = []
    for g in groups:
        va = np.isin(subjects, g)
        folds.append((np.where(~va)[0], np.where(va)[0]))
    return folds


def p3_loso(subjects):
    return list(LeaveOneGroupOut().split(np.zeros(len(subjects)), groups=subjects))


def p4_random(y, n_splits=5):
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def p4_group(subjects, n_splits=5):
    return list(GroupKFold(n_splits).split(np.zeros(len(subjects)), groups=subjects))


def metrics(y, p) -> dict:
    return dict(acc=accuracy_score(y, p),
                macro_p=precision_score(y, p, average="macro", zero_division=0),
                macro_r=recall_score(y, p, average="macro", zero_division=0),
                macro_f1=f1_score(y, p, average="macro"))


def per_class_f1(y, p):
    return f1_score(y, p, average=None, labels=range(6))


def subject_bootstrap_ci(y, p, subjects, n=1000, seed=SEED, fn=None):
    """按受试者有放回抽样，返回 (点估计, 2.5%, 97.5%)。"""
    fn = fn or (lambda a, b: f1_score(a, b, average="macro"))
    rng = np.random.RandomState(seed)
    uniq = np.unique(subjects)
    idx_by = {s: np.where(subjects == s)[0] for s in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[s] for s in pick])
        stats.append(fn(y[idx], p[idx]))
    return fn(y, p), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def mcnemar(y, p1, p2):
    """精确 McNemar 检验（二项分布）。返回 b, c, p 值。"""
    a_ok, b_ok = p1 == y, p2 == y
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))
    return b, c, float(p)
