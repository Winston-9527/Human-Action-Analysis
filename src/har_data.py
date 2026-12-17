"""UCI HAR (Human Activity Recognition Using Smartphones) 数据读取与特征分组工具。

Kaggle 版本 (uciml/human-activity-recognition-with-smartphones) 的 train.csv / test.csv
即由本原始数据集的 X/y/subject 文件拼接而成，两者样本与特征完全一致。
原始版本额外提供 Inertial Signals（原始 128 点窗口信号），可用于端到端神经网络对比。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "UCI HAR Dataset"

ACTIVITIES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
ACT_NAMES = [ACTIVITIES[i] for i in range(1, 7)]
ACT_ZH = ["步行", "上楼", "下楼", "坐姿", "站立", "躺卧"]

RAW_SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


def feature_names() -> list[str]:
    names = pd.read_csv(DATA_DIR / "features.txt", sep=r"\s+", header=None, names=["i", "name"])["name"].tolist()
    # 原始特征表中 bandsEnergy 存在 42 组重名（X/Y/Z 三轴未标注），加序号去重
    seen: dict[str, int] = {}
    out = []
    for n in names:
        k = seen.get(n, 0)
        out.append(n if k == 0 else f"{n}#{k}")
        seen[n] = k + 1
    return out


def load_split(split: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    d = DATA_DIR / split
    X = pd.read_csv(d / f"X_{split}.txt", sep=r"\s+", header=None, names=feature_names())
    y = pd.read_csv(d / f"y_{split}.txt", header=None)[0].to_numpy() - 1  # 0..5
    s = pd.read_csv(d / f"subject_{split}.txt", header=None)[0].to_numpy()
    return X, y, s


def load_all():
    Xtr, ytr, str_ = load_split("train")
    Xte, yte, ste = load_split("test")
    return Xtr, ytr, str_, Xte, yte, ste


def load_raw(split: str) -> np.ndarray:
    """返回 (N, 9, 128) 原始惯性信号。"""
    d = DATA_DIR / split / "Inertial Signals"
    arr = [np.loadtxt(d / f"{sig}_{split}.txt") for sig in RAW_SIGNALS]
    return np.stack(arr, axis=1).astype(np.float32)


# ---------------- 特征分组 ----------------
def feature_meta(names: list[str]) -> pd.DataFrame:
    """按传感器 / 域 / 信号类型 / 统计量对 561 个特征打标签。"""
    rows = []
    for n in names:
        base = n.split("#")[0]
        if base.startswith("angle("):
            # angle 特征由重力分量与身体加速度/角速度均值计算，单独成组
            sensor = "gyro" if "Gyro" in base else "acc"
            domain = "angle"
            signal = "angle"
            stat = "angle"
        else:
            domain = "time" if base.startswith("t") else "freq"
            sensor = "gyro" if "Gyro" in base else "acc"
            m = re.match(r"^[tf](Body|Gravity)(Body)?(Acc|Gyro)(Jerk)?(Mag)?", base)
            if m:
                signal = ("Gravity" if m.group(1) == "Gravity" else "Body") + m.group(3) + (m.group(4) or "") + (m.group(5) or "")
            else:
                signal = "other"
            stat = re.search(r"-([A-Za-z]+)\(", base)
            stat = stat.group(1) if stat else "other"
        rows.append(dict(name=n, sensor=sensor, domain=domain, signal=signal, stat=stat))
    return pd.DataFrame(rows)
