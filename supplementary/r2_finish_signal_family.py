"""R2 续跑：补齐信号族重调 C 表中因执行中断缺失的行。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "supplementary"
OUT = TASK_DIR / "out"
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import GridSearchCV

from har_data import feature_meta, load_all
from models import BASE
from protocols import metrics, p2_folds, per_class_f1

FAMILY_CSV = OUT / "r2_signal_family_retuned.csv"
C_GRID = [0.001, 0.01, 0.05, 0.1, 1]
FAM_NAMES = ["BodyAcc", "GravityAcc", "BodyAccJerk", "BodyGyro", "BodyGyroJerk", "Mag(幅值族)", "angle"]


def cv_and_test_tuned(cols, Xtr, ytr, Xte, yte, folds):
    """与 r2_sensor_ablation_ci.py 相同的 LinearSVM 重调 C 训练/测试流程。"""
    gs = GridSearchCV(BASE["LinearSVM"](), {"clf__C": C_GRID}, cv=folds, scoring="f1_macro", n_jobs=5)
    gs.fit(Xtr[:, cols], ytr)
    est = gs.best_estimator_
    pred = est.predict(Xte[:, cols])
    return dict(
        best_c=float(gs.best_params_["clf__C"]),
        cvf=float(gs.best_score_),
        test_metrics=metrics(yte, pred),
        per_class=per_class_f1(yte, pred),
    )


def row_index(rows, family, mode):
    for i, row in enumerate(rows):
        if row["family"] == family and row["mode"] == mode:
            return i
    return None


def main():
    if not FAMILY_CSV.exists():
        raise SystemExit(f"missing partial table: {FAMILY_CSV}")
    Xtr_df, ytr, str_, Xte_df, yte, _ste = load_all()
    Xtr, Xte = Xtr_df.values, Xte_df.values
    meta = feature_meta(list(Xtr_df.columns))
    folds = p2_folds(str_)
    rows = pd.read_csv(FAMILY_CSV).to_dict("records")

    t0 = time.time()
    base = cv_and_test_tuned(np.arange(561), Xtr, ytr, Xte, yte, folds)
    base_i = row_index(rows, "全部特征（基线）", "基线")
    if base_i is None:
        raise SystemExit("partial table lacks baseline row")
    base_row = rows[base_i]
    dc = abs(float(base_row["cv_f1"]) - base["cvf"])
    dt = abs(float(base_row["test_f1"]) - base["test_metrics"]["macro_f1"])
    print(f"baseline check: cv={base['cvf']:.6f}, test={base['test_metrics']['macro_f1']:.6f}, diffs=({dc:.8f},{dt:.8f})", flush=True)
    if dc > 1e-5 or dt > 1e-5 or float(base_row["best_C"]) != base["best_c"]:
        raise SystemExit("baseline mismatch; not overwriting partial table")

    fam = meta.signal.copy()
    fam[fam.str.endswith("Mag")] = "Mag(幅值族)"
    for family in FAM_NAMES:
        msk = (fam == family).values
        for mode, cols in [("去掉该族", np.where(~msk)[0]), ("只用该族", np.where(msk)[0])]:
            if row_index(rows, family, mode) is not None:
                print(f"skip existing family {family} {mode}", flush=True)
                continue
            r = cv_and_test_tuned(cols, Xtr, ytr, Xte, yte, folds)
            rows.append(dict(
                family=family, mode=mode, n_features=len(cols), best_C=r["best_c"], cv_f1=r["cvf"],
                test_f1=r["test_metrics"]["macro_f1"], dCV=r["cvf"] - base["cvf"],
                dTest=r["test_metrics"]["macro_f1"] - base["test_metrics"]["macro_f1"],
                **{f"dF1_class{k}": float(r["per_class"][k] - base["per_class"][k]) for k in range(6)},
            ))
            pd.DataFrame(rows).round(6).to_csv(FAMILY_CSV, index=False)
            print(f"family {family} {mode}: cv={r['cvf']:.4f}, test={r['test_metrics']['macro_f1']:.4f}, C={r['best_c']}", flush=True)

    expected = 1 + len(FAM_NAMES) * 2
    if len(rows) != expected:
        raise SystemExit(f"rows={len(rows)}, expected {expected}")
    order = {"基线": 0, "去掉该族": 1, "只用该族": 2}
    rows.sort(key=lambda r: (-1 if r["family"] == "全部特征（基线）" else FAM_NAMES.index(r["family"]) * 10 + order[r["mode"]]))
    pd.DataFrame(rows).round(6).to_csv(FAMILY_CSV, index=False)
    print(f"wrote {FAMILY_CSV} rows={len(rows)} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
