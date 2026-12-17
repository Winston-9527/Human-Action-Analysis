"""R2：传感器 × 域消融的测试集预测、配对 bootstrap CI，以及信号族重调 C 复跑。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "supplementary"
OUT = TASK_DIR / "out"
PRED_DIR = OUT / "r2_preds"
OUT.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from har_data import feature_meta, load_all
from models import BASE, ZH, make_model
from protocols import BASE_RES, metrics, p2_folds, per_class_f1

REPRO_CSV = OUT / "r2_sensor_ablation_repro.csv"
CI_CSV = OUT / "r2_sensor_ablation_ci.csv"
FAMILY_CSV = OUT / "r2_signal_family_retuned.csv"
CHECK_OUT = OUT / "r2_consistency_check.txt"
C_GRID = [0.001, 0.01, 0.05, 0.1, 1]

SUBSET_KEYS = {
    "全部特征": "all",
    "仅加速度": "acc_only",
    "仅陀螺仪": "gyro_only",
    "仅时域(含angle)": "time_with_angle",
    "仅频域": "freq_only",
    "加速度-时域": "acc_time",
    "加速度-频域": "acc_freq",
    "陀螺仪-时域": "gyro_time",
    "陀螺仪-频域": "gyro_freq",
}


def cv_and_test(name, cols, Xtr, ytr, Xte, folds, tune=False):
    """与 src/e6_ablation.py 第 1 节一致；额外返回每折分数、最佳 C 和测试预测。"""
    if tune:
        gs = GridSearchCV(BASE[name](), {"clf__C": C_GRID}, cv=folds, scoring="f1_macro", n_jobs=5)
        gs.fit(Xtr[:, cols], ytr)
        est = gs.best_estimator_
        bi = gs.best_index_
        fold_scores = np.array([gs.cv_results_[f"split{k}_test_score"][bi] for k in range(5)])
        cvf = float(gs.best_score_)
        best_c = float(gs.best_params_["clf__C"])
    else:
        fold_scores = []
        for tr, va in folds:
            pred = make_model(name).fit(Xtr[tr][:, cols], ytr[tr]).predict(Xtr[va][:, cols])
            fold_scores.append(f1_score(ytr[va], pred, average="macro"))
        fold_scores = np.array(fold_scores)
        cvf = float(fold_scores.mean())
        est = make_model(name).fit(Xtr[:, cols], ytr)
        best_c = None
    p = est.predict(Xte[:, cols])
    return dict(cvf=cvf, fold_scores=fold_scores, test_metrics=metrics(yte_global, p), per_class=per_class_f1(yte_global, p), pred=p, best_c=best_c)


def subject_picks(subjects, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(subjects)
    return rng.choice(uniq, size=(n, len(uniq)), replace=True), uniq


def bootstrap_pair_difference(y, pred_a, pred_b, subjects, picks):
    """同一批受试者抽样下，macro-F1(a) - macro-F1(b) 的 percentile bootstrap。"""
    idx_by = {s: np.where(subjects == s)[0] for s in np.unique(subjects)}
    stats = []
    for pick in picks:
        idx = np.concatenate([idx_by[s] for s in pick])
        stats.append(f1_score(y[idx], pred_a[idx], average="macro") - f1_score(y[idx], pred_b[idx], average="macro"))
    point = f1_score(y, pred_a, average="macro") - f1_score(y, pred_b, average="macro")
    stats = np.array(stats)
    return point, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)), stats


def main():
    global yte_global
    Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
    yte_global = yte
    Xtr, Xte = Xtr_df.values, Xte_df.values
    meta = feature_meta(list(Xtr_df.columns))
    folds = p2_folds(str_)

    # ---------- 1. 传感器 × 域消融：复现原 E6，并保存测试预测 ----------
    acc, gyro = meta.sensor.eq("acc").values, meta.sensor.eq("gyro").values
    tim, frq, ang = meta.domain.eq("time").values, meta.domain.eq("freq").values, meta.domain.eq("angle").values
    subsets = {
        "全部特征": np.ones(561, bool), "仅加速度": acc, "仅陀螺仪": gyro,
        "仅时域(含angle)": tim | ang, "仅频域": frq,
        "加速度-时域": acc & (tim | ang), "加速度-频域": acc & frq,
        "陀螺仪-时域": gyro & (tim | ang), "陀螺仪-频域": gyro & frq,
    }
    rows = []
    results = {}
    t0 = time.time()
    for sname, msk in subsets.items():
        cols = np.where(msk)[0]
        for mname, tune in [("LinearSVM", True), ("LightGBM", False)]:
            r = cv_and_test(mname, cols, Xtr, ytr, Xte, folds, tune)
            key = SUBSET_KEYS[sname]
            np.save(PRED_DIR / f"{mname}__{key}.npy", r["pred"])
            results[(mname, sname)] = r
            rows.append(dict(
                subset=sname, subset_key=key, n_features=len(cols), model=mname, model_zh=ZH[mname],
                best_C=r["best_c"], cv_f1=r["cvf"], cv_f1_fold_std=float(r["fold_scores"].std()),
                **{f"cv_f1_fold{k+1}": float(v) for k, v in enumerate(r["fold_scores"])},
                **{f"test_{k}": v for k, v in r["test_metrics"].items()},
                **{f"test_F1_class{k}": float(v) for k, v in enumerate(r["per_class"])},
            ))
            print(f"sensor {sname} {mname}: cv={r['cvf']:.4f}, test={r['test_metrics']['macro_f1']:.4f}", flush=True)
            pd.DataFrame(rows).round(6).to_csv(REPRO_CSV, index=False)
    repro = pd.DataFrame(rows)
    repro.round(6).to_csv(REPRO_CSV, index=False)

    # ---------- 2. 一致性核对：测试 Macro-F1 与原 results/e6 表差值 <= 0.001 ----------
    orig = pd.read_csv(BASE_RES / "e6" / "ablation_sensor_domain.csv")
    check_rows = []
    worst = 0.0
    for row in rows:
        orig_row = orig[(orig.subset == row["subset"]) & (orig.model == row["model_zh"])].iloc[0]
        diff = abs(float(row["test_macro_f1"]) - float(orig_row["macro_f1"]))
        worst = max(worst, diff)
        check_rows.append(dict(subset=row["subset"], model=row["model_zh"], rerun=row["test_macro_f1"],
                               original=float(orig_row["macro_f1"]), abs_diff=diff, ok=diff <= 0.001))
    ok = all(r["ok"] for r in check_rows)
    lines = ["R2 consistency check: test Macro-F1 vs results/e6/ablation_sensor_domain.csv"]
    for r in check_rows:
        lines.append(f"{r['subset']} | {r['model']}: rerun={r['rerun']:.6f}, original={r['original']:.6f}, abs_diff={r['abs_diff']:.6f}, {'OK' if r['ok'] else 'FAIL'}")
    lines.append(f"max_abs_diff={worst:.6f}; tolerance=0.001; {'PASS' if ok else 'FAIL'}")
    CHECK_OUT.write_text("\n".join(lines) + "\n")
    print(lines[-1], flush=True)
    if not ok:
        raise SystemExit(2)

    # ---------- 3. 配对 bootstrap：全部 - 仅加速度、全部 - 仅陀螺仪 ----------
    picks, _ = subject_picks(ste, n=1000, seed=42)
    ci_rows = []
    for mname in ["LinearSVM", "LightGBM"]:
        for other, label in [("仅加速度", "全部特征 − 仅加速度"), ("仅陀螺仪", "全部特征 − 仅陀螺仪")]:
            pa = results[(mname, "全部特征")]["pred"]
            pb = results[(mname, other)]["pred"]
            point, lo, hi, stats = bootstrap_pair_difference(yte, pa, pb, ste, picks)
            fold_diff = results[(mname, "全部特征")]["fold_scores"] - results[(mname, other)]["fold_scores"]
            ci_rows.append(dict(
                model=mname, model_zh=ZH[mname], comparison=label,
                cv_diff_mean=float(fold_diff.mean()), cv_diff_std=float(fold_diff.std()),
                **{f"cv_diff_fold{k+1}": float(v) for k, v in enumerate(fold_diff)},
                test_diff_point=float(point), test_diff_ci_low=lo, test_diff_ci_high=hi,
                bootstrap_n=1000, bootstrap_seed=42,
                bootstrap_mean=float(stats.mean()), bootstrap_std=float(stats.std()),
            ))
            print(f"bootstrap {mname} {label}: point={point:.4f}, CI=[{lo:.4f},{hi:.4f}]", flush=True)
    pd.DataFrame(ci_rows).round(6).to_csv(CI_CSV, index=False)

    # ---------- 4. 信号族逐个去掉/只保留：这次每个子集都重新选 LinearSVM 的 C ----------
    fam = meta.signal.copy()
    fam[fam.str.endswith("Mag")] = "Mag(幅值族)"
    fam_names = ["BodyAcc", "GravityAcc", "BodyAccJerk", "BodyGyro", "BodyGyroJerk", "Mag(幅值族)", "angle"]
    base = cv_and_test("LinearSVM", np.arange(561), Xtr, ytr, Xte, folds, tune=True)
    frows = [dict(family="全部特征（基线）", mode="基线", n_features=561, best_C=base["best_c"], cv_f1=base["cvf"],
                  test_f1=base["test_metrics"]["macro_f1"], dCV=0.0, dTest=0.0,
                  **{f"dF1_class{k}": 0.0 for k in range(6)})]
    for family in fam_names:
        msk = (fam == family).values
        for mode, cols in [("去掉该族", np.where(~msk)[0]), ("只用该族", np.where(msk)[0])]:
            r = cv_and_test("LinearSVM", cols, Xtr, ytr, Xte, folds, tune=True)
            frows.append(dict(
                family=family, mode=mode, n_features=len(cols), best_C=r["best_c"], cv_f1=r["cvf"],
                test_f1=r["test_metrics"]["macro_f1"], dCV=r["cvf"] - base["cvf"],
                dTest=r["test_metrics"]["macro_f1"] - base["test_metrics"]["macro_f1"],
                **{f"dF1_class{k}": float(r["per_class"][k] - base["per_class"][k]) for k in range(6)},
            ))
            print(f"family {family} {mode}: cv={r['cvf']:.4f}, test={r['test_metrics']['macro_f1']:.4f}, C={r['best_c']}", flush=True)
            pd.DataFrame(frows).round(6).to_csv(FAMILY_CSV, index=False)
    pd.DataFrame(frows).round(6).to_csv(FAMILY_CSV, index=False)
    print(f"finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
