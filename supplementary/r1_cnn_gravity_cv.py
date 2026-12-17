"""R1：1D-CNN 重力通道对比的训练集内交叉验证版，以及测试集配对 bootstrap。"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "supplementary"
OUT = TASK_DIR / "out"
PRED_DIR = OUT / "r1_preds"
OUT.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import torch
from sklearn.metrics import accuracy_score, f1_score

from deep import CHANNELS, DEV, predict, standardize, train
from har_data import load_raw, load_split
from protocols import metrics, p2_folds, per_class_f1

DETAIL_CSV = OUT / "r1_cnn_gravity_cv.csv"
TEST_CSV = OUT / "r1_test_by_seed.csv"
SUMMARY_CSV = OUT / "r1_summary.csv"
ARCH = "1D-CNN"
GROUPS = [
    ("全部9通道", "all9", CHANNELS["全部9通道"]),
    ("身体加速度+陀螺仪(无重力)", "no_gravity", CHANNELS["身体加速度+陀螺仪(无重力)"]),
]


def train_checked(arch, Xt, yt, Xv=None, yv=None, epochs=60, seed=0):
    """训练一次；异常或参数非有限时重试一次，仍失败则抛出。"""
    last = None
    for attempt in range(2):
        try:
            m, ep, vf = train(arch, Xt, yt, Xv, yv, epochs=epochs, seed=seed)
            finite = all(bool(torch.isfinite(p).all().item()) for p in m.parameters())
            if not finite or not np.isfinite(vf):
                raise FloatingPointError(f"non-finite model state or validation score (vf={vf})")
            return m, ep, vf
        except Exception as exc:  # noqa: BLE001 - 需要按交接文件重试一次后失败即停
            last = exc
            print(f"train attempt {attempt + 1} failed: {exc}", flush=True)
            gc.collect()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
    raise last


def subject_picks(subjects, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(subjects)
    return rng.choice(uniq, size=(n, len(uniq)), replace=True), uniq


def mean_seed_macro_f1(y, preds, idx=None):
    if idx is None:
        idx = np.arange(len(y))
    return float(np.mean([f1_score(y[idx], p[idx], average="macro") for p in preds]))


def main():
    Rtr, Rte = load_raw("train"), load_raw("test")
    _, ytr, str_ = load_split("train")
    _, yte, ste = load_split("test")
    folds = p2_folds(str_)
    print(f"device={DEV}; cv plan: 2 groups x 5 folds x 5 seeds", flush=True)

    # ---------- 训练集内 P2 5 折 × 5 种子 ----------
    rows = []
    if DETAIL_CSV.exists():
        old = pd.read_csv(DETAIL_CSV)
        rows = old.to_dict("records")
    done = {(r["channels"], int(r["fold"]), int(r["seed"])) for r in rows}

    for ch_name, safe_name, ch in GROUPS:
        for fold, (outer_tr, outer_va) in enumerate(folds):
            outer_tr_subjects = np.unique(str_[outer_tr])
            for seed in range(5):
                key = (ch_name, fold, seed)
                if key in done:
                    print(f"skip existing cv run {ch_name} fold{fold} seed{seed}", flush=True)
                    continue
                rng = np.random.RandomState(seed)
                inner_val_subjects = rng.choice(outer_tr_subjects, size=3, replace=False)
                in_val = np.isin(str_[outer_tr], inner_val_subjects)
                inner_tr_idx = outer_tr[~in_val]
                inner_va_idx = outer_tr[in_val]
                t0 = time.time()
                Xt, Xv, Xout = standardize(Rtr[inner_tr_idx][:, ch], Rtr[inner_va_idx][:, ch], Rtr[outer_va][:, ch])
                m, best_ep, inner_best = train_checked(ARCH, Xt, ytr[inner_tr_idx], Xv, ytr[inner_va_idx], epochs=60, seed=seed)
                pred = predict(m, Xout)
                fit_s = time.time() - t0
                row = dict(
                    model=ARCH, channels=ch_name, channel_key=safe_name, fold=fold, seed=seed,
                    outer_val_subjects=",".join(map(str, sorted(set(str_[outer_va])))),
                    inner_val_subjects=",".join(map(str, sorted(map(int, inner_val_subjects)))),
                    n_inner_train_subjects=len(np.unique(str_[inner_tr_idx])),
                    best_epoch=int(best_ep), inner_val_best_f1=float(inner_best),
                    outer_val_acc=float(accuracy_score(ytr[outer_va], pred)),
                    outer_val_macro_f1=float(f1_score(ytr[outer_va], pred, average="macro")),
                    fit_seconds=float(fit_s),
                )
                row.update({f"outer_val_f1_c{k}": float(v) for k, v in enumerate(per_class_f1(ytr[outer_va], pred))})
                rows.append(row)
                pd.DataFrame(rows).round(6).to_csv(DETAIL_CSV, index=False)
                print(f"cv {ch_name} fold{fold} seed{seed}: ep={best_ep}, inner={inner_best:.4f}, outer={row['outer_val_macro_f1']:.4f}, {fit_s:.1f}s", flush=True)
                del m, Xt, Xv, Xout
                gc.collect()
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()

    detail = pd.DataFrame(rows).sort_values(["channels", "fold", "seed"]).reset_index(drop=True)
    detail.round(6).to_csv(DETAIL_CSV, index=False)
    if len(detail) != 2 * 5 * 5:
        raise RuntimeError(f"CV detail rows={len(detail)}, expected 50")

    # ---------- 测试集：固定轮数 = CV 最佳轮数中位数，5 个种子 ----------
    test_rows = []
    if TEST_CSV.exists():
        old_test = pd.read_csv(TEST_CSV)
        test_rows = old_test.to_dict("records")
    test_done = {(r["channels"], int(r["seed"])) for r in test_rows}
    preds_by_group = {}
    fixed_epochs = {}

    for ch_name, safe_name, ch in GROUPS:
        med = int(np.median(detail[detail.channels == ch_name].best_epoch.values))
        fixed_epochs[ch_name] = med
        Xfull, Xtest = standardize(Rtr[:, ch], Rte[:, ch])
        preds = []
        for seed in range(5):
            pred_path = PRED_DIR / f"{safe_name}_s{seed}.npy"
            key = (ch_name, seed)
            if key in test_done and pred_path.exists():
                p = np.load(pred_path)
                print(f"skip existing test run {ch_name} seed{seed}", flush=True)
            else:
                t0 = time.time()
                m, ep, _ = train_checked(ARCH, Xfull, ytr, epochs=med, seed=seed)
                fit_s = time.time() - t0
                p = predict(m, Xtest)
                np.save(pred_path, p)
                row = dict(
                    model=ARCH, channels=ch_name, channel_key=safe_name, seed=seed, fixed_epochs=med,
                    fit_seconds=float(fit_s), **metrics(yte, p),
                    **{f"f1_c{k}": float(v) for k, v in enumerate(per_class_f1(yte, p))},
                )
                test_rows = [r for r in test_rows if not (r["channels"] == ch_name and int(r["seed"]) == seed)]
                test_rows.append(row)
                pd.DataFrame(test_rows).round(6).to_csv(TEST_CSV, index=False)
                print(f"test {ch_name} seed{seed}: epochs={med}, f1={row['macro_f1']:.4f}, {fit_s:.1f}s", flush=True)
                del m
                gc.collect()
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            preds.append(p)
        preds_by_group[ch_name] = preds

    test_detail = pd.DataFrame(test_rows).sort_values(["channels", "seed"]).reset_index(drop=True)
    test_detail.round(6).to_csv(TEST_CSV, index=False)
    if len(test_detail) != 2 * 5:
        raise RuntimeError(f"test rows={len(test_detail)}, expected 10")

    # ---------- 汇总 ----------
    summary_rows = []
    for ch_name, safe_name, _ch in GROUPS:
        g = detail[detail.channels == ch_name]
        counts = g.best_epoch.value_counts().sort_index()
        row = dict(
            section="cv_summary", model=ARCH, channels=ch_name, n_runs=len(g),
            cv_macro_f1_mean=float(g.outer_val_macro_f1.mean()), cv_macro_f1_std=float(g.outer_val_macro_f1.std()),
            cv_acc_mean=float(g.outer_val_acc.mean()), cv_acc_std=float(g.outer_val_acc.std()),
            best_epoch_mean=float(g.best_epoch.mean()), best_epoch_median=float(g.best_epoch.median()),
            best_epoch_min=int(g.best_epoch.min()), best_epoch_max=int(g.best_epoch.max()),
            best_epoch_distribution=";".join(f"{int(k)}:{int(v)}" for k, v in counts.items()),
        )
        for k in range(6):
            row[f"cv_f1_c{k}_mean"] = float(g[f"outer_val_f1_c{k}"].mean())
        summary_rows.append(row)

    piv = detail.pivot_table(index=["fold", "seed"], columns="channels", values="outer_val_macro_f1")
    diff = piv["身体加速度+陀螺仪(无重力)"] - piv["全部9通道"]
    summary_rows.append(dict(
        section="cv_paired_difference", model=ARCH,
        comparison="身体加速度+陀螺仪(无重力) − 全部9通道",
        n_pairs=int(diff.notna().sum()), diff_mean=float(diff.mean()), diff_std=float(diff.std()),
        diff_positive_ratio=float((diff > 0).mean()), diff_min=float(diff.min()), diff_max=float(diff.max()),
    ))

    for ch_name, _safe, _ch in GROUPS:
        g = test_detail[test_detail.channels == ch_name]
        row = dict(
            section="test_summary", model=ARCH, channels=ch_name, fixed_epochs=fixed_epochs[ch_name], n_seeds=len(g),
            test_acc_mean=float(g.acc.mean()), test_acc_std=float(g.acc.std()),
            test_macro_p_mean=float(g.macro_p.mean()), test_macro_p_std=float(g.macro_p.std()),
            test_macro_r_mean=float(g.macro_r.mean()), test_macro_r_std=float(g.macro_r.std()),
            test_macro_f1_mean=float(g.macro_f1.mean()), test_macro_f1_std=float(g.macro_f1.std()),
        )
        for k in range(6):
            row[f"test_f1_c{k}_mean"] = float(g[f"f1_c{k}"].mean())
            row[f"test_f1_c{k}_std"] = float(g[f"f1_c{k}"].std())
        summary_rows.append(row)

    # 配对 bootstrap：同一次受试者抽样中，两组都先对 5 个种子分别算 F1 再取均值。
    picks, uniq = subject_picks(ste, n=1000, seed=42)
    idx_by = {s: np.where(ste == s)[0] for s in uniq}
    all_name, no_name = "全部9通道", "身体加速度+陀螺仪(无重力)"
    point = mean_seed_macro_f1(yte, preds_by_group[no_name]) - mean_seed_macro_f1(yte, preds_by_group[all_name])
    boot = []
    for pick in picks:
        idx = np.concatenate([idx_by[s] for s in pick])
        boot.append(mean_seed_macro_f1(yte, preds_by_group[no_name], idx) - mean_seed_macro_f1(yte, preds_by_group[all_name], idx))
    boot = np.array(boot)
    summary_rows.append(dict(
        section="test_paired_bootstrap_difference", model=ARCH,
        comparison="身体加速度+陀螺仪(无重力) − 全部9通道",
        statistic="mean over 5 seeds of subject-resampled Macro-F1 difference",
        point=float(point), ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
        bootstrap_n=1000, bootstrap_seed=42, bootstrap_mean=float(boot.mean()), bootstrap_std=float(boot.std()),
    ))

    pd.DataFrame(summary_rows).round(6).to_csv(SUMMARY_CSV, index=False)
    print(f"wrote {DETAIL_CSV}, {TEST_CSV}, {SUMMARY_CSV}", flush=True)


if __name__ == "__main__":
    main()
