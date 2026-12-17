"""R3：深度模型用全部 21 名训练受试者、固定轮数重训并在官方测试集评估。"""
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
PRED_DIR = OUT / "r3_preds"
OUT.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import torch

from deep import CHANNELS, DEV, predict, standardize, train
from har_data import load_raw, load_split
from protocols import metrics, per_class_f1, subject_bootstrap_ci

CSV_OUT = OUT / "r3_deep_full21.csv"
PLAN = [("1D-CNN", 26), ("CNN-LSTM", 34)]
CHANNEL_NAME = "全部9通道"
CHANNELS_USE = CHANNELS[CHANNEL_NAME]


def train_checked(arch, Xt, yt, epochs, seed):
    """训练一次；异常或参数非有限时重试一次，仍失败则抛出。"""
    last = None
    for attempt in range(2):
        try:
            m, ep, vf = train(arch, Xt, yt, epochs=epochs, seed=seed)
            finite = all(bool(torch.isfinite(p).all().item()) for p in m.parameters())
            if not finite:
                raise FloatingPointError("non-finite model parameters")
            return m, ep, vf
        except Exception as exc:  # noqa: BLE001 - 按交接文件重试一次后失败即停
            last = exc
            print(f"{arch} seed{seed} train attempt {attempt + 1} failed: {exc}", flush=True)
            gc.collect()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
    raise last


def main():
    Rtr, Rte = load_raw("train"), load_raw("test")
    _, ytr, str_ = load_split("train")
    _, yte, ste = load_split("test")
    assert len(np.unique(str_)) == 21
    print(f"device={DEV}; training subjects={len(np.unique(str_))}; channel={CHANNEL_NAME}", flush=True)

    rows = []
    if CSV_OUT.exists():
        old = pd.read_csv(CSV_OUT)
        rows = old[old.row_type == "seed"].to_dict("records")
    done = {(r["model"], int(r["seed"])) for r in rows}

    for arch, epochs in PLAN:
        Xfull, Xtest = standardize(Rtr[:, CHANNELS_USE], Rte[:, CHANNELS_USE])
        for seed in range(5):
            if (arch, seed) in done:
                print(f"skip existing {arch} seed{seed}", flush=True)
                continue
            t0 = time.time()
            m, ep, _ = train_checked(arch, Xfull, ytr, epochs, seed)
            fit_s = time.time() - t0
            pred = predict(m, Xtest)
            np.save(PRED_DIR / f"{arch}_s{seed}.npy", pred)
            row = dict(
                row_type="seed", model=arch, channels=CHANNEL_NAME, seed=seed, fixed_epochs=epochs,
                train_subjects=21, fit_seconds=float(fit_s), **metrics(yte, pred),
                **{f"f1_c{k}": float(v) for k, v in enumerate(per_class_f1(yte, pred))},
            )
            rows = [r for r in rows if not (r["model"] == arch and int(r["seed"]) == seed)]
            rows.append(row)
            pd.DataFrame(rows).round(6).to_csv(CSV_OUT, index=False)
            print(f"{arch} seed{seed}: f1={row['macro_f1']:.4f}, acc={row['acc']:.4f}, {fit_s:.1f}s", flush=True)
            del m
            gc.collect()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

    seed_rows = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
    if len(seed_rows) != len(PLAN) * 5:
        raise RuntimeError(f"seed rows={len(seed_rows)}, expected {len(PLAN) * 5}")

    out_rows = seed_rows.to_dict("records")
    for arch, epochs in PLAN:
        g = seed_rows[seed_rows.model == arch].copy()
        med_val = float(np.median(g.macro_f1.values))
        med_seed = int(g[np.isclose(g.macro_f1.values, med_val)].iloc[0].seed)
        pred = np.load(PRED_DIR / f"{arch}_s{med_seed}.npy")
        point, lo, hi = subject_bootstrap_ci(yte, pred, ste, n=1000, seed=42)
        row = dict(
            row_type="summary", model=arch, channels=CHANNEL_NAME, fixed_epochs=epochs, train_subjects=21,
            n_seeds=len(g), acc_mean=float(g.acc.mean()), acc_std=float(g.acc.std()),
            macro_p_mean=float(g.macro_p.mean()), macro_p_std=float(g.macro_p.std()),
            macro_r_mean=float(g.macro_r.mean()), macro_r_std=float(g.macro_r.std()),
            macro_f1_mean=float(g.macro_f1.mean()), macro_f1_std=float(g.macro_f1.std()),
            fit_seconds_mean=float(g.fit_seconds.mean()),
            median_f1_seed=med_seed, median_seed_macro_f1=float(point),
            bootstrap_ci_low=lo, bootstrap_ci_high=hi, bootstrap_n=1000, bootstrap_seed=42,
        )
        for k in range(6):
            row[f"f1_c{k}_mean"] = float(g[f"f1_c{k}"].mean())
            row[f"f1_c{k}_std"] = float(g[f"f1_c{k}"].std())
        out_rows.append(row)
        print(f"{arch}: mean_f1={row['macro_f1_mean']:.4f}±{row['macro_f1_std']:.4f}, median_seed={med_seed}, CI=[{lo:.4f},{hi:.4f}]", flush=True)

    pd.DataFrame(out_rows).round(6).to_csv(CSV_OUT, index=False)
    print(f"wrote {CSV_OUT}", flush=True)


if __name__ == "__main__":
    main()
