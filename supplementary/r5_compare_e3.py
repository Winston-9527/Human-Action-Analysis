"""R5：比较重跑生成的 E3 表与仓库原 results/e3 表。数值容差 1e-4。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "supplementary"
OUT = TASK_DIR / "out"
NEW_DIR = OUT / "e3_rerun_results" / "e3"
ORIG_DIR = ROOT / "results" / "e3"
OUT_TXT = OUT / "r5_e3_compare.txt"
TOL = 1e-4


def compare_frames(new: pd.DataFrame, old: pd.DataFrame):
    issues = []
    maxdiff = 0.0
    if new.shape != old.shape:
        issues.append(f"shape new={new.shape} old={old.shape}")
        return maxdiff, issues
    if list(new.columns) != list(old.columns):
        issues.append("columns differ")
        return maxdiff, issues
    for col in new.columns:
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            both_nan = np.isnan(av) & np.isnan(bv)
            same_nan_or_close = both_nan | np.isclose(av, bv, atol=TOL, rtol=0.0, equal_nan=True)
            if not bool(same_nan_or_close.all()):
                bad = np.where(~same_nan_or_close)[0]
                issues.append(f"column {col}: {len(bad)} numeric mismatches, first rows {bad[:5].tolist()}")
            finite = np.isfinite(av) & np.isfinite(bv)
            if finite.any():
                maxdiff = max(maxdiff, float(np.max(np.abs(av[finite] - bv[finite]))))
        else:
            eq = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
            if not bool(eq.all()):
                bad = np.where(~eq.to_numpy())[0]
                issues.append(f"column {col}: {len(bad)} non-numeric mismatches, first rows {bad[:5].tolist()}")
    return maxdiff, issues


def compare_json_obj(new, old, path="$", maxdiff=0.0, issues=None):
    if issues is None:
        issues = []
    if isinstance(new, (int, float)) and not isinstance(new, bool) and isinstance(old, (int, float)) and not isinstance(old, bool):
        d = abs(float(new) - float(old))
        maxdiff = max(maxdiff, d)
        if d > TOL:
            issues.append(f"{path}: new={new!r}, old={old!r}, abs_diff={d:.6g}")
        return maxdiff, issues
    if type(new) is not type(old):
        issues.append(f"{path}: type new={type(new).__name__}, old={type(old).__name__}")
        return maxdiff, issues
    if isinstance(new, dict):
        if set(new) != set(old):
            issues.append(f"{path}: keys differ new_only={sorted(set(new)-set(old))}, old_only={sorted(set(old)-set(new))}")
        for k in sorted(set(new) & set(old)):
            maxdiff, issues = compare_json_obj(new[k], old[k], f"{path}.{k}", maxdiff, issues)
        return maxdiff, issues
    if isinstance(new, list):
        if len(new) != len(old):
            issues.append(f"{path}: length new={len(new)}, old={len(old)}")
        for i, (a, b) in enumerate(zip(new, old)):
            maxdiff, issues = compare_json_obj(new[i], old[i], f"{path}[{i}]", maxdiff, issues)
        return maxdiff, issues
    if new != old:
        issues.append(f"{path}: new={new!r}, old={old!r}")
    return maxdiff, issues


def main():
    if not NEW_DIR.exists():
        raise SystemExit(f"missing rerun directory: {NEW_DIR}")
    names = sorted({p.name for p in NEW_DIR.glob("*.csv")} | {p.name for p in ORIG_DIR.glob("*.csv")} | {"summary.json"})
    lines = [
        "R5 E3 reproduction comparison",
        f"new={NEW_DIR.relative_to(ROOT)}",
        f"original={ORIG_DIR.relative_to(ROOT)}",
        f"numeric_tolerance={TOL}",
        "",
    ]
    n_bad = 0
    for name in names:
        new_path, old_path = NEW_DIR / name, ORIG_DIR / name
        if not new_path.exists():
            lines.append(f"{name}: 不一致（重跑结果缺失）")
            n_bad += 1
            continue
        if not old_path.exists():
            lines.append(f"{name}: 不一致（原结果缺失）")
            n_bad += 1
            continue
        if name.endswith(".csv"):
            maxdiff, issues = compare_frames(pd.read_csv(new_path), pd.read_csv(old_path))
        elif name == "summary.json":
            maxdiff, issues = compare_json_obj(json.loads(new_path.read_text()), json.loads(old_path.read_text()))
        else:
            continue
        if issues:
            n_bad += 1
            lines.append(f"{name}: 不一致，max_numeric_diff={maxdiff:.8g}")
            lines.extend(f"  - {x}" for x in issues[:12])
            if len(issues) > 12:
                lines.append(f"  - ... 另有 {len(issues) - 12} 项")
        else:
            lines.append(f"{name}: 一致，max_numeric_diff={maxdiff:.8g}")
    lines.extend(["", f"summary: {len(names) - n_bad}/{len(names)} files consistent; inconsistent={n_bad}"])
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
