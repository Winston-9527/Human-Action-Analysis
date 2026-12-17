#!/usr/bin/env bash
# 一键复现全部实验（E1–E7）。结果写入 results/，图写入 figures/。
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
bash scripts/download_data.sh
cd src
for s in e1_eda e2_features e3_selection e4_models e4_deep e5_eval e6_ablation e7_protocol make_report; do
  echo "=== $s ==="; $PY -u "$s.py"
done
# 补充实验（按需运行）：for s in ../supplementary/r{1,2,3,4,5}_*.py; do $PY -u "$s"; done
