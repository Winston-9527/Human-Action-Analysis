#!/usr/bin/env bash
# 下载 UCI HAR 原始数据（Kaggle uciml/human-activity-recognition-with-smartphones 的数据来源，样本与特征一致，
# 另含 Inertial Signals 原始信号）。数据不纳入版本库。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ ! -d "data/UCI HAR Dataset" ]; then
  curl -L -o data/raw/uci_har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
  unzip -oq data/raw/uci_har.zip -d data/raw
  unzip -oq "data/raw/UCI HAR Dataset.zip" -d data
  rm -rf data/__MACOSX
fi
echo "数据位于 data/UCI HAR Dataset"
