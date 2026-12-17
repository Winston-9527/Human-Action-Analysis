"""统一的绘图风格：中文字体、固定类别配色顺序、类别中文名。"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from har_data import ROOT

# 分类色：固定顺序，不循环（参考 dataviz 默认 8 色的前 6 个）
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#c8c8c8"
TEXT2 = "#666666"
ACT_ZH = ["步行", "上楼", "下楼", "坐", "站", "躺"]

plt.rcParams.update({
    "font.sans-serif": ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight",
})

FIG = Path(os.environ.get("HAR_FIGURES", ROOT / "figures"))  # 可用环境变量改到别处
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
