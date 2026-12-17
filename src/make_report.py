"""生成结果汇总网页 docs/RESULTS.html：表格直接读取 results/ 下的 CSV，图片引用 figures/ 下的 PNG。
运行： python src/make_report.py
"""
import html
import json
import re

import numpy as np
import pandas as pd

from har_data import ROOT

R = ROOT / "results"


def csv(p, **kw):
    return pd.read_csv(R / p, **kw)


def fmt(v, nd=4):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def table(df, nd=4, best=None, best_mode="max", note=None, pct=()):
    """df → HTML 表格。best: 需要高亮最优值的列名列表。pct: 以百分数显示的列。"""
    cols = list(df.columns)
    hi = {}
    for c in best or []:
        s = pd.to_numeric(df[c], errors="coerce")
        hi[c] = s.idxmax() if best_mode == "max" else s.idxmin()
    out = ['<div class="tw"><table><thead><tr>' + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols) + "</tr></thead><tbody>"]
    NUMSTR = re.compile(r"^[\d.\-]+(±[\d.]+)?$|^\[[\d., \-]+\]")
    for i in df.index:
        cells = []
        for c in cols:
            v = df.at[i, c]
            if pd.api.types.is_integer_dtype(df[c]):
                txt, num = str(int(v)), True
            elif c in pct and isinstance(v, (float, np.floating)):
                txt, num = f"{v * 100:.2f}%", True
            else:
                txt = fmt(v, nd)
                num = isinstance(v, (int, float, np.integer, np.floating)) or (isinstance(v, str) and bool(NUMSTR.match(v)))
            cls = ["num"] if num else []
            if c in hi and hi[c] == i:
                cls.append("best")
            cells.append(f'<td class="{" ".join(cls)}">{txt}</td>')
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table></div>")
    if note:
        out.append(f'<p class="note">{note}</p>')
    return "".join(out)


def fig(name, cap, wide=False):
    return (f'<figure class="{"wide" if wide else ""}"><a href="../figures/{name}.png" target="_blank">'
            f'<img src="../figures/{name}.png" alt="{html.escape(cap)}" loading="lazy"></a>'
            f"<figcaption>{cap}</figcaption></figure>")


def section(sid, title, body):
    return f'<section id="{sid}"><h2>{title}</h2>{body}</section>'


def kpi(value, label, sub=""):
    return f'<div class="kpi"><div class="kv">{value}</div><div class="kl">{label}</div><div class="ks">{sub}</div></div>'


# ======================= 数据 =======================
ms = csv("e5/model_summary.csv")
cls_res = csv("e4/classical_results.csv")
loso = pd.read_csv(R / "e5/loso_summary.csv", header=[0, 1], index_col=0)
mc = csv("e5/mcnemar_pairwise.csv")
e3s = json.loads((R / "e3/summary.json").read_text())
abl = csv("e6/ablation_sensor_domain.csv")
cnn = csv("e6/cnn_channel_ablation.csv")
ts = csv("e6/two_stage_result.csv")
gap = csv("e7/protocol_gap.csv")
errp = csv("e6/error_pairs.csv")

best_row = ms.iloc[pd.to_numeric(ms.Macro_F1, errors="coerce").idxmax()]
lin_f1 = abl[(abl.subset == "全部特征") & (abl.model == "线性SVM")].macro_f1.iloc[0]
acc_only = abl[(abl.subset == "仅加速度") & (abl.model == "线性SVM")].macro_f1.iloc[0]
sit_stand = errp[((errp.真实 == "坐") & (errp.预测 == "站")) | ((errp.真实 == "站") & (errp.预测 == "坐"))].占全部错误.sum()
gmin, gmax = gap["差值(百分点)"].min(), gap["差值(百分点)"].max()

# ======================= 正文 =======================
parts = []

# ---------- 总览 ----------
parts.append(section("overview", "结论速览", f"""
<div class="kpis">
{kpi(f"{float(best_row.Macro_F1):.3f}", "最优 Macro-F1", "LDA 降维 + kNN，官方测试集")}
{kpi(f"+{(lin_f1 - acc_only) * 100:.1f}", "陀螺仪带来的提升（百分点）", f"线性SVM：仅加速度 {acc_only:.3f} → 全部 {lin_f1:.3f}")}
{kpi(f"{sit_stand * 100:.0f}%", "坐 ↔ 站占全部错误", "最优模型的测试集错误")}
{kpi(f"{gmin:.1f}–{gmax:.1f}", "随机划分虚高（百分点）", "对比按受试者划分")}
</div>
<ol class="findings">
<li><b>评估必须按受试者划分。</b>随机划分把同一个人、甚至重叠一半的相邻窗口同时放进训练集和测试集，准确率会虚高 {gmin:.1f}–{gmax:.1f} 个百分点（E7）。</li>
<li><b>最优模型是 LDA 降维 + kNN</b>（Macro-F1 {float(best_row.Macro_F1):.4f}）。但它和线性 SVM、RBF-SVM 的差异在统计上不显著（McNemar 检验 p = 0.18 和 0.31），论文中应表述为「几个线性类模型并列最优」。树模型和深度模型反而更差。</li>
<li><b>加速度是主力，陀螺仪是补充</b>，加入后提升约 5 个百分点。只用陀螺仪时躺、坐的 F1 只有约 0.74，因为陀螺仪测不到重力方向。</li>
<li><b>重力信息有两面性。</b>它是识别躺卧的关键，但 CNN 去掉重力通道后，坐、站的 F1 反而分别提高 5、7 个百分点，整体从 0.936 升到 0.947（E6）。</li>
<li><b>坐 ↔ 站是主要误差</b>，而且集中在少数几个受试者身上。两阶段分类也解决不了，属于「手机戴在腰上」这种传感方式本身的局限。</li>
<li><b>特征冗余很强。</b>L1 逻辑回归只用 80 个特征，就能保住全特征 99.7% 的性能；但去掉冗余特征并不能提升精度。</li>
</ol>
<div class="callout"><b>阅读说明</b>：除特别注明外，所有数字都是<b>官方测试集</b>（9 名未参与训练的受试者，2947 条）上的结果。超参数、特征数、阈值都在训练集内按受试者分组的 5 折交叉验证（下文称"CV"）上选定，测试集只用于最终报告。表中<span class="best-demo">绿色底</span>标出该列最优值。点击图片可查看大图。</div>
"""))

# ---------- 方案调整 ----------
dev = pd.DataFrame([
    ("新增模型「LDA 降维 + kNN」", "E3 发现 LDA 降到 5 维后接 kNN 的 CV 明显最好。按方案「E3 的最优降维组合纳入 E4」，把它加入模型对比"),
    ("RBF-SVM 的 C 扩到 1000、gamma 扩到 1e-5；kNN 的 k 扩到 51", "第一轮搜索的最优值落在搜索范围边界上，扩大后重搜。RBF-SVM 最终仍选在 C=1000、gamma=1e-4，相当于很平滑的决策边界，接近线性模型"),
    ("留一受试者实验从 3 个模型增加到 4 个", "加入 CV 最优的 LDA+kNN；线性 SVM、LightGBM、1D-CNN 保留"),
    ("CNN 输入通道对比增加「身体加速度 + 陀螺仪（去掉重力）」", "用来直接检验重力方向信息起什么作用"),
    ("特征组合对比中，LightGBM 沿用 E4 选出的超参数", "LightGBM 一次网格搜索约 7 分钟，9 个子集都重搜代价太高。线性 SVM 仍在每个子集上重新选 C"),
    ("深度模型的留一受试者实验放在单独进程里运行", "macOS 上 PyTorch 与 LightGBM 在同一进程里会因 OpenMP 库冲突而崩溃"),
], columns=["调整", "原因"])
parts.append(section("deviation", "与实验方案相比的调整", table(dev)))

# ---------- E1 ----------
dist = csv("e1/class_distribution.csv")
parts.append(section("e1", "E1 数据理解与预处理", f"""
<div class="two">{table(csv("e1/dataset_info.csv"))}{table(dist, nd=2)}</div>
<ul>
<li>六类样本基本均衡，占比在 {dist["占比%"].min():.2f}%–{dist["占比%"].max():.2f}% 之间，不需要重采样。主指标仍用 Macro-F1。</li>
<li>30 名受试者每人都有全部 6 类活动，单人单类最少 36 条。</li>
<li>原始波形图很直观：三种动态活动的信号有明显的周期性起伏；坐、站、躺的信号都是平的，区别只在重力落在哪个轴上。躺卧时重力从 X 轴转到了 Z 轴。</li>
</ul>
{fig("e1_raw_signal_examples", "图 1　六类活动的典型原始信号窗口（受试者 1，每类取一个 2.56 s 窗口）。三列分别为总加速度、身体加速度、角速度", wide=True)}
<div class="two">{fig("e1_class_distribution", "图 2　各类样本数（官方训练 / 测试集）")}{fig("e1_subject_distribution", "图 3　各受试者样本数（* 为测试集受试者）")}</div>
"""))

# ---------- E2 ----------
Fg = csv("e2/F_median_by_group.csv")
Fg.insert(0, "分组", Fg.sensor.map({"acc": "加速度", "gyro": "陀螺仪"}) + "-" + Fg.domain.map({"time": "时域", "freq": "频域", "angle": "angle"}))
Fg = Fg.drop(columns=["sensor", "domain"]).rename(columns={"F_all": "六类整体", "F_dyn_vs_static": "动态 vs 静态",
                                                          "F_within_dynamic": "动态内部", "F_within_static": "静态内部", "F_sit_vs_stand": "坐 vs 站"})
top50 = csv("e2/top50_composition.csv").rename(columns={"Unnamed: 0": "层级"})
top50["层级"] = top50["层级"].map({"F_all": "六类整体", "F_dyn_vs_static": "动态 vs 静态", "F_within_dynamic": "动态内部",
                                 "F_within_static": "静态内部", "F_sit_vs_stand": "坐 vs 站"})
ov = csv("e2/sit_stand_overlap.csv").iloc[0, 1]
parts.append(section("e2", "E2 人体活动特征分析", f"""
<h3>时域：幅值、Jerk、重力方向</h3>
{fig("e2_key_features_box", "图 4　代表性特征按活动的分布（蓝：动态；橙：静态）", wide=True)}
<p>动态和静态在幅值、Jerk 类特征上完全分开。躺卧可以靠重力 X 分量、X 轴与重力的夹角单独识别出来。坐和站在这些特征上几乎重合。</p>
<h3>频域：步频</h3>
<div class="two">{fig("e2_spectrum", "图 5　身体加速度 / 角速度幅值的平均功率谱（训练集）")}<div>{table(csv("e2/spectrum_peak.csv"), nd=3)}
<p>步行和上楼的主频都是 1.56 Hz，就是步频；下楼的主频在 3.5 Hz（步频的二次谐波），总能量约为步行的 3 倍。静态类的总能量只有动态类的约 1/25–1/200，且大部分集中在 0–3 Hz。</p></div></div>
<h3>判别力：ANOVA F 值</h3>
<p>ANOVA F 值衡量单个特征区分各类的能力，越大越好。下表按「传感器-域」分组取中位数，分层级计算：</p>
{table(Fg, nd=1)}
<p><b>不同层级靠的是不同的特征。</b>区分动态和静态，靠「有没有在动」，陀螺仪时域特征最强；区分三种动态活动，主要靠加速度；区分三种静态活动，几乎完全靠与重力方向有关的 angle 特征。</p>
<div class="two">{fig("e2_top50_composition", "图 6　各层级 F 值前 50 名特征的来源构成")}<div>{table(top50, nd=0)}</div></div>
<h3>坐 vs 站</h3>
{fig("e2_sit_vs_stand_gravity", "图 7　坐与站在重力特征上的分布", wide=True)}
<p>坐和站在 <code>tGravityAcc-mean()-Y</code> 上的分布重叠系数为 <b>{ov:.2f}</b>，这部分重叠就是两类无法完全分开的根源。另外，坐 vs 站判别力前 50 的特征里有 28 个来自陀螺仪：站立时身体会轻微摇晃，角速度比坐着稍大。</p>
"""))

# ---------- E3 ----------
cf = csv("e3/corr_filter_cv.csv").rename(columns={"threshold": "|r| 阈值", "n_features": "保留维数", "cv_f1_mean": "CV-F1 均值", "cv_f1_std": "CV-F1 标准差"})
cf["|r| 阈值"] = cf["|r| 阈值"].map(lambda t: "不去冗余" if t == 1.0 else f"{t:.2f}")
cur = csv("e3/selection_curve_cv.csv").pivot(index="method", columns="k", values="cv_f1_mean")
cur = cur.loc[["L1-逻辑回归", "LightGBM重要性", "互信息", "PCA", "ANOVA-F"]].reset_index().rename(columns={"method": "方法 \\ k"})
cur.columns = [str(c) for c in cur.columns]
lda = csv("e3/lda_results.csv").rename(columns={"method": "方法", "cv_f1_mean": "CV-F1", "cv_f1_std": "CV 标准差",
                                               "test_acc": "测试 Acc", "test_macro_p": "测试 P", "test_macro_r": "测试 R", "test_macro_f1": "测试 Macro-F1"})
jac = csv("e3/top50_jaccard.csv").rename(columns={"Unnamed: 0": ""})
need = e3s["pca_components_needed"]; cr = e3s["corr_pair_ratio"]
parts.append(section("e3", "E3 相关性分析、降维与特征选择", f"""
<h3>相关性</h3>
<div class="two">{fig("e3_corr_heatmap", "图 8　561 维特征相关系数矩阵（按传感器-域-信号排序）")}<div>
<ul><li>|r| &gt; 0.8 的特征对占 {cr["0.8"] * 100:.1f}%，&gt; 0.9 的占 {cr["0.9"] * 100:.1f}%，&gt; 0.95 的占 {cr["0.95"] * 100:.1f}%。</li>
<li>同组特征平均 |r| = {e3s["mean_abs_r_within_group"]:.3f}，跨组 = {e3s["mean_abs_r_across_group"]:.3f}，加速度与陀螺仪之间 = {e3s["mean_abs_r_acc_gyro"]:.3f}：冗余不仅存在于组内，跨组也很普遍。</li></ul>
<h4>相关性去冗余（按 F 值从高到低贪心保留）</h4>{table(cf, best=["CV-F1 均值"])}
<p>去冗余对性能没有帮助：保留 287 维时，CV-F1 只降 0.3 个百分点。</p></div></div>
<h3>无监督降维：PCA</h3>
<div class="two">{fig("e3_pca_variance", f"图 9　PCA 累计解释方差：80% / 90% / 95% / 99% 分别需要 {need['0.8']} / {need['0.9']} / {need['0.95']} / {need['0.99']} 个主成分")}{fig("e3_pca_scatter", f"图 10　PCA 前两个主成分（PC1 单独解释 {e3s['pca_first2_var'][0] * 100:.1f}% 方差，基本就是运动强度）")}</div>
<h3>有监督降维：LDA，以及 t-SNE 可视化</h3>
<div class="two">{fig("e3_lda_scatter", "图 11　LDA 前两个判别方向：六类分得比 PCA 清楚得多")}{fig("e3_tsne", "图 12　t-SNE（仅用于可视化）")}</div>
{table(lda, best=["CV-F1", "测试 Macro-F1"])}
<p><b>LDA 降到 5 维后接 kNN，CV-F1 达到 0.955</b>，比所有直接用 561 维的模型都高约 2 个百分点，交叉验证的标准差也最小。因此把它作为「降维 + 分类器」组合纳入 E4 的模型对比。</p>
<h3>特征选择方法对比（分类器统一用线性 SVM，表中为 CV-F1）</h3>
<div class="two">{fig("e3_selection_curve", "图 13　特征数 k 与 CV-F1 的关系")}<div>{table(cur)}</div></div>
<ul><li>要用很少的特征时，<b>L1 逻辑回归最好</b>：80 维就能达到全部特征的 99.7%。</li>
<li>ANOVA-F 最差：它单独给每个特征打分，选出来的前几十个特征高度相关、信息重复。</li>
<li>四种方法各自选出的前 50 个特征彼此很少重合（Jaccard 相似度 0.06–0.18，见下表），说明有很多组不同的特征都能达到差不多的效果。</li></ul>
{table(jac, nd=3)}
"""))

# ---------- E4/E5 ----------
mt = ms.drop(columns=["key", "训练秒", "推理ms每样本"]).rename(columns={"CV_F1": "CV-F1", "Macro_P": "Macro-P", "Macro_R": "Macro-R", "Macro_F1": "Macro-F1", "F1_95CI": "Macro-F1 95% CI"})
mt["_s"] = pd.to_numeric(mt["Macro-F1"].astype(str).str.split("±").str[0])
mt = mt.sort_values("_s", ascending=False).drop(columns="_s").reset_index(drop=True)
for c in ["Acc", "Macro-P", "Macro-R", "Macro-F1"]:
    mt[c] = mt[c].map(lambda v: v if "±" in str(v) else f"{float(v):.4f}")
bp = json.loads((R / "e4/best_params.json").read_text())
from models import ZH
bpt = pd.DataFrame([(ZH[k], ", ".join(f"{a.replace('clf__', '').replace('lda__', 'lda.')}={b}" for a, b in v.items()),
                     f"{cls_res.set_index('model').loc[k, 'fit_seconds']:.2f}") for k, v in bp.items()],
                   columns=["模型", "CV 选出的超参数", "训练时间 (s)"])
mcl = mc[(mc.A == "LDA降维+kNN") | (mc.B == "LDA降维+kNN")].copy()
mcl["对比模型"] = np.where(mcl.A == "LDA降维+kNN", mcl.B, mcl.A)
mcl["显著(p<0.05)"] = np.where(mcl["p值"] < 0.05, "是", "否")
mcl["p值"] = mcl["p值"].map(lambda p: f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")
mcl = mcl[["对比模型", "A对B错", "A错B对", "p值", "显著(p<0.05)"]].rename(columns={"A对B错": "LDA+kNN 对、对方错", "A错B对": "LDA+kNN 错、对方对"})
lo = pd.DataFrame({"模型": loso.index,
                   "每人准确率 均值": loso[("acc", "mean")].values, "标准差": loso[("acc", "std")].values,
                   "最差一人": loso[("acc", "min")].values, "中位数": loso[("acc", "median")].values,
                   "30 人汇总 Macro-F1": loso[("pooled", "macro_f1")].values}).sort_values("30 人汇总 Macro-F1", ascending=False).reset_index(drop=True)
worst = csv("e5/loso_worst_subjects.csv").rename(columns={"model": "模型", "subject": "受试者", "acc": "准确率", "main_error": "主要错误", "count": "该类错误数", "total_errors": "总错误数"})
parts.append(section("e5", "E4 / E5 模型构建、评估与对比", f"""
<h3>总表（官方测试集）</h3>
{table(mt, best=["Acc", "Macro-P", "Macro-R", "Macro-F1"], note="深度模型为 5 个随机种子的均值 ± 标准差；它的「CV-F1」一栏是早停用的验证折上的 F1。95% 置信区间按测试受试者做 bootstrap（1000 次），因为同一个人的窗口彼此不独立。")}
<ul><li>手工特征加线性 / 接近线性的模型就够了：LDA+kNN、线性 SVM、RBF-SVM、逻辑回归排在前四。</li>
<li>深度模型直接用原始信号、不需要人工设计特征，能达到 0.935，但比手工特征低约 3 个百分点。它在早停验证集上 F1 达到 0.99，到测试集只有 0.935，说明对没见过的人泛化不够好。</li>
<li>95% 置信区间普遍有 4–10 个百分点宽，说明只有 9 个测试受试者时，结果受个别人的影响很大。</li></ul>
<h3>各类效果与混淆矩阵</h3>
<div class="two">{fig("e5_per_class_f1_heatmap", "图 14　各模型在六类活动上的 F1")}{fig("e5_confusion_matrices", "图 15　四个代表模型的混淆矩阵")}</div>
<p>所有模型的短板都是坐和站：最好的模型这两类 F1 也只有约 0.92。动态和静态之间几乎没有混淆。树模型和 CNN 还会在三种走路之间出错。</p>
<h3>显著性：LDA+kNN 与其他模型的 McNemar 检验</h3>
{table(mcl)}
<p>LDA+kNN 和线性 SVM、RBF-SVM <b>没有显著差异</b>；和其余模型的差异都显著。</p>
<h3>留一受试者交叉验证（30 折）</h3>
<div class="two">{fig("e5_loso_boxplot", "图 16　每个受试者被留出作测试时的准确率（每个点代表一个人）")}<div>{table(lo, best=["每人准确率 均值", "最差一人", "30 人汇总 Macro-F1"])}</div></div>
<p>模型排名和官方划分下一致。不同人之间差异很大（最好 100%，最差约 75%），而且错得多的总是那几个人：S14 主要是步行被判成上楼，S16 主要是站被判成坐。个体差异（走路姿势、手机怎么戴）是主要的误差来源。</p>
{table(worst)}
<h3>超参数</h3>
{table(bpt)}
"""))

# ---------- E6 ----------
ab = abl.pivot(index="subset", columns="model", values="macro_f1").loc[list(dict.fromkeys(abl.subset))]
nf = abl.drop_duplicates("subset").set_index("subset").n_features
ab.insert(0, "维数", nf)
ab = ab.reset_index().rename(columns={"subset": "特征组合", "线性SVM": "线性SVM Macro-F1", "LightGBM": "LightGBM Macro-F1"})
fam = csv("e6/signal_family.csv")
fd = fam[fam["mode"] == "去掉该族"][["family", "n_features", "test_f1", "dTest"]].copy()
fd["dTest"] = fd.dTest * 100
fd = fd.rename(columns={"family": "去掉的信号族", "n_features": "剩余维数", "test_f1": "测试 Macro-F1", "dTest": "变化（百分点）"})
fo = fam[fam["mode"] == "只用该族"][["family", "n_features", "test_f1"]].rename(columns={"family": "只用该信号族", "n_features": "维数", "test_f1": "测试 Macro-F1"})
cn = cnn.rename(columns={"channels": "CNN 输入通道", "n": "种子数", "macro_f1_mean": "Macro-F1 均值", "macro_f1_std": "标准差"})
cn = cn.rename(columns={c: c[3:] + " F1" for c in cn.columns if c.startswith("F1_")})
cn = cn.sort_values("Macro-F1 均值", ascending=False).reset_index(drop=True)
eb = csv("e6/errors_by_subject.csv").rename(columns={"subject": "受试者", "n": "样本数", "errors": "错误数"})
ts2 = ts.rename(columns={"acc": "Acc", "macro_f1": "Macro-F1", "坐到站": "坐→站", "站到坐": "站→坐"})[["方法", "Acc", "Macro-F1", "坐→站", "站→坐", "第一阶段准确率"]]
cand = csv("e6/two_stage_static_candidates.csv").rename(columns={"candidate": "静态组候选分类器", "static_cv_f1": "静态组 CV-F1", "n_features": "维数"})
parts.append(section("e6", "E6 特征贡献与误差分析", f"""
<h3>加速度 vs 陀螺仪，时域 vs 频域</h3>
{fig("e6_ablation_sensor_domain", "图 17　不同特征组合的 Macro-F1（左）与线性SVM 的各类 F1（右）", wide=True)}
{table(ab, best=["线性SVM Macro-F1", "LightGBM Macro-F1"])}
<ul><li><b>两类传感器互补</b>：仅加速度 0.910，仅陀螺仪 0.831，两者合用 0.962。</li>
<li>只用陀螺仪时，躺卧和坐的 F1 都只有约 0.73，因为陀螺仪测不到重力方向。</li>
<li>线性模型用时域特征更好（仅时域 0.960）；树模型用频域特征更好（LightGBM 0.924，线性 SVM 只有 0.876）。</li>
<li>只用加速度频域特征时，坐的 F1 只有 0.45：频域特征在去掉直流分量后就丢掉了重力方向信息。</li></ul>
<h3>按信号族：去掉一个 / 只用一个</h3>
{fig("e6_signal_family_drop", "图 18　去掉某一信号族后各类 F1 的变化（线性SVM，蓝 = 下降，红 = 上升）")}
<div class="two">{table(fd, nd=3)}{table(fo, best=["测试 Macro-F1"])}</div>
<p>去掉任何一个信号族，F1 的变化都在 −1.2 到 +0.2 个百分点之间：冗余很强，没有哪一族是不可替代的。影响最大的是两族陀螺仪信号。但单独使用时，任何一族都远不够用（最好的 BodyAcc 也只有 0.82）。</p>
<h3>CNN 输入通道对比：重力信息的两面性</h3>
{table(cn, best=["Macro-F1 均值", "坐 F1", "站 F1", "躺 F1"])}
<div class="callout warn"><b>重力通道起两面作用。</b>它是识别躺卧的关键：去掉后躺卧 F1 从 0.99 降到 0.90。但它会让坐和站变差：去掉后两类 F1 分别提高约 5 和 7 个百分点，整体也从 0.936 升到 0.947。可能的原因是，重力方向很依赖每个人戴手机的方式，CNN 容易记住这种个人习惯，换一个人就不适用了。</div>
<h3>混淆分析（LDA 降维 + kNN）</h3>
<div class="two">{table(errp.rename(columns={"count": "数量", "占全部错误": "占全部错误"}), pct=("占全部错误",))}{table(eb)}</div>
{fig("e6_sit_stand_errors", "图 19　坐 / 站错分样本（橙点）在重力特征平面上的位置：正好落在两类分布的重叠区", wide=True)}
<p>坐 ↔ 站的错误约占全部错误的 3/4，而且集中在少数几个人身上：S10 一人就有 20 条坐被判成站，S12 有 11 条。</p>
<h3>两阶段分类（先分动态 / 静态，再在组内细分）</h3>
<div class="two">{table(cand, best=["静态组 CV-F1"])}{table(ts2)}</div>
<p><b>这是一个负结果。</b>第一阶段几乎完美（99.97%），但最终 Macro-F1 从 0.965 降到 0.958：坐→站只少了 3 条，站→坐反而多了 7 条。说明坐和站的混淆源于特征本身信息不够，改分类结构解决不了。</p>
"""))

# ---------- E7 ----------
pc = csv("e7/protocol_comparison.csv").rename(columns={"model": "模型", "protocol": "划分方式", "acc_mean": "Acc 均值", "acc_std": "Acc 标准差", "f1_mean": "Macro-F1 均值", "f1_std": "Macro-F1 标准差"})
parts.append(section("e7", "E7 评估协议对比：随机划分 vs 按受试者划分", f"""
<div class="two">{fig("e7_protocol_comparison", "图 20　同一模型在两种 5 折划分下的准确率（柱上数字为差值，单位：百分点）")}<div>{table(gap.rename(columns={"model": "模型"}), nd=4)}</div></div>
<p>随机划分的准确率比按受试者划分高出 <b>{gmin:.1f}–{gmax:.1f}</b> 个百分点，而且标准差明显偏小，给人「又准又稳」的错觉。kNN 最依赖「测试集里有和训练集几乎一样的样本」，所以高估得最多。</p>
{table(pc)}
"""))

NAV = [("overview", "结论速览"), ("deviation", "方案调整"), ("e1", "E1 数据理解"), ("e2", "E2 特征分析"),
       ("e3", "E3 降维与选择"), ("e5", "E4/E5 模型对比"), ("e6", "E6 贡献与误差"), ("e7", "E7 协议对比")]
CSS = """
:root{--bg:#fafaf8;--card:#fff;--ink:#191919;--ink2:#5c5c5c;--line:#e6e4df;--accent:#257de0;--best:#e3f4e7;--warn:#fff6e5}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 -apple-system,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif}
nav{position:fixed;top:0;left:0;bottom:0;width:210px;padding:28px 18px;border-right:1px solid var(--line);background:#fff;overflow:auto}
nav .t{font-weight:600;font-size:14px;margin-bottom:14px;line-height:1.5}
nav a{display:block;color:var(--ink2);text-decoration:none;font-size:14px;padding:5px 10px;border-radius:6px}
nav a:hover,nav a.on{background:#eef4fc;color:var(--accent)}
main{margin-left:210px;padding:36px 48px 80px;max-width:1320px}
header h1{font-size:26px;margin:0 0 6px}header p{color:var(--ink2);margin:0}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:26px 30px;margin:26px 0}
h2{font-size:20px;margin:0 0 14px;padding-bottom:10px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:26px 0 10px}h4{font-size:14px;margin:16px 0 6px}
.tw{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;font-size:13px;width:auto;min-width:50%}
th{background:#f3f2ee;font-weight:600;text-align:left;white-space:nowrap}
th,td{padding:6px 12px;border-bottom:1px solid var(--line)}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.best{background:var(--best);font-weight:600}
tbody tr:hover{background:#fafaf6}
.note{font-size:12.5px;color:var(--ink2);margin:4px 0 12px}
figure{margin:14px 0}figure img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
figure.wide{max-width:100%}figcaption{font-size:13px;color:var(--ink2);margin-top:6px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:26px;align-items:start}
@media(max-width:1100px){.two{grid-template-columns:1fr}nav{display:none}main{margin-left:0;padding:20px}}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:6px 0 18px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kv{font-size:28px;font-weight:650;color:var(--accent);font-variant-numeric:tabular-nums}
.kl{font-size:13.5px;font-weight:600}.ks{font-size:12px;color:var(--ink2)}
.findings li{margin:6px 0}
.callout{background:#eef4fc;border-left:4px solid var(--accent);padding:12px 16px;border-radius:6px;margin:14px 0;font-size:14px}
.callout.warn{background:var(--warn);border-color:#f2a600}
.best-demo{background:var(--best);padding:0 4px;border-radius:3px}
code{background:#f3f2ee;padding:1px 5px;border-radius:4px;font-size:13px}
"""
JS = """
const links=[...document.querySelectorAll('nav a')];
const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+e.target.id))}})},{rootMargin:'-40% 0px -55% 0px'});
document.querySelectorAll('section').forEach(s=>obs.observe(s));
"""
page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UCI HAR 人体活动识别 · 实验结果汇总</title><style>{CSS}</style></head>
<body><nav><div class="t">UCI HAR 人体活动识别<br>实验结果</div>{"".join(f'<a href="#{i}">{t}</a>' for i, t in NAV)}</nav>
<main><header><h1>基于智能手机惯性传感器的人体活动识别：实验结果汇总</h1>
<p>数据：UCI HAR（Kaggle uciml 同源），30 名受试者，10299 条窗口，561 维特征 + 9 通道原始信号。表格由 <code>src/make_report.py</code> 直接读取 <code>results/</code> 生成。</p></header>
{"".join(parts)}</main><script>{JS}</script></body></html>"""
(ROOT / "docs" / "RESULTS.html").write_text(page, encoding="utf-8")
print("written", ROOT / "docs" / "RESULTS.html", len(page) // 1024, "KB")
