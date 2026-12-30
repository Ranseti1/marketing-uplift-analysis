"""Generate and execute notebooks/02_exploratory_analysis.ipynb with real outputs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / ".jupyter_kernels" / "kernels" / "py312"
KERNEL_DIR.mkdir(parents=True, exist_ok=True)
(KERNEL_DIR / "kernel.json").write_text(
    json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (Project)",
        "language": "python",
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter_kernels")

import nbformat as nbf
from nbclient import NotebookClient
from IPython.display import Image, display

OUT = ROOT / "notebooks" / "02_exploratory_analysis.ipynb"
ASSETS = ROOT / "assets"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 02 探索性数据分析（Phase 2）

**范围**：仅做描述性探索，不做 ATE 显著性检验、HTE、Uplift 建模与 ROI 计算。
**数据纪律**：保留全量 64,000 行；CUPED 预评估仅使用锁定的 80% 开发集（`random_state=42`），测试集完全不参与。
**图表来源**：`src/eda.py` 统一生成的 6 组 PNG（含 SVG 矢量版），本 notebook 逐模块展示并复算核心统计量。
"""),
        code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import Image, display

sys.path.insert(0, str(Path.cwd().parent / 'src'))
from eda import load_analysis_frame, gini, profile_table

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 140)
ASSETS = Path.cwd().parent / 'assets'
df = load_analysis_frame()
print('数据形状:', df.shape, '| 开发集:', (df.split == 'dev').sum(), '| 测试集:', (df.split == 'test').sum())

"""),
        md("""
## 模块 1：客户历史消费价值与集中度

关注：分布形态、29.99 美元聚集点、Top 1/5/10/20% 消费贡献、洛伦兹曲线与 Gini 系数。
"""),
        code("""
h = df.history
q = {f'p{k}': round(float(h.quantile(k/100)), 2) for k in [10, 25, 50, 75, 90, 95, 99]}
hs = np.sort(h.values)[::-1]
top = {f'Top {p}%': round(float(hs[:int(len(hs)*p/100)].sum()/hs.sum()*100), 2) for p in [1, 5, 10, 20]}
print('均值/中位数/标准差/偏度/峰度:', round(h.mean(),2), round(h.median(),2), round(h.std(),2), round(h.skew(),3), round(h.kurtosis(),3))
print('分位数:', q)
print('Gini:', round(gini(h.values), 4))
print('高价值用户历史消费贡献:', top)
print('29.99 美元人数与占比:', int((h == 29.99).sum()), f'{(h==29.99).mean()*100:.2f}%')
display(Image(filename=ASSETS / 'fig1_history_distribution.png'))
"""),
        md("""
## 模块 2：购买间隔与生命周期（R-M 二维分析）

数据缺少完整购买频次，**只做 R-M 二维分析，不称为完整 RFM**。
"""),
        code("""
rec = profile_table(df, 'recency_band', ['1-3月(近期)', '4-6月(中期)', '7-9月(较久)', '10-12月(长期)'])
rec[['cohort','n','share_pct','avg_history','median_history','newbie_rate','multichannel_rate']]
"""),
        code("display(Image(filename=ASSETS / 'fig2_recency_heatmap.png'))"),
        md("""
## 模块 3：商品购买偏好

由 `mens, womens` 构造 `product_preference`；**历史购买偏好不等于用户性别**。数据中不存在 `Neither` 类。
"""),
        code("""
pref = profile_table(df, 'product_preference', ['Mens Only', 'Womens Only', 'Both'])
pref[['cohort','n','share_pct','avg_history','median_history','avg_recency','newbie_rate','multichannel_rate']]
"""),
        code("display(Image(filename=ASSETS / 'fig3_product_preference.png'))"),
        md("""
## 模块 4：渠道与地域画像

展示层统一将原始 `Surburban` 规范为 `Suburban`，raw 字段保留不变。
"""),
        code("""
ch = profile_table(df, 'channel', ['Web', 'Phone', 'Multichannel'])
rg = profile_table(df, 'zip_display', ['Urban', 'Suburban', 'Rural'])
pd.concat([ch, rg])[['dimension','cohort','n','share_pct','median_history','avg_recency','newbie_rate']]
"""),
        code("display(Image(filename=ASSETS / 'fig4_channel_region.png'))"),
        md("""
## 模块 5：实验后总体行为漏斗

顶部为**随机分配客户（含对照组）**，不是"触达用户"。仅描述总体，不做分组显著性检验。
"""),
        code("""
n_visit, n_conv = int(df.visit.sum()), int(df.conversion.sum())
funnel = pd.DataFrame([
    {'stage':'随机分配客户(含对照组)', 'n':len(df), 'pct_of_total':100.0},
    {'stage':'两周内访问网站', 'n':n_visit, 'pct_of_total':round(n_visit/len(df)*100,4)},
    {'stage':'两周内完成购买', 'n':n_conv, 'pct_of_total':round(n_conv/len(df)*100,4)},
    {'stage':'产生消费金额', 'n':int((df.spend>0).sum()), 'pct_of_total':round((df.spend>0).mean()*100,4)},
])
print('总体访问率 %.4f%%；总体转化率 %.4f%%；访问后购买率 %.4f%%；RPU $%.4f；ARPPU $%.2f' % (
    df.visit.mean()*100, df.conversion.mean()*100, n_conv/n_visit*100, df.spend.mean(), df.loc[df.spend>0,'spend'].mean()))
funnel
"""),
        code("display(Image(filename=ASSETS / 'fig5_behavior_funnel.png'))"),
        md("""
## 模块 6：结果变量统计特征

`spend` 零值占比 99.10%，P95/P99 全量均为 0，最大值 $499 出现 12 次（疑似金额上限）；这种极端零膨胀与厚尾会影响后续参数检验与模型选择。
"""),
        code("""
pos = df.loc[df.spend > 0, 'spend']
print('零值占比 %.4f%%；正值人数 %d；全量偏度 %.2f，峰度 %.2f' % (
    (df.spend==0).mean()*100, len(pos), df.spend.skew(), df.spend.kurtosis()))
print('全量 P95/P99/P99.9/Max:', df.spend.quantile(.95), df.spend.quantile(.99), round(df.spend.quantile(.999),2), df.spend.max())
print('正值均值/中位数/P95:', round(pos.mean(),2), pos.median(), pos.quantile(.95))
print('499 美元出现次数:', int((df.spend==499).sum()))
print('正值 Top1% 购买者贡献:', round(np.sort(pos.values)[::-1][:max(1,int(len(pos)*.01))].sum()/pos.sum()*100,2), '%')
display(Image(filename=ASSETS / 'fig6_spend_distribution.png'))
"""),
        md("""
## 模块 7：CUPED 适用性预评估（仅开发集）

单变量线性调整的理论方差缩减比例为 `VR = ρ²`。本阶段**不计算正式 CUPED 处理效应**；如实报告相关性强弱，避免为了简历关键词机械使用 CUPED。
"""),
        code("""
dev = df[df.split == 'dev']
rows = []
for cov in ['history', 'recency']:
    for out in ['visit', 'conversion', 'spend']:
        r = stats.pearsonr(dev[cov], dev[out]).statistic
        rows.append({'covariate':cov, 'outcome':out, 'pearson_r':round(float(r),6),
                     'theoretical_VR_pct':round(float(r**2*100),4)})
cuped = pd.DataFrame(rows)
cuped
"""),
        md("""
## Phase 2 阶段总结

- 历史消费呈明显长尾（Gini≈0.507，Top 20% 贡献 53.72%），29.99 美元为 12.42% 客户的聚集点，也是几乎全部重复记录来源。
- 近期购买（1–3 月）客群历史价值最高；`Both` 双品类与 `Multichannel` 多渠道是高价值高活跃客群；地域差异很小。
- 总体漏斗：64,000 → 9,394 访问（14.68%）→ 578 购买（0.903%），访问后购买率 6.15%，ARPPU $116.36。
- 结果变量 99.10% 为零、正值右偏（skew 1.76）、$499 出现 12 次，后续需 Bootstrap / 稳健推断。
- CUPED 预评估：就已检查的两个连续实验前变量 `history` 与 `recency` 而言，单变量理论方差缩减均 <0.6%（最高 recency→visit 0.53%），**CUPED 对本数据几乎无实质收益**，Phase 3 应如实记录并仅作敏感性对照；其余六个实验前特征尚未在单变量线性调整范围内逐一验证。

**待验证假设（留待 Phase 3/4）**：男士邮件描述性均值更高是否显著；收入增长是否主要由购买人数而非客单价驱动；29.99 客群与双品类/多渠道客群是否存在异质性处理效应。

**禁止事项**：本阶段不做 ATE 显著性检验、HTE、Uplift 与 ROI；等待 Phase 2 评审后再进入 Phase 3。
"""),
    ]

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "py312"}
    nb.metadata["language_info"] = {"name": "python"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=300, kernel_name="py312",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    nbf.write(nb, OUT)
    print(f"Executed notebook saved: {OUT}")


if __name__ == "__main__":
    main()
