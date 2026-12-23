# VCStockRank

[![Tests](https://github.com/ilovemiku520/VCStockRank/actions/workflows/tests.yml/badge.svg)](https://github.com/ilovemiku520/VCStockRank/actions/workflows/tests.yml)  [![Python 3.11 and 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-2764b3)](docs/RUNS.md)  [![License](https://img.shields.io/badge/License-All%20rights%20reserved-50677b)](LICENSE)

**简体中文** · [English](README.en.md)　|　[逐日数据](reports/20261223/) · [启动工作台](#quick-start) · [训练模型](docs/RUNS.md) · [核验结果](#verify)

VCStockRank 是一个 A 股横截面排序研究工作台。可以从模型排名追踪到每日持仓、交易成本和组合收益，也可以离线查看实验数据，或按自己的参数运行研究。

> [保留所有权利](LICENSE)。使用项目中受保护的原创内容前，须取得著作权人的书面许可。

<a id="results"></a>
## 用排名缩小候选池，有帮助吗？

**2026 年 9 月 22 日至 12 月 23 日** · 225 只 A 股 · 61 个交易日 · 按收盘价模拟

每天按模型打分，剔除最低的 45 只，剩余 180 只等权持有。与全部 225 只等权持有相比，结果如何？两组都每天调仓，按相同费率扣除交易费和滑点。

[![SVD 筛选后亏损 13.99%，全部持有亏损 16.30%。四种模型中三种减少亏损，一种扩大亏损。](reports/20261223/exclusion-zh.svg)](reports/20261223/)

**按 SVD 评分筛选后，少亏了 2.32 个百分点。** 61 个交易日中有 34 天跑赢全部持有。用全窗口岭回归做同样的筛选，反而多亏了 0.58 个百分点。这项探索是在查看结果后做的，能否在新时段复现仍待验证。差值均用未舍入的收益计算。

### 排名能区分哪些股票？

按秩一 SVD 的评分从高到低分成五组。最低分组的次日平均收益最差，表现最好的是第二组。这个结果值得用来研究如何排除弱项，直接买入最高分组的依据还不充分。

[![五组股票的次日平均毛收益，以及单独模拟的十股组合扣费前后表现](reports/20261223/screening-zh.svg)](reports/20261223/#what-the-scores-separated)

### 如果只持有 10 只，结果如何？

下面是另一项**十股组合**模拟，允许保留排名仍在缓冲区内的持仓。SVD 扣费后亏损 **12.55%**，比未扣费的等权参考（−16.02%）高 **3.48 个百分点**，但最大回撤也更大（25.64% 对 23.16%）。9 月和 10 月都跑输了等权参考。

[![四个十股组合相对等权毛收益的差值，按月及全期展示，单位为百分点](reports/20261223/relative.svg)](reports/20261223/#where-the-losses-occurred)

| 模型与逐日数据 | 净收益 | 最大回撤 | 日均排名 IC |
|:--|--:|--:|--:|
| [秩一矩阵 SVD](reports/20261223/svd/) | −12.55% | 25.64% | 0.0773 |
| [三轴 HOSVD](reports/20261223/hosvd/) | −27.12% | 36.72% | 0.0639 |
| [PCA 岭回归](reports/20261223/pca/) | −32.08% | 41.65% | 0.0296 |
| [全窗口岭回归](reports/20261223/full/) | −32.21% | 38.84% | −0.0039 |

[查看分析](reports/20261223/) · [累计收益图](reports/20261223/returns.svg) · [月度收益图](reports/20261223/monthly.svg) · [配对区间图](reports/20261223/intervals.svg) · [筛选分析 CSV](reports/20261223/utility.csv) · [组合指标 CSV](reports/20261223/metrics.csv)

排名 IC 衡量每天的模型排序与下一交易日实际收益排名的一致程度。十股组合之间的三组日净收益差区间都包含零。这些区间不适用于上面的 180 只筛选实验。

<a id="quick-start"></a>
## 在本地查看实验

使用 Python 3.11 或 3.12。查看仓库自带的结果无需安装 PyTorch，无需显卡、行情账户或重新下载行情。

```bash
git clone https://github.com/ilovemiku520/VCStockRank.git
cd VCStockRank
python -m venv .venv
```

在 Windows PowerShell 中运行 `.\.venv\Scripts\Activate.ps1` 激活环境。macOS 和 Linux 使用 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```

打开 [本地工作台](http://127.0.0.1:8501)。在 **最新结果** 中切换累计收益、月度收益和每日 IC，按模型与调仓日查看持仓和交易。在 **研究概览** 中可以打开已保存的实验或导入收益 CSV。

![最新实验工作台，展示累计收益、全期指标和持仓查询](assets/latest-zh.png)

<a id="verify"></a>
## 核验公开数据

在仓库根目录运行以下命令，只需 Python 标准库。

```bash
python -m research.report_check
```

核验程序检查日期、模型参数选择、逐日记录、汇总指标和配对差值，核对分组收益与筛选交易成本，并在临时目录中重新生成图表。该步骤不重新训练模型，也不重新抽取自助法样本。

<a id="methods"></a>
## 研究与开发入口

| 任务 | 文档与代码 |
|---|---|
| 查询持仓或导入收益 | [工作台指南](docs/DEMO.md) |
| 训练 VCformer-TPA 或拟合 PCA 岭回归 | [实验与复现命令](docs/RUNS.md) |
| 拟合全窗口、SVD 或 HOSVD 回归模型 | [滞后特征回归](docs/lag_ridge.md) |
| 模拟调仓受阻时的持仓和现金变化 | [交易限制与回放](docs/EXECUTION.md) |
| 检查模型输入与股票抽样 | [模型算法](docs/ALGORITHMS.md) · [抽样方案](docs/SAMPLING.md) |
| 重新绘图或运行测试 | [绘图源码](reports/20261223/render.py) · [测试](tests/) |

训练入口还支持 1、3、5 个交易日的预测周期。本页只展示 12 月实验。复权数据版本、回溯股票池、涨跌停和模拟成交条件都会影响结果解释。工作台不提交实盘订单。

[All Rights Reserved](LICENSE) · [@ilovemiku520](https://github.com/ilovemiku520)

<a id="usage-notice"></a>
## 使用声明与作者

<details>
<summary><strong>展开完整中英文使用与 AI 使用声明</strong></summary>

<!-- BEGIN RIGHTS NOTICE -->
## 版权与使用限制 / Copyright and use restrictions

**保留所有权利。未经著作权人事先书面许可，不得使用、运行、复制、修改或分发本项目受保护的原创内容，包括个人、学习、研究、非商业和商业用途，以及依法需要许可的 AI 使用。**

**All rights reserved. Prior written permission is required to use, run, copy, modify or distribute the project's protected original material, including personal, educational, research, non-commercial and commercial use, and AI use where permission is required by law.**

完整条款见 [LICENSE](LICENSE)。第三方内容仍适用其各自许可；此前已授予的许可、法定权利及 GitHub 平台条款项下权利不受影响。本文中的安装、运行及开发说明仅为技术说明，不构成使用授权。

See [LICENSE](LICENSE) for the full terms. Third-party licenses, previously granted permissions, statutory rights and rights under GitHub's Terms of Service remain unaffected. Setup, usage and development instructions are technical documentation, not permission to use the material.

书面授权 / Permission requests: [ilovemiku520@outlook.com](mailto:ilovemiku520@outlook.com)

关注初音未来谢谢喵，ilovemiku520  
Please follow Hatsune Miku, thank you, meow. ilovemiku520
<!-- END RIGHTS NOTICE -->

</details>

<p align="center">关注初音未来谢谢喵，ilovemiku520<br><sub>Please follow Hatsune Miku, thank you, meow. ilovemiku520</sub></p>
<p align="center"><a href="https://github.com/ilovemiku520/VCStockRank/issues">反馈问题</a> · <a href="https://github.com/ilovemiku520">@ilovemiku520</a></p>
