# VCStockRank

[![Tests](https://github.com/ilovemiku520/VCStockRank/actions/workflows/tests.yml/badge.svg)](https://github.com/ilovemiku520/VCStockRank/actions/workflows/tests.yml)  [![Python 3.11 and 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-2764b3)](docs/RUNS.md)  [![License](https://img.shields.io/badge/License-All%20rights%20reserved-50677b)](LICENSE)

**English** · [简体中文](README.md)　|　[Daily data](reports/20261223/) · [Open the dashboard](#quick-start) · [Train a model](docs/RUNS.md) · [Verify results](#verify)

An A-share ranking workbench for tracing model scores through portfolio selection, transaction costs and realized returns. Inspect the included study offline or run a new experiment with your own settings.

> [All rights reserved](LICENSE). Prior written permission is required to use the project’s protected original material.

<a id="results"></a>
## 225 stocks over 61 trading sessions

**22 September – 23 December 2026** · One-session forecasts · Ten target holdings · Simulated close-to-close returns

[![Four cumulative return paths after costs and a gross equal-weight reference](reports/20261223/returns.svg)](reports/20261223/)

**Rank-one SVD lost the least among the four models.** Its net return was −12.55%, and its drawdown reached 25.64%. The gross equal-weight reference lost 16.02% with a 23.16% drawdown. The four strategies include transaction costs and slippage. The reference excludes both.

| Model and daily data | Net return | Max drawdown | Mean rank IC |
|:--|--:|--:|--:|
| [Rank-one matrix SVD](reports/20261223/svd/) | −12.55% | 25.64% | 0.0773 |
| [Three-axis HOSVD](reports/20261223/hosvd/) | −27.12% | 36.72% | 0.0639 |
| [PCA ridge](reports/20261223/pca/) | −32.08% | 41.65% | 0.0296 |
| [Full-window ridge](reports/20261223/full/) | −32.21% | 38.84% | −0.0039 |

[Read the analysis](reports/20261223/) · [Monthly returns](reports/20261223/monthly.svg) · [Paired intervals](reports/20261223/intervals.svg) · [Downloadable metrics](reports/20261223/metrics.csv)

Rank IC measures how closely each day’s ordering aligned with the next session’s realized ranking. HOSVD improved this measure relative to full-window ridge. All three paired intervals for daily net-return differences included zero. One retrospective period on a fixed roster leaves future performance uncertain.

<a id="quick-start"></a>
## Explore the study locally

Python 3.11 or 3.12. Viewing the bundled data needs no GPU, PyTorch, market account or fresh data download.

```bash
git clone https://github.com/ilovemiku520/VCStockRank.git
cd VCStockRank
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```

Open [localhost on port 8501](http://127.0.0.1:8501) and select **English** in the sidebar. Use **Latest results** to inspect daily values, change the chart and check holdings by model and date. **Overview** accepts a returns CSV or a saved experiment.

![The dashboard showing monthly returns, risk metrics and the rebalance selector](assets/latest-en.png)

<a id="verify"></a>
## Check the published data

Run the verifier from the repository root with the Python standard library.

```bash
python -m research.report_check
```

The check validates dates, model selections, daily series, rounded metrics and paired estimates. It rebuilds all three charts in a temporary directory. It does not retrain the models or resample the bootstrap paths.

<a id="methods"></a>
## Work with the code

| Goal | Start here |
|---|---|
| Inspect a model’s holdings or import returns | [Dashboard guide](docs/DEMO.md) |
| Train VCformer-TPA or fit a PCA ridge model | [Run and verify an experiment](docs/RUNS.md) |
| Fit full-window, SVD or HOSVD coefficients | [Lag regression](docs/lag_ridge.md) |
| Simulate a blocked rebalance | [Trading rules and replay](docs/EXECUTION.md) |
| Inspect feature inputs and sampling | [Algorithms](docs/ALGORITHMS.md) · [Stock selection](docs/SAMPLING.md) |
| Rebuild figures or run tests | [Figure source](reports/20261223/render.py) · [Tests](tests/) |

The default training workflow also supports one-, three- and five-session horizons. This page reports only the December study. Adjusted price vintages, retrospective membership, price limits and simulated fills constrain interpretation. No live orders are submitted.

[All Rights Reserved](LICENSE) · [@ilovemiku520](https://github.com/ilovemiku520)

<a id="usage-notice"></a>
## Usage and author

<details>
<summary><strong>Complete usage and AI-use notice / 完整中英文声明</strong></summary>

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
<p align="center"><a href="https://github.com/ilovemiku520/VCStockRank/issues">Report an issue</a> · <a href="https://github.com/ilovemiku520">@ilovemiku520</a></p>
