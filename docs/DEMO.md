# 使用工作台 / Explore the dashboard

[简体中文](../README.md) · [English](../README.en.md) · [Experiment data](../reports/20261223/) · [Training commands](RUNS.md)

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```

Open [the local dashboard](http://127.0.0.1:8501). Switch languages in the sidebar. The published study loads from the local report folder without a GPU, a market account or a live feed.

![December results in the dashboard](../assets/latest-en.png)

## 最新实验

1. 在 **最新结果** 切换累计收益、月度收益和每日 IC。鼠标悬停可查看逐日数值。全期表现表始终覆盖整个测试区间。
2. 打开 **持仓与交易**，选择模型和调仓日期，查看目标持仓、换手、交易成本与现金比例。下载每日收益、排名 IC、持仓或交易 CSV。
3. **不确定性** 展示按日期配对的差值和区间。**数据与方法** 提供实验设置和汇总数据下载。
4. 在 **研究概览** 中选择真实实验、上传 CSV 或演示数据。演示曲线由固定种子生成，不代表真实实验收益。**开始研究** 需先安装[训练依赖](RUNS.md)。

最后一个可评价信号在 12 月 22 日，对应的收益在 12 月 23 日入账。调仓记录和排名 IC 使用信号日期，收益曲线使用收益实现日期。

## Latest results

- **Cumulative**, **Monthly** and **Daily IC** switch the chart. Hover for observations. The table on the right summarizes the entire period.
- **Holdings & trades** lets you select a model and a rebalance date, inspect weights, turnover, trading cost and cash, and download the model’s daily files.
- **Uncertainty** shows paired mean differences and interval endpoints. **Data & methods** contains settings and summary CSVs.
- **Overview** opens saved runs, uploaded returns or explicitly labeled synthetic demos. Its date filter changes the return summary and curve. Training and IC diagnostics retain the full run. **New experiment** requires the [training dependencies](RUNS.md).

The last labeled signal is dated 22 December and earns its return on 23 December. Positions and IC use the signal date. Returns use the realization date.

## CSV 导入 / Import returns

```csv
date,return
2026-01-05,0.010
2026-01-06,-0.005
```

示例仅用于演示文件格式。日期须唯一，收益使用已扣费的小数。The example illustrates the input format. Use unique dates and finite decimal returns after costs.

## 排错 / Troubleshooting

| Symptom | What to check |
|---|---|
| 最新结果无法加载 / Report unavailable | 保留完整的 `reports/20261223` 目录。Run `python -m research.report_check` from the repository root. |
| 没有显卡 / No CUDA device | 界面不依赖 GPU。Use CPU training or install a compatible PyTorch build for CUDA. |
| 找不到训练记录 / Missing run | 检查周期和实验目录。Check the active horizon and the run’s completion status. |
| 端口占用 / Port busy | 运行 `python -m streamlit run app.py --server.port 8502` and open the printed address. |
