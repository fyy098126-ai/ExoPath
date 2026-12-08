# ExoPath 附录实验

本目录包含论文附录实验及其表格、图形生成脚本。脚本复用现有模型、数据
加载器、训练入口和 checkpoint 格式。

## 与论文对应关系

| 论文位置 | 实验内容 | 入口脚本 | 实验配置 |
|---|---|---|---|
| Table 10，Appendix C.1 | MSE 与 DBLoss 训练目标比较 | `training_objective_analysis.py` | ExoPath 架构和任务配置保持一致，仅切换 MSE/DBLoss |
| Fig. 8，Appendix C.2 | DBLoss 系数敏感性 | `dbloss_sensitivity.py` | ECL、Traffic、ETTh1；分别进行 `α_DB` 和 `β_DB` 单因素扫描 |
| Fig. 9，Appendix C.3 | 隐藏维度敏感性 | `dmodel_sensitivity_multidataset.py` | EPF-DE、EPF-BE、EPF-FR；`d_model={64,128,256,512,1024}` |
| Fig. 10，Appendix C.4 | 多模型 Lookback 长度比较 | `lookback_generalization_multimodel.py` | ECL、Traffic、ETTh1；`H=96`，`L={96,192,336,512,720}` |
| Table 11，Appendix D | 五随机种子稳定性及指标显著性 | `run_to_run_stability.py` | seed 2021–2025；分别统计 MSE 和 MAE |
| Fig. 11，Appendix E | 定性预测比较 | `appendix_visualization.py` | Traffic，MS，`L=96`，`H=96`；ExoPath、TimeXer、CrossLinear；两个测试案例 |

## 静态附录配置

数据集统计、目标变量、时间划分和预处理说明见论文附录 A。对应配置位于
`script_val/`、`data_provider/`、`experiments/model_analysis/common.py` 和
`appendix_common.py`。Table 8 和 Table 9 是论文配置表，不需要单独的绘图脚本。

## 运行命令

### Table 10：训练目标

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/training_objective_analysis.py \
  --datasets ECL Weather Traffic DE --objectives MSE DBLoss \
  --seed 2025 --train_missing
python experiments/appendix_analysis/training_objective_analysis.py --table_only
```

### Fig. 8：DBLoss 敏感性

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dbloss_sensitivity.py \
  --datasets ECL Traffic ETTh1 --parameters alpha beta \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dbloss_sensitivity.py --plot_only
```

### Fig. 9：隐藏维度敏感性

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py \
  --datasets DE BE FR --values 64 128 256 512 1024 \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py --plot_only
```

### Fig. 10：Lookback 长度

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/lookback_generalization_multimodel.py \
  --datasets ECL Traffic ETTh1 \
  --models ExoPath CrossLinear TimeXer DLinear XLinear \
  --values 96 192 336 512 720 --seed 2025 --train_missing
python experiments/appendix_analysis/lookback_generalization_multimodel.py --plot_only
```

ExoPath 使用 DBLoss，比较模型使用 MSE。预测长度固定为 `H=96`，仅改变历史
输入长度。

### Table 11：多随机种子稳定性

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/run_to_run_stability.py \
  --seeds 2021 2022 2023 2024 2025 --run_missing
python experiments/appendix_analysis/run_to_run_stability.py --plot_only
```

并行运行时，每个终端使用不同的 `--shard` 名称和互不重叠的数据集；全部完成
后再运行 `--merge_shards`。

### Fig. 11：定性预测

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/appendix_visualization.py \
  --retrain
python experiments/appendix_analysis/plot_appendix.py --type visualization
```

默认比较使用 Traffic、MS、`L=96`、`H=96` 以及论文中的三个模型。候选窗口
来自完整测试集，最终选择目标变化程度较低和较高的两个案例。

### 附录统一绘图入口

```bash
python experiments/appendix_analysis/plot_appendix.py --type all
```

`all` 会重新绘制已接入的缺失值、训练目标、DBLoss、Lookback、多随机种子和
定性可视化结果。Fig. 9 需要单独使用 `--type dmodel`。

## 共用文件

- `appendix_common.py`：定性可视化的数据集、模型、checkpoint 及输出工具；
- `sensitivity_protocol.py`：训练、评估、CSV 审计和绘图工具；
- `plot_appendix.py`：附录绘图分发器；
- `compute_multiseed_statistics.py`：独立的备用统计工具；
- `README.md`：本文件的英文版本。

## 输出与安全说明

结果写入 `results/appendix_analysis/`，checkpoint 写入其 `checkpoints/` 子目录，
图写入 `figures/appendix_analysis/`。验证集用于 checkpoint 选择，论文报告使用
测试集 MSE/MAE。`--plot_only` 只读取已有结果，不训练模型，也不创建实验数据。
