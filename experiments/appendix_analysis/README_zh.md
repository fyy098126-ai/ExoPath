# ExoPath 附录实验

本目录包含论文附录分析及其表格、图形生成工具。脚本复用仓库现有模型、
数据加载器、训练入口和 checkpoint 格式，不修改预测模型实现。

## 与当前论文的对应关系

以下编号以当前论文为准，已修正旧版 README 中的表图编号。

| 论文项目 | 报告内容 | 代码文件 | 代码备注 |
|---|---|---|---|
| Table 11，附录 C.1 | ExoPath 使用标准 MSE 与 DBLoss 的训练目标比较 | `training_objective_analysis.py` | 每个数据集/预测长度内固定模型和任务字段，仅切换训练目标；按验证集 MSE 选权重，输出测试 MSE/MAE 与审计表。 |
| Table 12，附录 C.1 | MSE/DBLoss 跨模型比较 | 已完成的 benchmark/objective CSV，由论文汇总 | `training_objective_analysis.py` 提供受控的 ExoPath 行，不会伪造其他模型行。 |
| Figure 8，附录 C.2 | DBLoss 系数敏感性 | `dbloss_sensitivity.py` | ECL、Traffic、ETTh1，seed 2025；一次只改变一个系数，另一个保持不变。 |
| Figure 9，附录 C.3 | 隐藏维度敏感性 | `dmodel_sensitivity_multidataset.py` | EPF-DE、EPF-BE、EPF-FR，seed 2025；测试 `d_model={64,128,256,512,1024}`。 |
| Figure 10，附录 C.4 | 多模型 Lookback 长度比较 | `lookback_generalization_multimodel.py` | ECL、Traffic、ETTh1，`H=96`；只改变 `L={96,192,336,512,720}`。ExoPath 使用 DBLoss，比较模型遵循其记录的训练目标。 |
| Table 13，附录 C.5 | 学习得到的 `a`、`gamma` 与 Q1--Q5 预测 MSE | `experiments/appendix_analysis/ec_ema_response.py`、`experiments/appendix_analysis/ec_ema_existing_evidence.py`、`experiments/appendix_analysis/aggregate_quantile_mse.py` | 从已核验的 Full checkpoint 做后验推理，报告 EPF-DE 的实际 EC-EMA 参数和分位组误差，不是新的消融训练。 |
| Table 14，附录 C.6 | 趋势–残差分支级预测对齐 | `experiments/appendix_analysis/branch_alignment_all_horizons.py`（最终筛选入口）、`experiments/appendix_analysis/branch_alignment_cases.py`（数值核心） | 只读取 Full+DBLoss、seed=2025 checkpoint。论文最终案例为 Traffic `H=720`、ETTh2 `H=96`、ECL `H=720`；不是 4.3 结构消融。 |
| Table 15，附录 D.2 | 路由变体的特征级定义 | `models/ExoPath.py`、`models/ExoPathAblation.py` 及 response 消融文件 | 静态定义表；不需要在本目录启动训练。 |
| Table 16，附录 D.3 | 参数量与架构控制 | 模型元数据及已完成 benchmark 审计 CSV | 根据已记录配置汇总的静态表，不是新的敏感性扫描。 |
| 附录 D.4 | 显著性检验协议 | seed-level 审计及论文统计脚本 | 论文中固定检验协议；仅在重复次数和配置完全匹配时计算跨模型检验。 |
| Table 17，附录 E | 五随机种子 ExoPath/XLinear 比较与 Welch 检验 | `run_to_run_stability.py` 加已完成比较/统计 CSV | 主结果稳定性使用 seed 2021--2025。长期预测先在每个 seed 内平均四个预测长度，再在 seed 间计算统计量。 |
| Figure 11，附录 F | 定性预测比较 | `appendix_visualization.py`、`plot_appendix.py` | Weather-MS，`L=96`、`H=96`；在完整测试集候选中选择两个案例，比较 ExoPath、TimeXer、CrossLinear。 |


## 每个代码入口的实际备注

| 文件 | 实际用途与行为 |
|---|---|
| `appendix_common.py` | 提供 Figure 6/11 共用的路径、seed=2025 参数构造、Weather-MS 配置、checkpoint 查找和 train-or-load；是库模块，不直接生成论文结果。 |
| `sensitivity_protocol.py` | 提供敏感性实验共用的训练/评估、验证集选权重、可恢复审计行合并、绘图样式和 PDF/PNG 导出；不定义模型变体。 |
| `training_objective_analysis.py` | seed=2025 的受控 MSE/DBLoss 实验：ECL、Traffic、ETTh2 的 `H=96,192,336,720`，EPF-DE 的 `H=24,48,96,168`。`--train_missing` 才允许训练，`--table_only` 只读已有 CSV；输出在 `results/appendix_analysis/`。 |
| `dbloss_sensitivity.py` | ECL、Traffic、ETTh1 的 DBLoss `alpha`/`beta` 扫描。`--plot_only` 只读 CSV；不加 `--train_missing` 时不会把缺失行当成结果。 |
| `dmodel_sensitivity_multidataset.py` | EPF-DE/BE/FR 的 ExoPath 宽度扫描，seed=2025；记录验证/测试指标和参数量，`--train_missing` 与 `--plot_only` 分离训练和绘图。 |
| `lookback_generalization_multimodel.py` | 在 ECL、Traffic、ETTh1、`H=96` 下只改变历史长度，比较 ExoPath 与指定基线；保留各模型配置并写原始/汇总 CSV，`--plot_only` 不训练。 |
| `run_to_run_stability.py` | 驱动 `script_val/exogenous_forecast/**/*_MS_*.sh`，覆盖 seed 2021--2025；可恢复已完成的 script/seed 任务，输出 seed 行、均值/样本标准差、MSE/MAE 表及可选图，是 Table 17 的稳定性审计入口，不是三种子消融入口。 |
| `compute_multiseed_statistics.py` | 只读统计工具：对已完成的 seed-level CSV 计算均值、样本 SD 和双侧 t 置信区间；不训练，也不伪造跨模型 p 值。 |
| `appendix_visualization.py` | 恢复或训练固定的 Weather-MS 可视化 checkpoint，核对各模型测试窗口一致性，给完整测试集候选排序，并导出可审计候选和两个展示案例。 |
| `plot_appendix.py` | 绘图/表格分发器。`--type missing_value/objective/dbloss/dmodel/lookback/stability/visualization/visualization_candidates/all` 读取已有产物并生成附录 PDF/PNG 和派生表；是否训练由被调用的训练脚本决定。 |
| `ec_ema_response.py` | 附录 C.5/Table 13 入口：在完整 EPF-DE 测试集重放目标侧 EC-EMA，记录学习到的 `a`、`gamma`、逐窗口 `nu/alpha` 和五个等频 Q1--Q5 分组；只做推理。 |
| `ec_ema_existing_evidence.py` | 附录 C.5 证据补充：读取保留的 Figure 3 窗口，给同一批窗口追加最终组合预测 MSE/MAE，不重标分组、不补造缺失窗口。 |
| `ec_ema_mechanism.py` | 指定数据集/预测长度/checkpoint 的 EC-EMA 后验机制核验；只读取 checkpoint，不执行优化器更新。 |
| `extract_seed2025_ec_ema_parameters.py` | CPU 来源提取器：从保留清单中的 seed=2025 Full-MS checkpoint 提取跨数据集 `a/gamma` 表。 |
| `aggregate_quantile_mse.py` | 汇总 C.5 各数据集 Q1--Q5 CSV 为长表和宽表，只聚合实际存在的记录。 |
| `branch_diagnostics.py` | 附录 C.6 共用数值模块：RevIN/EC-EMA 参考重建、分支形状统一和交叉误差；不训练。 |
| `branch_alignment_cases.py` | C.6 完整测试集评估器：提取融合前趋势/残差输出，核验逆 RevIN 重建，计算 2×2 交叉误差及 T0/零残差基线，并保存逐窗口结果。 |
| `branch_alignment_all_horizons.py` | C.6 权威多预测长度清单/筛选器：递归核验 Full+DBLoss/MS/seed=2025 checkpoint，按权重 hash 去重，按每个 checkpoint 自己的 `L/H` 评估并写通过/排除清单。 |

## 主要命令

以下命令均从仓库根目录执行。已有 checkpoint/CSV 时应使用只读选项，避免
误启动训练。

### Table 11：训练目标控制

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/training_objective_analysis.py \
  --datasets ECL Traffic ETTh2 DE --objectives MSE DBLoss \
  --seed 2025 --train_missing
python experiments/appendix_analysis/training_objective_analysis.py --table_only
```

### Figure 8：DBLoss 敏感性

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dbloss_sensitivity.py \
  --datasets ECL Traffic ETTh1 --parameters alpha beta \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dbloss_sensitivity.py --plot_only
```

### Figure 9：隐藏维度

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py \
  --datasets DE BE FR --values 64 128 256 512 1024 \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py --plot_only
```

### Figure 10：Lookback 长度

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/lookback_generalization_multimodel.py \
  --datasets ECL Traffic ETTh1 \
  --models ExoPath CrossLinear TimeXer DLinear XLinear \
  --values 96 192 336 512 720 --seed 2025 --train_missing
python experiments/appendix_analysis/lookback_generalization_multimodel.py --plot_only
```

### Table 17：五种子稳定性审计

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/run_to_run_stability.py \
  --seeds 2021 2022 2023 2024 2025 --run_missing
python experiments/appendix_analysis/run_to_run_stability.py --plot_only
```

并行时为每个终端使用不同的 `--shard` 和互不重叠的数据集/预测长度；所有
worker 完成后再使用 `--merge_shards`。

### Figure 11：定性预测

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/appendix_visualization.py \
  --retrain
python experiments/appendix_analysis/plot_appendix.py --type visualization
```

### 重建已有附录产物

```bash
python experiments/appendix_analysis/plot_appendix.py --type all
```

### Table 13：附录 C.5 EC-EMA 证据

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/ec_ema_response.py \
  --dataset DE --pred_len 24 --seed 2025
python experiments/appendix_analysis/ec_ema_existing_evidence.py --device cuda:0
python experiments/appendix_analysis/extract_seed2025_ec_ema_parameters.py
python experiments/appendix_analysis/aggregate_quantile_mse.py
```

### Table 14：附录 C.6 分支对齐

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/branch_alignment_all_horizons.py
```


