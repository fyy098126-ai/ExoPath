# ExoPath 正文模型分析

本目录包含当前论文第 4.4 节的可复现机制分析。脚本复用仓库现有模型、
数据加载器、训练器和 checkpoint 格式，不修改 ExoPath 的预测实现。

## 与当前论文的对应关系

| 论文项目 | 分析内容 | 入口脚本 | 代码备注 |
|---|---|---|---|
| Figure 3，§4.4.1 | 外生变化下的 EC-EMA 自适应分解 | `experiments/appendix_analysis/ec_ema_response.py` | EPF-DE、MS、`L=168`、`H=24`、seed=2025；完整测试集，五个等频 `nu` 分位组。 |
| Table 8，§4.4.1 | EPF-DE 各分位组预测 MSE/MAE | `experiments/appendix_analysis/ec_ema_existing_evidence.py`、`experiments/appendix_analysis/aggregate_quantile_mse.py` | 复用 Figure 3 窗口追加最终预测误差；只推理，不重训。 |
| Figure 4，§4.4.2 | 自适应外生变量到目标变量的路由贡献 | `context_routing.py` | Weather-MS，`L=96`、`H=96`、seed=2025；在完整测试集按来源分解目标侧 LVR logit，图中显示 20 个等间隔窗口。 |
| Figure 5，§4.4.3 | LVR 路由秩敏感性 | `rank_sensitivity.py` | ECL、Traffic，MS，`H=96`、seed=2025；评估秩 `{1,4,8,16,32,64,128}`，记录验证/测试误差和参数量。 |
| Table 9，§4.4.3 | 路由复杂度 | `rank_sensitivity.py` 与模型元数据 | 使用同一秩审计；Table 9 才是复杂度表。旧 README 写成 Table 7 是错误的，正文 Table 7 是路由/分支消融。 |
| Figure 6，§4.4.4 | 历史外生变量缺失 | `missing_value.py` | ECL-MS，`L=96`、`H=96`、seed=2025；仅测试时以 0 或高斯值替换 0%、10%、30%、50% 的历史外生通道，不重训。 |
| Figure 7，§4.4.5 | 准确率、延迟和显存效率 | `efficiency.py` | ECL-MS，`H=96`、seed=2025；FP32、batch=8、20 次预热、100 次计时。已有核验 checkpoint 优先复用，仅明确指定的 rerun 才训练。 |

正文 Table 5--7 的结构消融由 `response/final_matrix/` 管理；本目录的机制分析
脚本不会重新启动这些消融训练。

## 每个代码入口的实际备注

| 文件 | 实际用途与行为 |
|---|---|
| `__init__.py` | 将目录标记为 Python 包；不运行实验、不产生结果。 |
| `common.py` | 提供数据集/模型参数、checkpoint 查找和加载、数据准备、评估、seed 策略、参数计数及源代码清单工具；其他分析脚本都复用它。 |
| `inspect_model.py` | 只读核验实际 `models.ExoPath.Model` 的模块树、EC-EMA/EBG/LVR 路径、维度、源文件 hash 和 checkpoint；写入 `results/model_analysis/protected_source_manifest_seed2025.json` 与 `README_analysis.md`，不训练。 |
| `archive_seed2025_checkpoints.py` | 进程外保护工具：把有完整来源记录的 Full、seed=2025 checkpoint 复制到 `results/model_analysis/retained_checkpoints/`，验证 CPU 加载和 hash 并写清单；不删除、不修改、不训练。 |
| `context_routing.py` | Figure 4 分析。在 `eval()`/无梯度模式复现无偏置 LVR，按历史外生来源分解目标 logit，同时检查重建误差；输出 `fig4_routing_*.csv/.npy` 和审计 CSV。 |
| `rank_sensitivity.py` | Figure 5/Table 9 秩扫描。评估 ECL/Traffic 完整秩网格，可安全续跑已完成行，记录误差、参数量和运行元数据，并通过 `plot_all.py` 生成 Figure 5。缺 checkpoint 时只有启用训练选项才会训练。 |
| `missing_value.py` | Figure 6 测试时压力实验。只扰动 ECL-MS 历史外生通道，在四个比例下评估零值/高斯替换，写入 `missing_history_ecl_ms96_seed2025.csv`；不执行优化器更新。 |
| `efficiency.py` | Figure 7 基准。先评估准确率，再按固定 batch/预热/计时协议测 FP32 延迟和峰值显存；保留旧核验 checkpoint，写入 partial/final 审计 CSV。 |
| `plot_all.py` | 在 `results/model_analysis/` 中存在相应 CSV/NPY 时，只读生成 Figure 3--5、7。R1-12 正式 Figure 3 输入位于 `response/r1-12/results/`；该绘图器不构造或训练模型。 |

## 运行命令

### 核验实现并保护来源

```bash
python experiments/model_analysis/inspect_model.py
python experiments/model_analysis/archive_seed2025_checkpoints.py
```

### Figure 4：路由贡献

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/context_routing.py \
  --dataset Weather --pred_len 96 --seed 2025 --num_windows 20 \
  --no_train_if_missing
```

### Figure 5/Table 9：路由秩

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/rank_sensitivity.py \
  --datasets ECL Traffic --pred_len 96 --seed 2025 \
  --ranks 1 4 8 16 32 64 128 --no_train_if_missing
```

### Figure 6：历史外生变量缺失

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/missing_value.py
python experiments/appendix_analysis/plot_appendix.py --type missing_value
```

### Figure 7：效率

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/efficiency.py \
  --models ExoPath TimeXer CrossLinear iTransformer DLinear PatchTST TiDE TimeMixer XLinear
```

### 附录 C.5/C.6 入口

Table 13 和 Table 14 的命令不在正文目录重复维护；请使用
`experiments/appendix_analysis/README.md` 或 `README_zh.md`，那里是附录入口路径
及 response 输出位置的唯一说明。

### 重绘已有模型分析图

```bash
python experiments/model_analysis/plot_all.py --allow_missing
```


