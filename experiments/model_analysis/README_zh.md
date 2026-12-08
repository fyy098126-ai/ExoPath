# ExoPath 正文模型分析

本目录包含论文第 4.4 节的模型分析实验。脚本复用现有模型、数据加载器、
训练入口和 checkpoint 格式，不修改 ExoPath 的预测实现。

## 与论文对应关系

| 论文位置 | 分析内容 | 入口脚本 | 实验配置 |
|---|---|---|---|
| Fig. 3，§4.4.1 | EC-EMA 在外生变化下的自适应分解 | `ec_ema_response.py` | EPF-DE，MS，`L=168`，`H=24`，seed 2025，五个等频分位组 |
| Fig. 4，§4.4.2 | 自适应外生变量到目标变量的路由贡献 | `context_routing.py` | Weather，MS，`L=96`，`H=96`，20 个测试窗口，seed 2025 |
| Fig. 5 和 Table 7，§4.4.3 | LVR 路由秩敏感性与复杂度 | `rank_sensitivity.py` | ECL、Traffic，MS，`H=96`，秩 `{1, 4, 8, 16, 32, 64, 128}`，seed 2025 |
| Fig. 7，§4.4.5 | 准确率、延迟和显存效率 | `efficiency.py` | ECL，MS，`H=96`，FP32，20 次预热和 100 次计时训练步 |

正文的外生变量缺失实验由 `missing_value.py` 实现，对应 Fig. 6。

## 共用文件

- `common.py`：数据集和模型配置、checkpoint 查找、数据与评估工具、随机种子策略；
- `plot_all.py`：读取已保存的 CSV/NPY 并重新绘制正文模型分析图，不训练模型；
- `inspect_model.py`：源码、模块、维度和 checkpoint 的只读审计；
- `__init__.py`：Python 包标识文件。

## 运行命令

检查源码和可用 checkpoint：

```bash
python experiments/model_analysis/inspect_model.py
```

EC-EMA 分析（论文 Fig. 3）：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/ec_ema_response.py \
  --dataset DE --pred_len 24 --seed 2025
```

路由贡献分析（论文 Fig. 4）：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/context_routing.py \
  --dataset Weather --pred_len 96 --seed 2025 --num_windows 20
```

历史外生变量缺失分析（论文 Fig. 6）：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/missing_value.py
python experiments/appendix_analysis/plot_appendix.py --type missing_value
```

路由秩分析（论文 Fig. 5 和 Table 7）：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/rank_sensitivity.py \
  --datasets ECL Traffic --pred_len 96 --seed 2025 \
  --ranks 1 4 8 16 32 64 128
```

效率分析（论文 Fig. 7）：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/efficiency.py \
  --dataset ECL --pred_len 96 --seed 2025 \
  --models ExoPath TimeXer CrossLinear iTransformer DLinear PatchTST TiDE TimeMixer TQNet XLinear \
  --warmup_iters 20 --benchmark_iters 100 --require_all
```

重新绘制已保存的正文分析图：

```bash
python experiments/model_analysis/plot_all.py
```
