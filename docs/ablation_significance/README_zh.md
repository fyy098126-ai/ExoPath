# ExoPath 消融显著性结果公开文件

## 公开代码中的位置

将本目录整体放入公开 ExoPath 仓库的以下位置：

```text
response/final_matrix/results/ablation_public_release/
```

当前本地对应目录为：

```text
/home/mlc8/fy/ExoPath/response/final_matrix/results/ablation_public_release/
```

该目录是从 `results/ablation_summaries/` 整理出的独立发布副本，原目录不作
修改。

## 本次上传文件

| 文件 | 内容 |
|---|---|
| `decomposition_selected_paired_t.md` | 分解类变体的双侧配对 t 检验 |
| `residual_selected_paired_t.md` | 残差/路由类变体的双侧配对 t 检验 |
| `xlinear_selected_paired_t.md` | XLinear 类变体的双侧配对 t 检验 |
| `selected_paired_t_significance.csv` | 所有完整逐变体比较的原始 p 值、Holm q 值、t 值、差值、均值和标准差 |
| `significance_appendix_summary.md` | 论文附录使用的显著性汇总 |
| `README_zh.md`、`README_en.md` | 中英文发布说明 |

不上传消融主表、完整性/缺失任务记录、原始逐任务 CSV、训练日志、
checkpoint 或批量运行脚本。

## 统计协议

- 消融随机种子为 2024、2025、2026。
- 长期预测在每个 seed 内先平均 H=96、192、336、720，再以三个 seed 作为
  三个配对观测。
- EPF 直接使用 H=24。
- 每个数据集/模式内，Full 与每个变体进行双侧配对 t 检验，`df=2`。
- 差值定义为 `Full - Variant`。
- MSE 和 MAE 分别进行 Holm 多重比较校正，`Holm q < 0.05` 判定为显著。
- 不完整的三种子组合不进行检验，不补写 p 值。

## 汇总统计

当前公开结果包含 47 个完整比较：

| 类别 | 完整比较数 | Holm 后 MSE 显著 | Holm 后 MAE 显著 |
|---|---:|---:|---:|
| 分解 | 8 | 8/8 | 8/8 |
| 残差/路由 | 30 | 30/30 | 30/30 |
| XLinear | 9 | 9/9 | 9/9 |
| 合计 | 47 | 47/47 | 47/47 |

分解类 ECL-M、ETTh1-M 和 Traffic-M 的 EMA 变体没有完整三种子配对，
因此不写入显著性表，也不解释为“不显著”。
