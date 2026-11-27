# Lipophilicity 项目最终结果摘要

本文件由 `src/finalize.py` 根据已有结果生成，不重新训练模型，也不重新评估测试集。

## 数据

- 原始数据：4200 行；
- 清洗后：3778 行；
- 训练集：2644 行；
- 验证集：567 行；
- 测试集：567 行。

## 最终模型

- 模型名称：`hgb_hybrid_default`；
- 模型系列：`hist_gradient_boosting`；
- 特征视角：`morgan_wl_desc`；
- 合并特征维度：4121；
- 模型 SHA256：`fcf44cd5430fc28a57e78d0a74aa3e4ee2defc58703931df699732be30d71b80`。

## 指标

| 数据集 | RMSE | MAE | R² |
|---|---:|---:|---:|
| 验证集 | 0.771400 | 0.593371 | 0.575802 |
| 测试集 | 0.758087 | 0.562464 | 0.615032 |

## 对照

- 阶段三 baseline 验证 RMSE：0.795215；
- 阶段四改进模型验证 RMSE：0.771400；
- 相对 baseline 降低：2.99%；

## 数据与评估纪律

- 测试集在阶段三、四中未读取；
- 最终测试评估只进行一次；
- 测试结果没有用于回头调参；
- 原始数据、清洗数据和测试集哈希均已记录；
- 模型由训练集拟合，未使用验证或测试标签更新参数。

## 主要证据

- `outputs/phase5/test_report.md`
- `outputs/qa/phase5_audit.md`
- `models/model_manifest.json`
- `outputs/final/file_hashes.json`
