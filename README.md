# 信用卡欺诈检测与不平衡分类对比

Kaggle 信用卡欺诈数据集上的四模型对比实验 · 模式识别课程实验

> Python 3.11 · scikit-learn · XGBoost · 极端不平衡分类

---

## 问题背景

数据集共 **284,807 条交易**，其中欺诈仅 **492 条（0.173%）**，属于极端不平衡。
在此场景下，把所有交易都判为正常的 Accuracy 也有 99.83%，但毫无业务价值——
**漏检一笔欺诈（FN）造成直接资金损失，误报（FP）只增加人工核查成本**，
因此评价核心是 Recall 与 AUC，而非 Accuracy。

## 方法

- **数据预处理**：7:3 分层划分保证类别比例一致；StandardScaler 仅在训练集 fit，测试集 transform，防止信息泄露。
- **类别不平衡处理**：SVM 与随机森林用 `class_weight='balanced'`，XGBoost 用 `scale_pos_weight=578.5`。
- **四个分类器**：RBF 核 SVM（5 万条分层子样本训练）、随机森林、XGBoost、高斯贝叶斯。
- **评估维度**：Accuracy / Precision / Recall / F1 / AUC + 混淆矩阵 + ROC 曲线 + 特征重要性。

## 结果

| 模型 | AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| **XGBoost** | **0.9592** | **0.7852** | 78.00% | 79.05% |
| 高斯贝叶斯 | 0.9552 | — | 6.04% | 80.41% |
| SVM | 0.9469 | — | — | 48.65% |
| 随机森林 | 0.9275 | — | 97.22% | 70.95% |

**结论**：XGBoost 综合最优（AUC 与 F1 最高，精确率与召回率最均衡），适合作为主模型；
随机森林精确率最高、误报仅 3 条，适合误报成本高的场景；
高斯贝叶斯训练极快、召回率高，适合做初筛基线。

**特征重要性**：XGBoost 中 V14 权重高达 0.538，是最强欺诈判别特征；随机森林中 V14 为 0.184，分布更分散。

---

## 快速开始

```bash
# 需先下载 Kaggle 信用卡欺诈数据集 creditcard.csv 放到 data/ 目录
pip install pandas numpy scikit-learn xgboost matplotlib

# 修改 src/run_experiment.py 中的 OUT 路径为 data/ 目录
python src/run_experiment.py
```

脚本会输出四模型指标到 `results.json`，并生成四张图：混淆矩阵、ROC 曲线对比、随机森林与 XGBoost 特征重要性 Top-15。

## 目录结构

```
├── src/
│   └── run_experiment.py          完整实验代码（四模型训练、评估、绘图）
└── docs/
    └── 实验报告-信用卡欺诈检测.docx   实验步骤、数据表、结果分析
```

## 技术栈

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib
