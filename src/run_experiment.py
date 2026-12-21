# -*- coding: utf-8 -*-
"""模式识别实验四：基于 SVM、随机森林、XGBoost 和贝叶斯分类器的信用卡欺诈检测"""
import json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix)
warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "DejaVu Sans"

RANDOM_STATE = 42
OUT = "/workspace/实验四"

# ---------- 1. 数据读取 ----------
df = pd.read_csv(f"{OUT}/creditcard.csv")
n_total = len(df)
n_fraud = int((df["Class"] == 1).sum())
n_norm = int((df["Class"] == 0).sum())
print(f"总样本: {n_total}, 正常: {n_norm}, 欺诈: {n_fraud}, "
      f"欺诈占比: {n_fraud / n_total * 100:.3f}%")

X = df.drop(columns=["Class"]).values
y = df["Class"].values

# ---------- 2. 数据预处理：标准化 + 分层划分 ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

spw = (y_train == 0).sum() / (y_train == 1).sum()  # XGBoost 类别权重

# ---------- 3. 四种分类器 ----------
models = {}

# 3.1 SVM（RBF 核，训练复杂度高，在训练集的分层子样本上训练）
sub_idx, _ = train_test_split(np.arange(len(y_train)), train_size=50000,
                              stratify=y_train, random_state=RANDOM_STATE)
svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
          cache_size=1000, random_state=RANDOM_STATE)
t0 = time.time()
svm.fit(X_train_s[sub_idx], y_train[sub_idx])
models["SVM"] = (svm, X_test_s, lambda m, Xt: m.decision_function(Xt))
print(f"SVM 训练完成 {time.time()-t0:.1f}s (训练子集 50000)")

# 3.2 随机森林
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                            n_jobs=-1, random_state=RANDOM_STATE)
t0 = time.time()
rf.fit(X_train_s, y_train)
models["Random Forest"] = (rf, X_test_s, lambda m, Xt: m.predict_proba(Xt)[:, 1])
print(f"RF 训练完成 {time.time()-t0:.1f}s")

# 3.3 XGBoost
xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                    scale_pos_weight=spw, tree_method="hist", n_jobs=-1,
                    eval_metric="auc", random_state=RANDOM_STATE)
t0 = time.time()
xgb.fit(X_train_s, y_train)
models["XGBoost"] = (xgb, X_test_s, lambda m, Xt: m.predict_proba(Xt)[:, 1])
print(f"XGBoost 训练完成 {time.time()-t0:.1f}s")

# 3.4 高斯贝叶斯
gnb = GaussianNB()
t0 = time.time()
gnb.fit(X_train_s, y_train)
models["GaussianNB"] = (gnb, X_test_s, lambda m, Xt: m.predict_proba(Xt)[:, 1])
print(f"GNB 训练完成 {time.time()-t0:.1f}s")

# ---------- 4. 评价指标 ----------
results, cms, roc_data = {}, {}, {}
for name, (m, Xt, score_fn) in models.items():
    t0 = time.time()
    y_pred = m.predict(Xt)
    y_score = score_fn(m, Xt)
    dt = time.time() - t0
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_score),
        "time_s": dt,
    }
    cms[name] = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_data[name] = (fpr, tpr)
    print(name, {k: round(v, 4) for k, v in results[name].items()})

with open(f"{OUT}/results.json", "w") as f:
    json.dump({"results": results, "confusion": {k: v.tolist() for k, v in cms.items()},
               "n_total": n_total, "n_fraud": n_fraud, "n_norm": n_norm,
               "n_train": len(y_train), "n_test": len(y_test),
               "fraud_test": int((y_test == 1).sum())}, f, indent=2)

# ---------- 5. 图 1：四个混淆矩阵 ----------
names = list(models.keys())
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, name in zip(axes.flat, names):
    cm = cms[name]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Normal", "Pred Fraud"])
    ax.set_yticklabels(["Normal", "Fraud"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(name)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_confusion.png", dpi=150)
plt.close()

# ---------- 6. 图 2：ROC 曲线对比 ----------
plt.figure(figsize=(8, 6))
colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
for c, name in zip(colors, names):
    fpr, tpr = roc_data[name]
    plt.plot(fpr, tpr, color=c, lw=2,
             label=f"{name} (AUC={results[name]['AUC']:.4f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves Comparison")
plt.legend(loc="lower right"); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_roc.png", dpi=150)
plt.close()

# ---------- 7. 图 3：特征重要性（RF 与 XGBoost）----------
feat_names = df.drop(columns=["Class"]).columns
for model, tag in [(rf, "rf"), (xgb, "xgb")]:
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:15]
    plt.figure(figsize=(8, 6))
    plt.barh([feat_names[i] for i in order][::-1], imp[order][::-1], color="#2b7bba")
    plt.xlabel("Feature Importance")
    plt.title(f"Top-15 Feature Importance ({'Random Forest' if tag=='rf' else 'XGBoost'})")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_importance_{tag}.png", dpi=150)
    plt.close()
    if tag == "rf":
        rf_top = {feat_names[i]: float(imp[i]) for i in order[:10]}
    else:
        xgb_top = {feat_names[i]: float(imp[i]) for i in order[:10]}

with open(f"{OUT}/results.json", "w") as f:
    json.dump({"results": results, "confusion": {k: v.tolist() for k, v in cms.items()},
               "n_total": n_total, "n_fraud": n_fraud, "n_norm": n_norm,
               "n_train": len(y_train), "n_test": len(y_test),
               "fraud_test": int((y_test == 1).sum()),
               "rf_top10": rf_top, "xgb_top10": xgb_top}, f, indent=2)
print("全部完成")
