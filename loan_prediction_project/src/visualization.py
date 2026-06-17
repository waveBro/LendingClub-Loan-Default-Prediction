"""
visualization.py — Tất cả hàm vẽ biểu đồ của project

Tổng hợp từ cả 2 notebook:
  DEMO2: EDA thủ công từng feature (distribution, boxplot, countplot theo loan_status)
  new_notebook: Vẽ so sánh accuracy/recall theo threshold, confusion matrix đẹp

Sections:
  1. EDA (Exploratory Data Analysis)
  2. Feature Importance
  3. Threshold Analysis
  4. Model Comparison
  5. Confusion Matrix
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve
)

# Style mặc định
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})
PALETTE = "viridis"


# ══════════════════════════════════════════════════════════════════════════════
# 1. EDA — KHÁM PHÁ DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════════════

def plot_target_distribution(df: pd.DataFrame, target_col: str = "loan_status") -> None:
    """
    DEMO2: Phân phối loan_status — countplot.
    Hiển thị tỷ lệ mất cân bằng giữa Fully Paid và Charged Off.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Count
    sns.countplot(x=target_col, data=df, palette=PALETTE, ax=axes[0])
    axes[0].set_title("Phân phối Loan Status")
    axes[0].set_ylabel("Số lượng")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height()):,}", 
                         (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=10)

    # Pie
    counts = df[target_col].value_counts()
    axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
                colors=sns.color_palette(PALETTE, len(counts)), startangle=90)
    axes[1].set_title("Tỷ lệ Loan Status")

    plt.suptitle("Phân tích Loan Status (Target)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../data/eda_target_distribution.png", bbox_inches="tight")
    plt.show()


def plot_missing_heatmap(df: pd.DataFrame) -> None:
    """
    DEMO2: % Missing value của từng cột — barplot.
    """
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]

    if missing_pct.empty:
        print("[plot_missing_heatmap] Không có missing value trong data!")
        return

    plt.figure(figsize=(max(12, len(missing_pct) * 0.4), 5), dpi=150)
    sns.barplot(x=missing_pct.index, y=missing_pct.values, palette=PALETTE)
    plt.xticks(rotation=90, fontsize=8)
    plt.ylabel("% Missing")
    plt.title("% Missing Value theo Feature")
    plt.axhline(y=50, color="red", linestyle="--", label="Ngưỡng 50%")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../data/eda_missing_values.png", bbox_inches="tight")
    plt.show()


def plot_numeric_feature(df: pd.DataFrame, col: str, target_col: str = "loan_status") -> None:
    """
    DEMO2: Phân tích một numeric feature:
      - Distribution plot toàn bộ
      - Boxplot chia theo loan_status
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Histplot
    sns.histplot(data=df, x=col, bins=60, kde=True, ax=axes[0], palette=PALETTE)
    axes[0].set_title(f"Phân phối {col}")

    # Boxplot theo target
    if target_col in df.columns:
        sns.boxplot(data=df, x=target_col, y=col, palette=PALETTE, ax=axes[1])
        axes[1].set_title(f"{col} theo Loan Status")

    plt.suptitle(f"Phân tích Feature: {col}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_categorical_feature(df: pd.DataFrame, col: str, target_col: str = "loan_status") -> None:
    """
    DEMO2: Phân tích categorical feature — countplot + tỷ lệ Charged Off theo category.
    """
    if col not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 4))

    # Countplot
    order = df[col].value_counts().index[:20]  # top 20
    sns.countplot(data=df, x=col, hue=target_col, palette=PALETTE,
                  order=order, ax=axes[0])
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha="right", fontsize=8)
    axes[0].set_title(f"Countplot: {col}")

    # Tỷ lệ Charged Off
    if df[target_col].dtype == object:
        charged = df[df[target_col] == "Charged Off"].groupby(col)[target_col].count()
        paid = df[df[target_col] == "Fully Paid"].groupby(col)[target_col].count()
    else:
        charged = df[df[target_col] == 0].groupby(col)[target_col].count()
        paid = df[df[target_col] == 1].groupby(col)[target_col].count()

    pct = (charged / (charged + paid) * 100).sort_values(ascending=False)
    pct.plot(kind="bar", ax=axes[1], colormap=PALETTE)
    axes[1].set_title(f"% Charged Off theo {col}")
    axes[1].set_ylabel("%")
    axes[1].tick_params(axis="x", rotation=45)

    plt.suptitle(f"Phân tích Feature Categorical: {col}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_correlation_with_target(df: pd.DataFrame, target_col: str = "loan_status") -> None:
    """
    DEMO2: Tương quan tuyệt đối của các numeric feature với target.
    """
    num_df = df.select_dtypes(include=["number"])
    if target_col not in num_df.columns:
        print("[Warning] Target không phải numeric — bỏ qua plot.")
        return

    corr = num_df.corr()[target_col].drop(target_col).abs().sort_values(ascending=True)

    plt.figure(figsize=(8, max(5, len(corr) * 0.3)), dpi=120)
    corr.plot(kind="barh", colormap=PALETTE)
    plt.xlabel("Tương quan tuyệt đối với Loan Status")
    plt.title("Feature Correlation với Loan Status")
    plt.tight_layout()
    plt.savefig("../data/eda_correlation.png", bbox_inches="tight")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(model, feature_names: list, top_n: int = 30,
                             model_name: str = "Model") -> None:
    """
    new_notebook: Vẽ top N feature importance từ một model (RF/LGBM/CatBoost).
    """
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, max(5, top_n * 0.3)))
    sns.barplot(data=importance_df, x="importance", y="feature", palette=PALETTE)
    plt.title(f"Top {top_n} Feature Importance — {model_name}")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"../data/feature_importance_{model_name.lower().replace(' ', '_')}.png",
                bbox_inches="tight")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 3. THRESHOLD ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def plot_threshold_analysis(y_pred_proba, y_test,
                             threshold_range=(0.1, 0.9, 0.01),
                             model_name: str = "Model") -> None:
    """
    new_notebook: Vẽ Accuracy và Recall (lớp 1) theo từng ngưỡng phân loại.
    Đường giao giữa 2 metric giúp xác định điểm cân bằng tốt nhất.
    """
    from sklearn.metrics import accuracy_score, recall_score

    thresholds = np.arange(*threshold_range)
    accuracies, recalls_1, recalls_0 = [], [], []

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        accuracies.append(accuracy_score(y_test, y_pred))
        recalls_1.append(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        recalls_0.append(recall_score(y_test, y_pred, pos_label=0, zero_division=0))

    # Tìm điểm giao Accuracy & Recall lớp 1
    diff = np.array(accuracies) - np.array(recalls_1)
    intersections = np.where(np.diff(np.sign(diff)))[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Accuracy vs Recall
    axes[0].plot(thresholds, accuracies, "b-", linewidth=2, label="Accuracy")
    axes[0].plot(thresholds, recalls_1, "g-", linewidth=2, label="Recall (Fully Paid)")
    axes[0].plot(thresholds, recalls_0, "r--", linewidth=1.5, label="Recall (Charged Off)")
    for idx in intersections:
        axes[0].axvline(x=thresholds[idx], color="purple", linestyle=":", alpha=0.7)
    axes[0].axhline(y=0.7, color="orange", linestyle="--", alpha=0.7, label="Recall ≥ 0.7")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Accuracy & Recall vs Threshold\n{model_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: G-Mean (Geometric mean of both recalls)
    g_means = np.sqrt(np.array(recalls_0) * np.array(recalls_1))
    best_idx = np.argmax(g_means)
    axes[1].plot(thresholds, g_means, "m-", linewidth=2, label="G-Mean")
    axes[1].axvline(x=thresholds[best_idx], color="red", linestyle="--",
                    label=f"Best G-Mean = {thresholds[best_idx]:.2f}")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("G-Mean")
    axes[1].set_title(f"G-Mean vs Threshold\n{model_name}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"Threshold Analysis — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"../data/threshold_{model_name.lower().replace(' ', '_')}.png",
                bbox_inches="tight")
    plt.show()
    print(f"[{model_name}] Best G-Mean threshold: {thresholds[best_idx]:.2f}")


def plot_cost_vs_threshold(y_pred_proba, y_test,
                            threshold_range=(0.0, 1.01, 0.01),
                            cost_fn: float = 1.0, cost_fp: float = 7.55,
                            model_name: str = "Model") -> float:
    """
    DEMO2: Vẽ tổng chi phí theo từng ngưỡng và đánh dấu ngưỡng chi phí thấp nhất.
    """
    from sklearn.metrics import confusion_matrix

    thresholds = np.arange(*threshold_range)
    costs = []

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        try:
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            costs.append(fn * cost_fn + fp * cost_fp)
        except ValueError:
            costs.append(np.nan)

    costs = np.array(costs)
    optimal_idx = np.nanargmin(costs)

    plt.figure(figsize=(10, 4))
    plt.plot(thresholds, costs, "b-", linewidth=2)
    plt.axvline(x=thresholds[optimal_idx], color="red", linestyle="--",
                label=f"Min Cost Threshold = {thresholds[optimal_idx]:.2f}")
    plt.scatter([thresholds[optimal_idx]], [costs[optimal_idx]],
                color="red", zorder=5, s=80)
    plt.xlabel("Threshold")
    plt.ylabel("Tổng Chi Phí (FN×1 + FP×7.55)")
    plt.title(f"Chi Phí theo Ngưỡng — {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"../data/cost_threshold_{model_name.lower().replace(' ', '_')}.png",
                bbox_inches="tight")
    plt.show()

    print(f"[{model_name}] Ngưỡng chi phí tối ưu: {thresholds[optimal_idx]:.2f} "
          f"(Chi phí: {costs[optimal_idx]:,.0f})")
    return thresholds[optimal_idx]


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison(results: dict) -> None:
    """
    new_notebook: So sánh các mô hình trên các metrics chính.

    results format:
      {
        "Random Forest": {"accuracy": 0.85, "precision": 0.83, "recall": 0.81, "f1": 0.82},
        "LightGBM":      {"accuracy": 0.87, ...},
        "CatBoost":      {"accuracy": 0.88, ...},
      }
    """
    df_results = pd.DataFrame(results).T.reset_index()
    df_results.columns = ["Model"] + list(df_results.columns[1:])
    df_melted = df_results.melt(id_vars="Model", var_name="Metric", value_name="Score")

    plt.figure(figsize=(12, 5))
    sns.barplot(data=df_melted, x="Metric", y="Score", hue="Model", palette=PALETTE)
    plt.ylim(0, 1.05)
    plt.title("So sánh Hiệu suất các Mô hình", fontsize=14, fontweight="bold")
    plt.ylabel("Score")
    plt.legend(loc="lower right")

    # Annotate values
    for p in plt.gca().patches:
        if p.get_height() > 0:
            plt.gca().annotate(f"{p.get_height():.3f}",
                               (p.get_x() + p.get_width() / 2, p.get_height()),
                               ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("../data/model_comparison.png", bbox_inches="tight")
    plt.show()


def plot_roc_curves(models_proba: dict, y_test) -> None:
    """
    Vẽ ROC curve cho tất cả các mô hình trên cùng 1 biểu đồ.

    models_proba format:
      {"Random Forest": y_pred_proba_rf, "LightGBM": y_pred_proba_lgbm, ...}
    """
    plt.figure(figsize=(8, 6))
    colors = sns.color_palette(PALETTE, len(models_proba))

    for (model_name, y_proba), color in zip(models_proba.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, color=color,
                 label=f"{model_name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — So sánh mô hình", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("../data/roc_curves.png", bbox_inches="tight")
    plt.show()


def plot_precision_recall_curves(models_proba: dict, y_test) -> None:
    """
    Vẽ Precision-Recall curve cho tất cả mô hình (quan trọng với dữ liệu mất cân bằng).
    """
    plt.figure(figsize=(8, 6))
    colors = sns.color_palette(PALETTE, len(models_proba))

    for (model_name, y_proba), color in zip(models_proba.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = auc(rec, prec)
        plt.plot(rec, prec, linewidth=2, color=color,
                 label=f"{model_name} (PR-AUC = {pr_auc:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves — So sánh mô hình", fontsize=13, fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("../data/pr_curves.png", bbox_inches="tight")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 5. CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_test, y_pred, model_name: str = "Model",
                           threshold: float = 0.5) -> None:
    """
    new_notebook: Confusion matrix đẹp với annotation số lượng và phần trăm.
    """
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100

    labels = np.array([[f"{v}\n({p:.1f}%)" for v, p in zip(row_v, row_p)]
                        for row_v, row_p in zip(cm, cm_pct)])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["Pred: Charged Off", "Pred: Fully Paid"],
                yticklabels=["Actual: Charged Off", "Actual: Fully Paid"],
                linewidths=0.5, linecolor="white")
    plt.title(f"Confusion Matrix — {model_name}\n(Threshold = {threshold:.2f})",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"../data/cm_{model_name.lower().replace(' ', '_')}.png",
                bbox_inches="tight")
    plt.show()


def plot_all_confusion_matrices(models_preds: dict, y_test) -> None:
    """
    Vẽ tất cả confusion matrix cạnh nhau để so sánh nhanh.

    models_preds: {"Random Forest": y_pred_rf, "LightGBM": y_pred_lgbm, ...}
    """
    n = len(models_preds)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (model_name, y_pred) in zip(axes, models_preds.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Charged Off", "Fully Paid"],
                    yticklabels=["Charged Off", "Fully Paid"])
        ax.set_title(model_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("So sánh Confusion Matrix các Mô hình", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../data/all_confusion_matrices.png", bbox_inches="tight")
    plt.show()
