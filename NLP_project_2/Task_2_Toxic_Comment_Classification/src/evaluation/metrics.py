import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score
)


def evaluate_model(y_true, y_pred, label_columns, y_probs):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_probs = np.asarray(y_probs)

    # Classification Report
    print("\n========== CLASSIFICATION REPORT ==========\n")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=label_columns,
            zero_division=0
        )
    )

    # F1, Precision, Recall
    results = {
        "Micro F1": f1_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Weighted F1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "Micro Precision": precision_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "Micro Recall": recall_score(
            y_true, y_pred, average="micro", zero_division=0
        )
    }

    # ROC-AUC and PR-AUC
    auc_results = []

    print("\n========== ROC-AUC & PR-AUC ==========\n")

    for i, label in enumerate(label_columns):

        if len(np.unique(y_true[:, i])) < 2:
            print(f"{label}: AUC undefined")
            continue

        roc_auc = roc_auc_score(
            y_true[:, i],
            y_probs[:, i]
        )

        pr_auc = average_precision_score(
            y_true[:, i],
            y_probs[:, i]
        )

        auc_results.append({
            "Class": label,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })

        print(f"{label}:")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC:  {pr_auc:.4f}\n")

    auc_df = pd.DataFrame(auc_results)

    if not auc_df.empty:

        results["Macro ROC-AUC"] = auc_df["ROC-AUC"].mean()
        results["Macro PR-AUC"] = auc_df["PR-AUC"].mean()

    results["Micro ROC-AUC"] = roc_auc_score(
        y_true.ravel(),
        y_probs.ravel()
    )

    results["Micro PR-AUC"] = average_precision_score(
        y_true.ravel(),
        y_probs.ravel()
    )


    print("\n========== OVERALL METRICS ==========\n")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    return results, auc_df