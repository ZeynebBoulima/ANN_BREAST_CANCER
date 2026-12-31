"""Optional notebook cell: exports the two files that unlock the confusion matrices and ROC curves in Model Evaluation.

Call it at the end of the notebook with the SAME held-out test set used for the final comparison.
  y_test            : array of 0/1 labels, 1 = malignant
  proba_by_method   : {"Taguchi": p_malignant_taguchi, "Grid Search": p_malignant_grid}
                      (probability of the malignant class, shape (n_test,))
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve


def export_eval_extras(y_test, proba_by_method, out_dir="artifacts/results", threshold=0.5):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cm_rows, roc_rows = [], []
    for method, proba in proba_by_method.items():
        tn, fp, fn, tp = confusion_matrix(y_test, (proba >= threshold).astype(int), labels=[0, 1]).ravel()
        cm_rows.append({"Method": method, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_rows += [{"Method": method, "FPR": float(a), "TPR": float(b)} for a, b in zip(fpr, tpr)]
    pd.DataFrame(cm_rows).to_csv(out / "confusion_matrices.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(out / "roc_curves.csv", index=False)
    print("exported confusion_matrices.csv and roc_curves.csv to", out)


# Example:
# export_eval_extras(y_test, {"Taguchi": p_taguchi_malignant, "Grid Search": p_grid_malignant})