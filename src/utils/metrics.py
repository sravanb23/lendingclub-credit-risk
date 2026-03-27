"""
Shared credit risk evaluation metrics used across all phases.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve


# ─────────────────────────────────────────────────────────────────────────────
# Discrimination Metrics
# ─────────────────────────────────────────────────────────────────────────────

def gini_coefficient(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Gini = 2 * AUC - 1"""
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float((tpr - fpr).max())


def discrimination_report(y_true, y_score, label: str = "") -> dict:
    """Return AUC, Gini, KS as a dict."""
    auc  = roc_auc_score(y_true, y_score)
    gini = 2 * auc - 1
    ks   = ks_statistic(y_true, y_score)
    report = {"label": label, "AUC": round(auc, 4), "Gini": round(gini, 4), "KS": round(ks, 4)}
    print(f"[{label}]  AUC={auc:.4f}  Gini={gini:.4f}  KS={ks:.4f}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────

def calibration_report(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Reliability diagram data + Expected Calibration Error."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
    ece = float(np.mean(np.abs(prob_true - prob_pred)))
    brier = brier_score_loss(y_true, y_prob)
    print(f"Brier Score={brier:.4f}  ECE={ece:.4f}")
    return pd.DataFrame({'prob_pred': prob_pred, 'prob_true': prob_true})


# ─────────────────────────────────────────────────────────────────────────────
# Population Stability Index
# ─────────────────────────────────────────────────────────────────────────────

def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index.
    PSI < 0.1  → Stable
    PSI 0.1–0.2 → Monitor
    PSI > 0.2  → Investigate
    """
    def _bucket_pct(arr, bins):
        counts, _ = np.histogram(arr, bins=bins)
        pct = counts / len(arr)
        return np.where(pct == 0, 1e-6, pct)

    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    expected_pct = _bucket_pct(expected, breakpoints)
    actual_pct   = _bucket_pct(actual,   breakpoints)
    psi_val      = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_val)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc(y_true, y_score, label: str = "Model", ax=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ax = ax or plt.gca()
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend()
    return ax


def plot_calibration(y_true, y_prob, label: str = "Model", ax=None):
    df_cal = calibration_report(y_true, y_prob)
    ax = ax or plt.gca()
    ax.plot(df_cal['prob_pred'], df_cal['prob_true'], marker='o', label=label)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfect calibration')
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction of Positives")
    ax.legend()
    return ax
