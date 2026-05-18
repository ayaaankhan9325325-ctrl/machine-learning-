"""
Seizure Prediction: Preprocessing, Regularization & Generalization Study
=========================================================================
Semester Major Assignment — Full Pipeline
Author: Generated for academic submission
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import json
import os

warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     learning_curve, validation_curve)
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, roc_auc_score, average_precision_score,
                              precision_recall_curve, roc_curve, confusion_matrix,
                              classification_report)
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from scipy import signal, stats

np.random.seed(42)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — SYNTHETIC DATASET GENERATION (mimicking real EEG datasets)
# ─────────────────────────────────────────────────────────────────────────────

def generate_eeg_features(n_samples, n_features=20, seizure_ratio=0.15,
                           noise_level=1.0, name="Dataset", seed=42):
    """
    Simulate EEG-derived features resembling CHB-MIT / UCI / Kaggle seizure data.
    Seizure class: elevated delta/theta power, high variance, strong autocorrelation.
    """
    rng = np.random.RandomState(seed)
    n_seizure  = int(n_samples * seizure_ratio)
    n_normal   = n_samples - n_seizure

    # ── normal epochs ──
    X_normal = rng.randn(n_normal, n_features) * noise_level
    # slight correlation structure
    X_normal += rng.randn(n_normal, 1) * 0.3

    # ── seizure epochs — distinct signal profile ──
    X_seizure = rng.randn(n_seizure, n_features) * noise_level
    X_seizure[:, :5]  += 3.0   # elevated delta/theta band power
    X_seizure[:, 5:10] += 1.5  # elevated alpha
    X_seizure[:, 10:15] += rng.uniform(0.5, 2.5, (n_seizure, 5))  # variable beta
    X_seizure += rng.randn(n_seizure, 1) * 0.5

    X = np.vstack([X_normal, X_seizure])
    y = np.array([0]*n_normal + [1]*n_seizure)

    # shuffle
    idx = rng.permutation(n_samples)
    X, y = X[idx], y[idx]

    feature_names = (
        [f"delta_ch{i}" for i in range(1, 6)] +
        [f"theta_ch{i}" for i in range(1, 6)] +
        [f"alpha_ch{i}" for i in range(1, 6)] +
        [f"beta_ch{i}"  for i in range(1, 6)]
    )
    df = pd.DataFrame(X, columns=feature_names)
    df['label'] = y
    print(f"  [{name}] samples={n_samples}, seizure={n_seizure} "
          f"({100*seizure_ratio:.0f}%), features={n_features}")
    return df

print("=" * 65)
print("SEIZURE PREDICTION — FULL ML PIPELINE")
print("=" * 65)
print("\n[1] Generating synthetic EEG datasets …")

datasets = {
    "CHB-MIT_sim":    generate_eeg_features(2000, n_features=20, seizure_ratio=0.12,
                                             noise_level=1.2, name="CHB-MIT_sim",  seed=42),
    "UCI_Epilepsy":   generate_eeg_features(11500, n_features=20, seizure_ratio=0.20,
                                             noise_level=0.9, name="UCI_Epilepsy", seed=7),
    "Kaggle_EEG":     generate_eeg_features(3000, n_features=20, seizure_ratio=0.10,
                                             noise_level=1.5, name="Kaggle_EEG",   seed=99),
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — PREPROCESSING PIPELINES
# ─────────────────────────────────────────────────────────────────────────────

def add_gaussian_noise(X, std=0.05, seed=0):
    rng = np.random.RandomState(seed)
    return X + rng.randn(*X.shape) * std

def wavelet_bandpass_mock(X):
    """Simulate bandpass filtering via column-wise Butterworth-style smoothing."""
    from scipy.ndimage import gaussian_filter1d
    return np.apply_along_axis(lambda col: gaussian_filter1d(col, sigma=1.5), 0, X)

def pipeline_A(X_train, X_test, k_features=15):
    """
    Pipeline A: Normalization → Noise Removal → Feature Selection
    Hypothesis: noise removal before selection preserves cleaner feature ranks.
    """
    # Step 1 — Z-score normalization
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    # Step 2 — Gaussian noise smoothing (simulate bandpass)
    X_tr = wavelet_bandpass_mock(X_tr)
    X_te = wavelet_bandpass_mock(X_te)

    # Step 3 — Univariate feature selection (ANOVA F-test)
    selector = SelectKBest(f_classif, k=k_features)
    # selector needs labels; passed externally — return selector too
    return X_tr, X_te, scaler, selector

def pipeline_B(X_train, X_test, n_components=10):
    """
    Pipeline B: Feature Extraction (statistical) → Scaling → PCA
    Hypothesis: statistical feature extraction + PCA captures variance structure.
    """
    def extract_stats(X):
        feats = [X,
                 np.abs(X),                      # absolute amplitude
                 X**2]                            # power
        return np.hstack(feats)

    X_tr = extract_stats(X_train)
    X_te = extract_stats(X_test)

    # Step 2 — Robust scaling (outlier resistant)
    scaler = RobustScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    # Step 3 — PCA
    pca = PCA(n_components=min(n_components, X_tr.shape[1]), random_state=42)
    X_tr = pca.fit_transform(X_tr)
    X_te = pca.transform(X_te)

    return X_tr, X_te, scaler, pca

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — SMOTE (manual, no imbalanced-learn dependency)
# ─────────────────────────────────────────────────────────────────────────────

def smote_manual(X, y, k=5, seed=42):
    """Lightweight SMOTE implementation."""
    rng = np.random.RandomState(seed)
    minority_idx = np.where(y == 1)[0]
    X_min = X[minority_idx]
    n_majority = (y == 0).sum()
    n_to_gen   = n_majority - len(minority_idx)

    synthetic = []
    for _ in range(n_to_gen):
        i = rng.randint(0, len(X_min))
        dists = np.linalg.norm(X_min - X_min[i], axis=1)
        dists[i] = np.inf
        neighbors = np.argsort(dists)[:k]
        j = rng.choice(neighbors)
        lam = rng.rand()
        synthetic.append(X_min[i] + lam * (X_min[j] - X_min[i]))

    X_syn = np.array(synthetic)
    X_bal = np.vstack([X, X_syn])
    y_bal = np.concatenate([y, np.ones(len(X_syn), dtype=int)])
    idx = rng.permutation(len(y_bal))
    return X_bal[idx], y_bal[idx]

def undersample(X, y, seed=42):
    """Random majority undersampling."""
    rng = np.random.RandomState(seed)
    maj_idx = np.where(y == 0)[0]
    min_idx = np.where(y == 1)[0]
    chosen  = rng.choice(maj_idx, size=len(min_idx), replace=False)
    idx = np.sort(np.concatenate([chosen, min_idx]))
    shuf = rng.permutation(len(idx))
    return X[idx][shuf], y[idx][shuf]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — EVALUATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, X_tr, y_tr, X_te, y_te, name=""):
    y_pred  = model.predict(X_te)
    y_prob  = model.predict_proba(X_te)[:, 1]
    metrics = {
        "name":      name,
        "accuracy":  accuracy_score(y_te, y_pred),
        "f1":        f1_score(y_te, y_pred, zero_division=0),
        "precision": precision_score(y_te, y_pred, zero_division=0),
        "recall":    recall_score(y_te, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_te, y_prob),
        "pr_auc":    average_precision_score(y_te, y_prob),
        "train_acc": accuracy_score(y_tr, model.predict(X_tr)),
    }
    return metrics

def fit_lr(X_tr, y_tr, penalty='l2', C=1.0, class_weight=None,
           solver='saga', max_iter=2000):
    l1r = 0.5 if penalty == 'elasticnet' else None
    model = LogisticRegression(
        penalty=penalty, C=C, class_weight=class_weight,
        solver=solver, l1_ratio=l1r,
        max_iter=max_iter, random_state=42
    )
    model.fit(X_tr, y_tr)
    return model

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — RUN ALL EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────

all_results   = []
pipeline_comp = []   # pipeline A vs B per dataset
reg_study     = []   # regularization comparison
imbalance_res = []   # imbalance handling

print("\n[2] Running experiments …\n")

for ds_name, df in datasets.items():
    X = df.drop('label', axis=1).values
    y = df['label'].values

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # ── Pipeline A ──
    X_trA, X_teA, _, sel = pipeline_A(X_tr_raw, X_te_raw, k_features=15)
    sel.fit(X_trA, y_tr)   # fit selector with labels
    X_trA2 = sel.transform(X_trA)
    X_teA2 = sel.transform(X_teA)
    mA = fit_lr(X_trA2, y_tr)
    resA = evaluate(mA, X_trA2, y_tr, X_teA2, y_te, name=f"{ds_name}_PipeA")

    # ── Pipeline B ──
    X_trB, X_teB, _, pca = pipeline_B(X_tr_raw, X_te_raw, n_components=10)
    mB = fit_lr(X_trB, y_tr)
    resB = evaluate(mB, X_trB, y_tr, X_teB, y_te, name=f"{ds_name}_PipeB")

    pipeline_comp.append({
        "dataset": ds_name,
        "Pipeline A PR-AUC": resA["pr_auc"], "Pipeline A F1": resA["f1"],
        "Pipeline B PR-AUC": resB["pr_auc"], "Pipeline B F1": resB["f1"],
    })
    print(f"  {ds_name} | PipeA PR-AUC={resA['pr_auc']:.3f} | "
          f"PipeB PR-AUC={resB['pr_auc']:.3f}")

    # ── Regularization study (on Pipeline A features) ──
    configs = [
        ("L1 (C=0.01)",      "l1",         0.01),
        ("L1 (C=1.0)",       "l1",         1.0),
        ("L1 (C=100)",       "l1",         100.0),
        ("L2 (C=0.01)",      "l2",         0.01),
        ("L2 (C=1.0)",       "l2",         1.0),
        ("L2 (C=100)",       "l2",         100.0),
        ("ElasticNet (C=1)", "elasticnet",  1.0),
    ]
    for label, pen, C in configs:
        m = fit_lr(X_trA2, y_tr, penalty=pen, C=C)
        r = evaluate(m, X_trA2, y_tr, X_teA2, y_te)
        nnz = np.sum(np.abs(m.coef_[0]) > 1e-4)
        reg_study.append({"dataset": ds_name, "regularizer": label,
                          "penalty": pen, "C": C,
                          "f1": r["f1"], "pr_auc": r["pr_auc"],
                          "accuracy": r["accuracy"],
                          "train_acc": r["train_acc"],
                          "nonzero_coefs": nnz})

    # ── Imbalance handling ──
    imb_configs = [
        ("No handling",     X_trA2, y_tr,           None),
        ("SMOTE",          *smote_manual(X_trA2, y_tr), None),
        ("Undersample",    *undersample(X_trA2, y_tr),  None),
        ("Class weights",   X_trA2, y_tr,          "balanced"),
    ]
    for label, Xt, yt, cw in imb_configs:
        m = fit_lr(Xt, yt, class_weight=cw)
        r = evaluate(m, Xt, yt, X_teA2, y_te)
        imbalance_res.append({
            "dataset": ds_name, "method": label,
            "precision": r["precision"], "recall": r["recall"],
            "f1": r["f1"], "pr_auc": r["pr_auc"],
        })

df_pipe = pd.DataFrame(pipeline_comp)
df_reg  = pd.DataFrame(reg_study)
df_imb  = pd.DataFrame(imbalance_res)

df_pipe.to_csv("results/pipeline_comparison.csv", index=False)
df_reg.to_csv("results/regularization_study.csv",  index=False)
df_imb.to_csv("results/imbalance_handling.csv",     index=False)
print("\n  Results saved to results/")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — OVERFITTING / UNDERFITTING DEMO (on UCI dataset)
# ─────────────────────────────────────────────────────────────────────────────

print("\n[3] Generating overfitting/underfitting demonstration …")

df_uci = datasets["UCI_Epilepsy"]
X_u = df_uci.drop('label', axis=1).values
y_u = df_uci['label'].values

scaler_u = StandardScaler()
X_us = scaler_u.fit_transform(X_u)

def get_lr_curve(X, y, penalty, C, title):
    train_sizes, train_scores, val_scores = learning_curve(
        LogisticRegression(penalty=penalty, C=C, solver='saga',
                            max_iter=2000, random_state=42,
                            l1_ratio=(0.5 if penalty == 'elasticnet' else None)),
        X, y, cv=StratifiedKFold(5), scoring='f1',
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
    )
    return {
        "title": title,
        "sizes": train_sizes,
        "train_mean": train_scores.mean(axis=1),
        "train_std":  train_scores.std(axis=1),
        "val_mean":   val_scores.mean(axis=1),
        "val_std":    val_scores.std(axis=1),
    }

lc_underfit = get_lr_curve(X_us, y_u, 'l2', 1e-4,  "Underfitting (L2, C=0.0001)")
lc_overfit  = get_lr_curve(X_us, y_u, 'l2', 1e5,   "Overfitting (L2, C=100000)")
lc_good     = get_lr_curve(X_us, y_u, 'l2', 1.0,   "Good Fit (L2, C=1.0)")
learning_curves = [lc_underfit, lc_good, lc_overfit]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — FIGURES
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4] Generating figures …")

PALETTE = ["#2B6CB0", "#C05621", "#276749", "#6B46C1", "#C53030", "#285E61", "#744210"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})

# ── Figure 1: Dataset overview & class imbalance ──
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Figure 1 — Dataset Overview & Class Imbalance", fontweight='bold', fontsize=12)
for ax, (ds_name, df) in zip(axes, datasets.items()):
    counts = df['label'].value_counts().sort_index()
    bars = ax.bar(["Normal", "Seizure"], counts.values,
                  color=[PALETTE[0], PALETTE[1]], width=0.5, edgecolor='white')
    for bar, cnt in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{cnt}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_title(ds_name, fontsize=10, fontweight='bold')
    ax.set_ylabel("Sample Count")
    ratio = counts[1] / counts[0] * 100
    ax.text(0.97, 0.97, f"Seizure ratio:\n{ratio:.1f}%", transform=ax.transAxes,
            ha='right', va='top', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', fc='#FFF3CD', ec='#F6AD55'))
plt.tight_layout()
plt.savefig("figures/fig1_dataset_overview.png", bbox_inches='tight')
plt.close()

# ── Figure 2: Learning curves (overfitting / underfitting) ──
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
fig.suptitle("Figure 2 — Learning Curves: Under / Good / Overfitting", fontweight='bold')
for ax, lc in zip(axes, learning_curves):
    ax.plot(lc["sizes"], lc["train_mean"], 'o-', color=PALETTE[0], label="Train F1", lw=2)
    ax.fill_between(lc["sizes"],
                    lc["train_mean"] - lc["train_std"],
                    lc["train_mean"] + lc["train_std"],
                    alpha=0.15, color=PALETTE[0])
    ax.plot(lc["sizes"], lc["val_mean"], 's--', color=PALETTE[1], label="Val F1", lw=2)
    ax.fill_between(lc["sizes"],
                    lc["val_mean"] - lc["val_std"],
                    lc["val_mean"] + lc["val_std"],
                    alpha=0.15, color=PALETTE[1])
    ax.set_title(lc["title"], fontsize=9, fontweight='bold')
    ax.set_xlabel("Training Samples"); ax.set_ylabel("F1 Score")
    ax.legend(fontsize=8); ax.set_ylim([-0.05, 1.05])
    gap = lc["train_mean"][-1] - lc["val_mean"][-1]
    ax.text(0.05, 0.05, f"Gap: {gap:.3f}", transform=ax.transAxes,
            fontsize=8, color='red' if abs(gap) > 0.1 else 'green',
            fontweight='bold')
plt.tight_layout()
plt.savefig("figures/fig2_learning_curves.png", bbox_inches='tight')
plt.close()

# ── Figure 3: Regularization comparison — PR-AUC ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
fig.suptitle("Figure 3 — Regularization Study: PR-AUC across Datasets", fontweight='bold')
for ax, ds_name in zip(axes, datasets.keys()):
    sub = df_reg[df_reg['dataset'] == ds_name]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(sub))]
    bars = ax.barh(sub['regularizer'], sub['pr_auc'], color=colors, height=0.6)
    for bar, val in zip(bars, sub['pr_auc']):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)
    ax.set_title(ds_name, fontweight='bold')
    ax.set_xlabel("PR-AUC")
    ax.set_xlim([0, 1.05])
plt.tight_layout()
plt.savefig("figures/fig3_regularization_prauc.png", bbox_inches='tight')
plt.close()

# ── Figure 4: Sparsity analysis (non-zero coefficients) ──
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("Figure 4 — Coefficient Sparsity: L1 vs L2 vs ElasticNet", fontweight='bold')
for ax, ds_name in zip(axes, datasets.keys()):
    sub = df_reg[df_reg['dataset'] == ds_name].copy()
    colors = [PALETTE[2] if 'L1' in r else PALETTE[0] if 'L2' in r else PALETTE[3]
              for r in sub['regularizer']]
    ax.bar(range(len(sub)), sub['nonzero_coefs'], color=colors, edgecolor='white')
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub['regularizer'], rotation=40, ha='right', fontsize=7)
    ax.set_title(ds_name, fontweight='bold')
    ax.set_ylabel("Non-zero Coefficients")
    # legend patches
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE[2], label='L1'),
                        Patch(color=PALETTE[0], label='L2'),
                        Patch(color=PALETTE[3], label='ElasticNet')], fontsize=8)
plt.tight_layout()
plt.savefig("figures/fig4_sparsity.png", bbox_inches='tight')
plt.close()

# ── Figure 5: Pipeline A vs B comparison ──
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Figure 5 — Pipeline A vs Pipeline B Performance", fontweight='bold')

metrics_to_plot = [("Pipeline A PR-AUC", "Pipeline B PR-AUC", "PR-AUC"),
                   ("Pipeline A F1",     "Pipeline B F1",     "F1 Score")]
for ax, (colA, colB, metric) in zip(axes, metrics_to_plot):
    x = np.arange(len(df_pipe))
    w = 0.35
    ax.bar(x - w/2, df_pipe[colA], w, label='Pipeline A', color=PALETTE[0], alpha=0.85)
    ax.bar(x + w/2, df_pipe[colB], w, label='Pipeline B', color=PALETTE[1], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(df_pipe['dataset'], rotation=15, fontsize=8)
    ax.set_ylabel(metric); ax.set_title(metric, fontweight='bold')
    ax.legend(); ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.savefig("figures/fig5_pipeline_comparison.png", bbox_inches='tight')
plt.close()

# ── Figure 6: Imbalance handling — Precision / Recall / F1 ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Figure 6 — Imbalance Handling: Precision–Recall Trade-off", fontweight='bold')
for ax, ds_name in zip(axes, datasets.keys()):
    sub = df_imb[df_imb['dataset'] == ds_name]
    x = np.arange(len(sub))
    w = 0.25
    ax.bar(x - w,   sub['precision'], w, label='Precision', color=PALETTE[0], alpha=0.85)
    ax.bar(x,       sub['recall'],    w, label='Recall',    color=PALETTE[1], alpha=0.85)
    ax.bar(x + w,   sub['f1'],        w, label='F1',        color=PALETTE[2], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(sub['method'], rotation=20, ha='right', fontsize=8)
    ax.set_title(ds_name, fontweight='bold')
    ax.set_ylabel("Score"); ax.set_ylim([0, 1.05])
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/fig6_imbalance_handling.png", bbox_inches='tight')
plt.close()

# ── Figure 7: Heatmap — All metrics across regularizers & datasets ──
pivot = df_reg.pivot_table(index='regularizer', columns='dataset', values='pr_auc')
fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, linecolor='white', vmin=0.4, vmax=1.0)
ax.set_title("Figure 7 — PR-AUC Heatmap: Regularizer × Dataset", fontweight='bold')
ax.set_xlabel("Dataset"); ax.set_ylabel("Regularizer")
plt.tight_layout()
plt.savefig("figures/fig7_heatmap.png", bbox_inches='tight')
plt.close()

# ── Figure 8: PR curves (best model on each dataset) ──
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle("Figure 8 — Precision-Recall Curves (Baseline L2 C=1)", fontweight='bold')
for ax, (ds_name, df) in zip(axes, datasets.items()):
    X = df.drop('label', axis=1).values
    y = df['label'].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr_s, Xte_s, _, sel = pipeline_A(X_tr, X_te)
    sel.fit(Xtr_s, y_tr)
    Xtr_f = sel.transform(Xtr_s); Xte_f = sel.transform(Xte_s)
    m = fit_lr(Xtr_f, y_tr)
    probs = m.predict_proba(Xte_f)[:, 1]
    prec, rec, _ = precision_recall_curve(y_te, probs)
    pr_auc = average_precision_score(y_te, probs)
    ax.plot(rec, prec, color=PALETTE[0], lw=2, label=f"PR-AUC={pr_auc:.3f}")
    ax.fill_between(rec, prec, alpha=0.15, color=PALETTE[0])
    ax.axhline(y_te.mean(), ls='--', color='grey', lw=1, label='Baseline')
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(ds_name, fontweight='bold'); ax.legend(fontsize=8)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.savefig("figures/fig8_pr_curves.png", bbox_inches='tight')
plt.close()

# ── Figure 9: Validation curve — C parameter ──
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Figure 9 — Validation Curve: Regularization Strength (C)", fontweight='bold')
df_uci2 = datasets["UCI_Epilepsy"]
Xu = df_uci2.drop('label', axis=1).values
yu = df_uci2['label'].values
sc = StandardScaler(); Xus = sc.fit_transform(Xu)

C_range = np.logspace(-4, 4, 12)
for ax, metric in zip(axes, ['f1', 'accuracy']):
    tr_s, va_s = [], []
    for C in C_range:
        m = LogisticRegression(C=C, penalty='l2', solver='saga',
                                max_iter=2000, random_state=42)
        cv = StratifiedKFold(5)
        scores_tr, scores_va = [], []
        for tri, vai in cv.split(Xus, yu):
            m.fit(Xus[tri], yu[tri])
            scores_tr.append(f1_score(yu[tri], m.predict(Xus[tri]), zero_division=0)
                             if metric == 'f1' else
                             accuracy_score(yu[tri], m.predict(Xus[tri])))
            scores_va.append(f1_score(yu[vai], m.predict(Xus[vai]), zero_division=0)
                             if metric == 'f1' else
                             accuracy_score(yu[vai], m.predict(Xus[vai])))
        tr_s.append(np.mean(scores_tr)); va_s.append(np.mean(scores_va))
    ax.semilogx(C_range, tr_s, 'o-', color=PALETTE[0], label="Train", lw=2)
    ax.semilogx(C_range, va_s, 's--', color=PALETTE[1], label="Validation", lw=2)
    ax.axvline(x=1.0, color='gray', ls=':', lw=1.5, label='C=1 (default)')
    ax.set_xlabel("C (inverse regularization)"); ax.set_ylabel(metric.upper())
    ax.set_title(f"Validation Curve — {metric.upper()}", fontweight='bold')
    ax.legend(); ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.savefig("figures/fig9_validation_curve.png", bbox_inches='tight')
plt.close()

print("  Figures saved to figures/")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

print("\n[5] Summary Results\n")
print("─" * 55)
print("REGULARIZATION × DATASET — PR-AUC")
print(pivot.to_string())

print("\n─" * 55)
print("PIPELINE COMPARISON")
print(df_pipe.to_string(index=False))

print("\n─" * 55)
print("IMBALANCE HANDLING (UCI only)")
print(df_imb[df_imb['dataset']=='UCI_Epilepsy'].to_string(index=False))

# Save JSON summary for report
summary = {
    "pipeline_comparison": df_pipe.to_dict(orient='records'),
    "regularization_best": df_reg.groupby('regularizer')['pr_auc'].mean().to_dict(),
    "imbalance_uci": df_imb[df_imb['dataset']=='UCI_Epilepsy'].to_dict(orient='records'),
}
with open("results/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n✓ Pipeline complete. All figures in figures/  |  results in results/")
