# train_pipeline.py - Standalone ML training pipeline with full evaluation
#
# Run:
#   python train_pipeline.py                        # train on default dataset
#   python train_pipeline.py --dataset datasets/cicids_augmented.csv
#   python train_pipeline.py --cv 5                 # 5-fold cross-validation
#   python train_pipeline.py --model rf             # only Random Forest
#   python train_pipeline.py --augment              # auto-augment first, then train

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

try:
    import pandas as pd
    import joblib
    from sklearn.ensemble import (
        GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score, roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.preprocessing import StandardScaler
    ML_OK = True
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("  Install with: pip install scikit-learn pandas joblib numpy")
    ML_OK = False

DEFAULT_DATASET = Path("datasets") / "real_cicids_balanced.csv"
AUGMENTED_CSV   = Path("datasets") / "cicids_augmented.csv"
MODEL_DIR       = Path("models")
EXCLUDE_COLS    = {"flow_id", "source_ip", "destination_ip", "Timestamp",
                   "timestamp", "attack_label", "is_attack"}

SEPARATOR = "=" * 65


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ── 1. Data loading & preprocessing ──────────────────────────────────────────

def load_data(csv_path: Path):
    log(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    log(f"  Rows: {len(df):,}  |  Columns: {len(df.columns)}")

    # Binary attack label
    df["is_attack"] = (df["attack_label"] != "BENIGN").astype(int)
    n_attack = int(df["is_attack"].sum())
    n_total  = len(df)
    log(f"  Benign: {n_total - n_attack:,}  |  Attack: {n_attack:,}  "
        f"({n_attack / n_total:.1%})")

    # Per-class breakdown
    attack_dist = df[df["is_attack"] == 1]["attack_label"].value_counts().to_dict()
    log(f"  Attack types ({len(attack_dist)}):")
    for k, v in sorted(attack_dist.items(), key=lambda x: -x[1]):
        log(f"    {k:<35s} {v:>6,}")

    return df, attack_dist


def build_features(df: pd.DataFrame):
    feat_cols = [c for c in df.columns
                 if c not in EXCLUDE_COLS
                 and pd.api.types.is_numeric_dtype(df[c])]
    log(f"\n  Feature columns: {len(feat_cols)}")

    X = df[feat_cols].copy()
    nan_n = int(X.isna().sum().sum())
    inf_n = int(np.isinf(X.values).sum())
    if nan_n or inf_n:
        log(f"  Data quality: {nan_n} NaNs + {inf_n} Infs -> replaced with 0")
    X = X.fillna(0).replace([np.inf, -np.inf], 0).clip(-1e15, 1e15)
    y = df["is_attack"]

    return X, y, feat_cols


# ── 2b. Statistical summary ───────────────────────────────────────────────────

def statistical_summary(df: pd.DataFrame, feat_cols: list) -> None:
    log(f"\n{SEPARATOR}")
    log("STATISTICAL SUMMARY  (df.describe())")
    log(SEPARATOR)

    desc = df[feat_cols].describe().T
    log(f"\n  {'Feature':<42s} {'mean':>12s} {'std':>12s} {'min':>12s} {'50%':>12s} {'max':>12s}")
    log(f"  {'-'*92}")
    for feat in feat_cols:
        r = desc.loc[feat]
        log(f"  {feat:<42s} {r['mean']:>12.3f} {r['std']:>12.3f} {r['min']:>12.3f} "
            f"{r['50%']:>12.3f} {r['max']:>12.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    desc_path = MODEL_DIR / "feature_stats.csv"
    desc.to_csv(desc_path)
    log(f"\n  Full statistics saved -> {desc_path}")


# ── 2c. Outlier detection & capping (IQR) ────────────────────────────────────

def detect_and_cap_outliers(X: pd.DataFrame, feat_cols: list,
                             multiplier: float = 3.0) -> pd.DataFrame:
    log(f"\n{SEPARATOR}")
    log(f"OUTLIER DETECTION  (IQR × {multiplier} capping)")
    log(SEPARATOR)

    Q1  = X.quantile(0.25)
    Q3  = X.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR

    flagged = []
    for col in feat_cols:
        n_low  = int((X[col] < lower[col]).sum())
        n_high = int((X[col] > upper[col]).sum())
        if n_low + n_high > 0:
            flagged.append((col, n_low, n_high))

    if flagged:
        log(f"\n  Features with outliers (showing top 20):")
        log(f"  {'Feature':<42s} {'total':>7s}  {'below':>7s}  {'above':>7s}")
        log(f"  {'-'*65}")
        for col, n_low, n_high in sorted(flagged, key=lambda x: -(x[1]+x[2]))[:20]:
            log(f"  {col:<42s} {n_low+n_high:>7,}  {n_low:>7,}  {n_high:>7,}")
        if len(flagged) > 20:
            log(f"  ... ({len(flagged) - 20} more features with outliers)")
        log(f"\n  Capping {len(flagged)} features to [Q1-{multiplier}×IQR, Q3+{multiplier}×IQR] ...")
        X = X.clip(lower=lower, upper=upper, axis=1)
    else:
        log(f"  No significant outliers detected beyond IQR×{multiplier} bounds.")

    return X


# ── 2d. Correlation analysis & feature dropping ───────────────────────────────

def drop_correlated_features(X: pd.DataFrame, feat_cols: list,
                              threshold: float = 0.95) -> tuple:
    log(f"\n{SEPARATOR}")
    log(f"CORRELATION ANALYSIS  (dropping |r| > {threshold})")
    log(SEPARATOR)

    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )

    to_drop = set()
    pairs = []
    for col in upper.columns:
        correlated = upper.index[upper[col] > threshold].tolist()
        for partner in correlated:
            if col not in to_drop:
                to_drop.add(col)
                pairs.append((partner, col, float(corr_matrix.loc[partner, col])))

    if pairs:
        log(f"\n  Highly correlated pairs (showing top 20):")
        log(f"  {'Keep':<40s}  {'Drop':<40s}  {'r':>6}")
        log(f"  {'-'*90}")
        for f1, f2, r in sorted(pairs, key=lambda x: -x[2])[:20]:
            log(f"  {f1:<40s}  {f2:<40s}  {r:>6.4f}")
        if len(pairs) > 20:
            log(f"  ... ({len(pairs) - 20} more pairs)")
        log(f"\n  Dropping {len(to_drop)} redundant features: "
            f"{len(feat_cols)} -> {len(feat_cols) - len(to_drop)}")
        X = X.drop(columns=list(to_drop))
        feat_cols = [c for c in feat_cols if c not in to_drop]
    else:
        log(f"  No features exceed correlation threshold {threshold}.")

    return X, feat_cols


# ── 2e. Visualizations ────────────────────────────────────────────────────────

REPORT_DIR = Path("reports") / "eda"


def generate_visualizations(X: pd.DataFrame, y: pd.Series,
                             feat_cols: list) -> None:
    log(f"\n{SEPARATOR}")
    log("VISUALIZATIONS")
    log(SEPARATOR)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("  [SKIP] matplotlib not installed — run: pip install matplotlib")
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    variances  = X.var().sort_values(ascending=False)
    top10      = variances.index[:10].tolist()
    top30      = variances.index[:30].tolist()
    BENIGN_CLR = "#4CAF50"
    ATTACK_CLR = "#F44336"

    # 1. Distribution plots
    log("  Distribution plots ...")
    n_rows = 5
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, n_rows * 3))
    axes = axes.flatten()
    for i, feat in enumerate(top10):
        ax = axes[i]
        clip_val = float(X[feat].quantile(0.99)) or 1.0
        bins = np.linspace(0, clip_val, 40)
        ax.hist(X.loc[y == 0, feat].clip(upper=clip_val), bins=bins,
                alpha=0.6, label="Benign", color=BENIGN_CLR, density=True)
        ax.hist(X.loc[y == 1, feat].clip(upper=clip_val), bins=bins,
                alpha=0.6, label="Attack", color=ATTACK_CLR, density=True)
        ax.set_title(feat, fontsize=9, fontweight="bold")
        ax.set_xlabel("Value", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.legend(fontsize=7)
    plt.suptitle("Feature Distributions — Benign vs Attack (Top 10 by Variance)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    dist_path = REPORT_DIR / "distribution_plots.png"
    plt.savefig(dist_path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"    -> {dist_path}")

    # 2. Correlation heatmap (top 30 features)
    log("  Correlation heatmap ...")
    corr = X[top30].corr()
    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_xticks(range(len(top30)))
    ax.set_yticks(range(len(top30)))
    ax.set_xticklabels(top30, rotation=90, fontsize=7)
    ax.set_yticklabels(top30, fontsize=7)
    ax.set_title("Feature Correlation Heatmap (Top 30 by Variance)",
                 fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    heatmap_path = REPORT_DIR / "correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"    -> {heatmap_path}")

    # 3. Box plots (top 10)
    log("  Box plots ...")
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flatten()
    for i, feat in enumerate(top10):
        ax = axes[i]
        clip_val = float(X[feat].quantile(0.99)) or 1.0
        data = [
            X.loc[y == 0, feat].clip(upper=clip_val).values,
            X.loc[y == 1, feat].clip(upper=clip_val).values,
        ]
        bp = ax.boxplot(data, labels=["Benign", "Attack"],
                        patch_artist=True, notch=False)
        bp["boxes"][0].set_facecolor(BENIGN_CLR)
        bp["boxes"][1].set_facecolor(ATTACK_CLR)
        for elem in ("whiskers", "caps"):
            for item in bp[elem]:
                item.set_color("#333333")
        for item in bp["medians"]:
            item.set_color("white")
            item.set_linewidth(2)
        ax.set_title(feat, fontsize=8, fontweight="bold")
        ax.set_ylabel("Value", fontsize=7)
        ax.tick_params(labelsize=7)
    plt.suptitle("Feature Box Plots by Class (Top 10 by Variance)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    box_path = REPORT_DIR / "box_plots.png"
    plt.savefig(box_path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"    -> {box_path}")

    log(f"\n  All plots saved to: {REPORT_DIR}/")


# ── 2. Model catalogue ────────────────────────────────────────────────────────

def build_models(class_weight: str | None):
    return {
        "gb": ("Gradient Boosting", GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08,
            subsample=0.8, min_samples_leaf=5, random_state=42,
        )),
        "rf": ("Random Forest", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight=class_weight,
            oob_score=True, n_jobs=-1, random_state=42,
        )),
        "et": ("Extra Trees", ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight=class_weight,
            n_jobs=-1, random_state=42,
        )),
        "lr": ("Logistic Regression", LogisticRegression(
            max_iter=1000, class_weight=class_weight, n_jobs=-1, random_state=42,
        )),
    }


# ── 3. Single-split training ──────────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test, model_keys: list,
                 class_weight: str | None):
    catalogue = build_models(class_weight)
    results = []

    log(f"\n{SEPARATOR}")
    log("TRAINING")
    log(SEPARATOR)

    for key in model_keys:
        if key not in catalogue:
            log(f"  [WARN] Unknown model key '{key}' — skipping")
            continue
        name, clf = catalogue[key]
        log(f"\n  [{name}]")
        t0 = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - t0

        pred  = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]
        acc   = float(accuracy_score(y_test, pred))
        f1    = float(f1_score(y_test, pred, zero_division=0))
        prec  = float(precision_score(y_test, pred, zero_division=0))
        rec   = float(recall_score(y_test, pred, zero_division=0))
        auc   = float(roc_auc_score(y_test, proba))
        oob   = f"  OOB={clf.oob_score_:.4f}" if hasattr(clf, "oob_score_") else ""

        log(f"    Acc={acc:.4f}  F1={f1:.4f}  Prec={prec:.4f}  "
            f"Rec={rec:.4f}  AUC={auc:.4f}{oob}  ({elapsed:.1f}s)")

        results.append({
            "key": key, "name": name, "clf": clf,
            "pred": pred, "proba": proba,
            "acc": acc, "f1": f1, "prec": prec, "rec": rec, "auc": auc,
            "elapsed": elapsed,
        })

    return results


# ── 4. Cross-validation ───────────────────────────────────────────────────────

def cross_validate_winner(clf, X, y, n_splits: int, scaler: StandardScaler):
    log(f"\n{SEPARATOR}")
    log(f"CROSS-VALIDATION ({n_splits}-fold stratified)")
    log(SEPARATOR)

    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = {"acc": [], "f1": [], "auc": []}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        sc = StandardScaler()
        X_tr_s  = sc.fit_transform(X_tr)
        X_val_s = sc.transform(X_val)

        clf.fit(X_tr_s, y_tr)
        pred  = clf.predict(X_val_s)
        proba = clf.predict_proba(X_val_s)[:, 1]

        scores["acc"].append(float(accuracy_score(y_val, pred)))
        scores["f1"].append(float(f1_score(y_val, pred, zero_division=0)))
        scores["auc"].append(float(roc_auc_score(y_val, proba)))

        log(f"  Fold {fold}: acc={scores['acc'][-1]:.4f}  "
            f"f1={scores['f1'][-1]:.4f}  auc={scores['auc'][-1]:.4f}")

    log(f"\n  Mean  -> acc={np.mean(scores['acc']):.4f}  "
        f"f1={np.mean(scores['f1']):.4f}  auc={np.mean(scores['auc']):.4f}")
    log(f"  Std   -> acc={np.std(scores['acc']):.4f}  "
        f"f1={np.std(scores['f1']):.4f}  auc={np.std(scores['auc']):.4f}")
    return scores


# ── 5. Detailed evaluation on winner ─────────────────────────────────────────

def evaluate_winner(result: dict, y_test, feat_cols: list) -> dict:
    log(f"\n{SEPARATOR}")
    log(f"DETAILED EVALUATION - {result['name']}")
    log(SEPARATOR)

    clf  = result["clf"]
    pred = result["pred"]

    # Per-class report
    report = classification_report(
        y_test, pred, target_names=["BENIGN", "ATTACK"],
        output_dict=True, zero_division=0,
    )
    log("\n  Per-class metrics:")
    for cls in ("BENIGN", "ATTACK"):
        r = report[cls]
        log(f"    {cls:<8s}  prec={r['precision']:.4f}  rec={r['recall']:.4f}  "
            f"f1={r['f1-score']:.4f}  support={int(r['support'])}")

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    log(f"\n  Confusion Matrix:")
    log(f"    TN={tn:>6,}  FP={fp:>6,}")
    log(f"    FN={fn:>6,}  TP={tp:>6,}")
    log(f"\n  False Positive Rate : {fp / (fp + tn):.4f}")
    log(f"  False Negative Rate : {fn / (fn + tp):.4f}")
    log(f"  Detection Rate      : {tp / (fn + tp):.4f}")

    # Feature importance
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        top_idx = np.argsort(importances)[::-1][:20]
        log(f"\n  Top 20 features:")
        for rank, i in enumerate(top_idx, 1):
            log(f"    {rank:2d}. {feat_cols[i]:<42s} {importances[i]:.4f}")

    # Throughput
    log(f"\n  Throughput benchmark ...")
    import time as _time
    from sklearn.preprocessing import StandardScaler as _SS
    sc = _SS()
    # Use the already-scaled test set indirectly — just benchmark predict()
    dummy = np.zeros((500, len(feat_cols)))
    t0 = _time.time()
    for _ in range(20):
        clf.predict(dummy)
    pred_per_s = int(500 * 20 / max(_time.time() - t0, 1e-9))
    log(f"    {pred_per_s:,} predictions/second")

    return {
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "fpr": round(fp / (fp + tn), 6),
        "fnr": round(fn / (fn + tp), 6),
        "detection_rate": round(tp / (fn + tp), 6),
        "classification_report": report,
        "pred_per_s": pred_per_s,
    }


# ── 6. Save artefacts ─────────────────────────────────────────────────────────

def save_artefacts(winner: dict, scaler: StandardScaler, feat_cols: list,
                   eval_detail: dict, attack_dist: dict,
                   all_results: list, cv_scores: dict | None,
                   X_test, y_test) -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(winner["clf"], MODEL_DIR / "best_threat_model.pkl")
    joblib.dump(scaler,        MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "feature_names.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(feat_cols))

    comparison = [
        {"name": r["name"], "acc": f"{r['acc']*100:.2f}%",
         "f1": f"{r['f1']:.4f}", "time_s": f"{r['elapsed']:.1f}"}
        for r in all_results
    ]

    metrics = {
        "model_name":     winner["name"],
        "accuracy":       f"{winner['acc']*100:.2f}%",
        "f1":             f"{winner['f1']:.4f}",
        "precision":      f"{winner['prec']:.4f}",
        "recall":         f"{winner['rec']:.4f}",
        "auc":            f"{winner['auc']:.4f}",
        "pred_per_s":     str(eval_detail["pred_per_s"]),
        "false_positive_rate": str(eval_detail["fpr"]),
        "false_negative_rate": str(eval_detail["fnr"]),
        "detection_rate": str(eval_detail["detection_rate"]),
        "confusion_matrix": eval_detail["confusion"],
        "feature_count":  len(feat_cols),
        "attack_types":   len(attack_dist),
        "attack_distribution": attack_dist,
        "comparison":     comparison,
    }

    if cv_scores:
        metrics["cross_validation"] = {
            "folds":    len(cv_scores["acc"]),
            "acc_mean": round(float(np.mean(cv_scores["acc"])), 4),
            "acc_std":  round(float(np.std(cv_scores["acc"])),  4),
            "f1_mean":  round(float(np.mean(cv_scores["f1"])),  4),
            "f1_std":   round(float(np.std(cv_scores["f1"])),   4),
            "auc_mean": round(float(np.mean(cv_scores["auc"])), 4),
            "auc_std":  round(float(np.std(cv_scores["auc"])),  4),
        }

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    log(f"\n{SEPARATOR}")
    log("SAVED ARTEFACTS")
    log(SEPARATOR)
    log(f"  models/best_threat_model.pkl  ({winner['name']})")
    log(f"  models/scaler.pkl")
    log(f"  models/feature_names.txt  ({len(feat_cols)} features)")
    log(f"  models/metrics.json")


# ── 7. Main pipeline ──────────────────────────────────────────────────────────

def run(dataset: Path, model_keys: list, cv_folds: int,
        test_size: float, seed: int, do_augment: bool) -> None:

    if not ML_OK:
        sys.exit(1)

    log(SEPARATOR)
    log("THREAT INTEL AI — ML TRAINING PIPELINE")
    log(SEPARATOR)

    # Optional: augment dataset first
    if do_augment:
        log("\n[Step 0] Augmenting dataset ...")
        from generate_dataset import augment
        dataset = AUGMENTED_CSV
        augment(Path("datasets") / "real_cicids_balanced.csv", dataset)

    # Load
    log(f"\n[Step 1] Loading data")
    log(SEPARATOR)
    df, attack_dist = load_data(dataset)

    # Features
    log(f"\n[Step 2] Feature engineering")
    log(SEPARATOR)
    X, y, feat_cols = build_features(df)

    # Statistical summary
    log(f"\n[Step 3] Statistical summary")
    statistical_summary(df, feat_cols)

    # Outlier detection
    log(f"\n[Step 4] Outlier detection")
    X = detect_and_cap_outliers(X, feat_cols)

    # Correlation analysis
    log(f"\n[Step 5] Correlation analysis")
    X, feat_cols = drop_correlated_features(X, feat_cols)

    # Visualizations
    log(f"\n[Step 6] Generating visualizations")
    generate_visualizations(X, y, feat_cols)

    # Class balance
    ratio = float(y.mean())
    use_balanced = ratio < 0.15 or ratio > 0.85
    class_weight = "balanced" if use_balanced else None
    if use_balanced:
        log(f"  Class imbalance detected (ratio={ratio:.2%}) -> class_weight='balanced'")
    else:
        log(f"  Class ratio {ratio:.2%} — no weighting needed")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y,
    )
    log(f"\n[Step 7] Training")
    log(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}  "
        f"(test_size={test_size:.0%})")

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Train
    results = train_models(X_train_s, X_test_s, y_train, y_test,
                           model_keys, class_weight)
    if not results:
        log("[ERROR] No models were trained.")
        sys.exit(1)

    # Pick winner by F1
    winner = max(results, key=lambda r: r["f1"])
    log(f"\n  Winner: {winner['name']}  (F1={winner['f1']:.4f})")

    # Cross-validation (optional)
    cv_scores = None
    if cv_folds >= 2:
        cv_scores = cross_validate_winner(winner["clf"], X, y, cv_folds, scaler)

    # Detailed evaluation
    eval_detail = evaluate_winner(winner, y_test, feat_cols)

    # Save
    save_artefacts(winner, scaler, feat_cols, eval_detail, attack_dist,
                   results, cv_scores, X_test_s, y_test)

    log(f"\n{SEPARATOR}")
    log("DONE")
    log(f"  Best model : {winner['name']}")
    log(f"  Accuracy   : {winner['acc']*100:.2f}%")
    log(f"  F1         : {winner['f1']:.4f}")
    log(f"  AUC-ROC    : {winner['auc']:.4f}")
    log(f"  Det. rate  : {eval_detail['detection_rate']:.4f}")
    log(f"  FPR        : {eval_detail['fpr']:.4f}")
    log(SEPARATOR)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Threat Intel AI network threat detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", default=str(DEFAULT_DATASET),
        help="Path to the CSV dataset",
    )
    parser.add_argument(
        "--model", nargs="+", default=["gb", "rf", "et"],
        choices=["gb", "rf", "et", "lr"],
        help="Models to train: gb=GradientBoosting rf=RandomForest et=ExtraTrees lr=LogisticRegression",
    )
    parser.add_argument(
        "--cv", type=int, default=0, metavar="FOLDS",
        help="Number of cross-validation folds (0 = skip)",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data held out for testing",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--augment", action="store_true",
        help="Run generate_dataset.py augmentation before training",
    )
    args = parser.parse_args()

    run(
        dataset=Path(args.dataset),
        model_keys=args.model,
        cv_folds=args.cv,
        test_size=args.test_size,
        seed=args.seed,
        do_augment=args.augment,
    )


if __name__ == "__main__":
    main()
