# generate_dataset.py — Augment underrepresented attack classes in the CICIDS dataset
#
# Problem: Several attack types have too few samples for the model to learn them:
#   Infiltration: 2, SQLi: 1, XSS: 25, Brute Force: 64, Bot: 89
#
# Strategy:
#   - For classes with >= 5 samples: SMOTE-style interpolation between existing samples
#   - For classes with < 5 samples:  Gaussian noise around existing samples (wider sigma)
#   - Target per-class floor is configurable (default 500)
#   - Benign class is downsampled to match total attack count (keeps 50/50 balance)

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_CSV  = Path("datasets") / "real_cicids_balanced.csv"
OUTPUT_CSV = Path("datasets") / "cicids_augmented.csv"

EXCLUDE_COLS = {"flow_id", "source_ip", "destination_ip", "Timestamp", "attack_label"}

# Attack classes with fewer samples than this will be augmented up to TARGET_MIN
AUGMENT_THRESHOLD = 500
TARGET_MIN        = 500   # each attack class will have at least this many samples


def _feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in EXCLUDE_COLS
            and pd.api.types.is_numeric_dtype(df[c])]


def _smote_interpolate(X: np.ndarray, n_new: int, rng: np.random.Generator) -> np.ndarray:
    """Generate n_new synthetic rows by interpolating pairs of existing rows."""
    n = len(X)
    if n == 1:
        # Only one sample — use gaussian noise
        noise = rng.normal(0, np.abs(X[0]) * 0.05 + 1e-6, size=(n_new, X.shape[1]))
        return np.clip(X[0] + noise, 0, None)

    # Pick random pairs
    idx_a = rng.integers(0, n, size=n_new)
    idx_b = rng.integers(0, n, size=n_new)
    # Ensure a != b
    same = idx_a == idx_b
    idx_b[same] = (idx_b[same] + 1) % n

    alpha = rng.uniform(0.0, 1.0, size=(n_new, 1))
    synthetic = X[idx_a] + alpha * (X[idx_b] - X[idx_a])
    # Add small gaussian jitter (2% noise) to prevent exact duplicates
    jitter = rng.normal(0, np.abs(synthetic) * 0.02 + 1e-6)
    synthetic = np.clip(synthetic + jitter, 0, None)
    return synthetic


def _gaussian_augment(X: np.ndarray, n_new: int, rng: np.random.Generator,
                      sigma_pct: float = 0.10) -> np.ndarray:
    """Generate n_new rows via gaussian noise around random existing rows."""
    idx = rng.integers(0, len(X), size=n_new)
    base = X[idx]
    sigma = np.abs(base) * sigma_pct + 1e-6
    noisy = base + rng.normal(0, sigma)
    return np.clip(noisy, 0, None)


def augment(input_csv: Path, output_csv: Path,
            target_min: int = TARGET_MIN,
            threshold: int = AUGMENT_THRESHOLD,
            benign_cap: int = 0,
            seed: int = 42) -> pd.DataFrame:

    print(f"Loading {input_csv} ...")
    df = pd.read_csv(input_csv)
    feat_cols = _feature_cols(df)
    rng = np.random.default_rng(seed)

    counts = df["attack_label"].value_counts()
    print(f"\nOriginal distribution ({len(df):,} rows):")
    for label, cnt in counts.items():
        flag = " [AUGMENTING]" if label != "BENIGN" and cnt < threshold else ""
        print(f"  {label:<35s} {cnt:>6,}{flag}")

    augmented_parts = []

    for label in counts.index:
        rows = df[df["attack_label"] == label]
        if label == "BENIGN":
            augmented_parts.append(rows)
            continue

        n_have = len(rows)
        if n_have >= threshold:
            augmented_parts.append(rows)
            continue

        n_need = target_min - n_have
        X = rows[feat_cols].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if n_have >= 5:
            print(f"  SMOTE  {label:<33s}: +{n_need:,} samples (had {n_have})")
            syn_X = _smote_interpolate(X, n_need, rng)
        else:
            print(f"  Noise  {label:<33s}: +{n_need:,} samples (had {n_have}, using gaussian)")
            syn_X = _gaussian_augment(X, n_need, rng, sigma_pct=0.15)

        syn_df = pd.DataFrame(syn_X, columns=feat_cols)
        # Fill non-feature columns with placeholder values from the class median row
        for col in df.columns:
            if col not in feat_cols and col != "attack_label":
                syn_df[col] = rows[col].iloc[0] if col in rows.columns else ""
        syn_df["attack_label"] = label

        # Restore original column order
        syn_df = syn_df[[c for c in df.columns if c in syn_df.columns]]
        augmented_parts.append(rows)
        augmented_parts.append(syn_df)

    result = pd.concat(augmented_parts, ignore_index=True)

    # Balance benign vs total attacks
    total_attacks = len(result[result["attack_label"] != "BENIGN"])
    benign_rows   = result[result["attack_label"] == "BENIGN"]
    cap = benign_cap if benign_cap > 0 else total_attacks
    if len(benign_rows) > cap:
        benign_rows = benign_rows.sample(n=cap, random_state=seed)
        result = pd.concat(
            [benign_rows, result[result["attack_label"] != "BENIGN"]],
            ignore_index=True,
        )

    # Shuffle
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)

    output_csv.parent.mkdir(exist_ok=True)
    result.to_csv(output_csv, index=False)

    print(f"\nAugmented distribution ({len(result):,} rows):")
    new_counts = result["attack_label"].value_counts()
    for label, cnt in new_counts.items():
        print(f"  {label:<35s} {cnt:>6,}")

    print(f"\nSaved -> {output_csv}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment CICIDS dataset minority classes")
    parser.add_argument("--input",     default=str(INPUT_CSV),  help="Input CSV path")
    parser.add_argument("--output",    default=str(OUTPUT_CSV), help="Output CSV path")
    parser.add_argument("--target",    type=int, default=TARGET_MIN,
                        help=f"Target minimum samples per attack class (default {TARGET_MIN})")
    parser.add_argument("--threshold", type=int, default=AUGMENT_THRESHOLD,
                        help=f"Only augment classes below this count (default {AUGMENT_THRESHOLD})")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    augment(
        Path(args.input), Path(args.output),
        target_min=args.target,
        threshold=args.threshold,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
