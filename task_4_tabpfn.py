"""Task 4 (Track B): TabPFN 3.5 tabular foundation model on PhysioNet 2012.

Run from the repository root:
    python task_4_tabpfn.py                                              # full 10-fold run (GPU recommended)
    python task_4_tabpfn.py --folds 1 --max-train-rows 500 --n-estimators 1 --output /tmp/smoke.json --preds-output /tmp/smoke_preds.npz

Protocol (identical to Tasks 1 - 3):
    - 10 stratified outer folds: StratifiedKFold(10, shuffle=True, random_state=42) on task0_tabular_dataset.npz.
    - Outer fold k: test = fold k, val = fold (k + 1) % 10, train = the 8 other folds (9,600 patients).
    - No gradient training and no test leakage: TabPFN uses the 8 training folds as in-context examples
      and predicts validation and test probabilities in a forward pass.
    - Saves output/task4_tabpfn.json (Task 4 schema) and output/task4_tabpfn_preds.npz (val/test probs + indices
      matching Tasks 2 and 3, ready for Track C ensembling).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tabpfn
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

EXTRACT_DIR = Path("extracts")
OUTPUT_DIR = Path("output")
RANDOM_STATE = 42
N_FOLDS = 10

BASELINES = {
    "task1_logreg_tuned": OUTPUT_DIR / "task1_logreg.json",
    "task2_resnet_tuned": OUTPUT_DIR / "task2_resnet.json",
    "task3_xgboost_tuned": OUTPUT_DIR / "task3_xgboost.json",
}


# ----------------------------------------------------------------------------------------------
# Helpers (identical protocol & metric helpers to Tasks 1 - 3)
# ----------------------------------------------------------------------------------------------
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def pr_auc(y_true, scores):
    return float(average_precision_score(y_true, scores))


def get_split(folds, k):
    val_k = (k + 1) % len(folds)
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j not in (k, val_k)])
    return train_idx, folds[val_k], folds[k]


def summarise(scores):
    s = np.asarray(scores, dtype=float)
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    return {"test_pr_auc": [float(v) for v in s], "mean": float(s.mean()), "std": std}


def paired_summary(scores, reference):
    d = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean": float(d.mean()), "std": std, "folds_won": int((d > 0).sum())}


def load_tuned_scores(path):
    path = Path(path)
    if not path.exists():
        print(f"{path} not found: this comparison is skipped.", flush=True)
        return None
    return json.loads(path.read_text())["tuned"]["test_pr_auc"]


def stratified_subsample(X, y, max_rows, seed):
    """Stratified subsample of (X, y) to at most max_rows (train-only, for smoke tests or context ablations).

    Nested: for a fixed seed, the subsample of size n is contained in every subsample of size m > n (one fixed
    permutation of each class, then a prefix), so a context-size curve varies only the size, not the patients drawn.
    """
    if max_rows is None or len(y) <= max_rows:
        return X, y
    rng = np.random.default_rng(seed)
    pos_perm = rng.permutation(np.where(y == 1)[0])
    neg_perm = rng.permutation(np.where(y == 0)[0])
    n_pos = max(1, min(len(pos_perm), int(round(max_rows * y.mean()))))
    n_neg = max_rows - n_pos
    chosen = np.sort(np.concatenate([pos_perm[:n_pos], neg_perm[:n_neg]]))   # keep the original row order
    return X[chosen], y[chosen]


def predict_proba_batched(clf, X, batch_size):
    """Predict positive-class probabilities in chunks to cap peak GPU memory."""
    if batch_size is None or len(X) <= batch_size:
        return clf.predict_proba(X)[:, 1].astype(np.float64)
    chunks = []
    for start in range(0, len(X), batch_size):
        chunks.append(clf.predict_proba(X[start : start + batch_size])[:, 1])
    return np.concatenate(chunks).astype(np.float64)


def run_outer_fold(X_all, y_all, folds, k, args, device):
    """Fit TabPFN on the 8 training folds of outer fold k and predict val and test folds."""
    train_idx, val_idx, test_idx = get_split(folds, k)
    X_tr, y_tr = X_all[train_idx], y_all[train_idx]
    X_va, y_va = X_all[val_idx], y_all[val_idx]
    X_te, y_te = X_all[test_idx], y_all[test_idx]

    X_tr, y_tr = stratified_subsample(X_tr, y_tr, args.max_train_rows, seed=RANDOM_STATE + k)

    n_est = "auto" if args.n_estimators == "auto" else int(args.n_estimators)
    clf = TabPFNClassifier(
        n_estimators=n_est,
        device=device,
        fit_mode=args.fit_mode,
        memory_saving_mode=args.memory_saving_mode,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
        random_state=RANDOM_STATE + k,
    )

    t0 = time.time()
    clf.fit(X_tr, y_tr)
    fit_seconds = time.time() - t0

    t1 = time.time()
    val_probs = predict_proba_batched(clf, X_va, args.predict_batch_size)
    test_probs = predict_proba_batched(clf, X_te, args.predict_batch_size)
    predict_seconds = time.time() - t1

    val_score = pr_auc(y_va, val_probs)
    test_score = pr_auc(y_te, test_probs)

    if device == "cuda":
        del clf
        torch.cuda.empty_cache()

    fold_result = {
        "fold": k,
        "config": {
            "n_estimators": n_est,
            "n_train_rows": int(len(y_tr)),
            "fit_mode": args.fit_mode,
        },
        "val_pr_auc": val_score,
        "test_pr_auc": test_score,
        "fit_seconds": round(fit_seconds, 2),
        "predict_seconds": round(predict_seconds, 2),
    }
    predictions = {
        "val_idx": val_idx,
        "val_probs": val_probs,
        "test_idx": test_idx,
        "test_probs": test_probs,
    }
    return fold_result, predictions


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Task 4 (Track B): TabPFN 3.5 10-fold CV")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of outer folds to run (default: 10)")
    parser.add_argument("--n-estimators", type=str, default="auto",
                        help="TabPFN n_estimators ('auto' or integer, e.g. 1 for smoke test, 8 for default)")
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="Optional stratified cap on training context rows (default: None = full 9,600)")
    parser.add_argument("--predict-batch-size", type=int, default=None,
                        help="Optional test/val batch size for predict_proba (default: None = full fold)")
    parser.add_argument("--fit-mode", type=str, default="fit_preprocessors",
                        choices=["low_memory", "fit_preprocessors", "fit_with_cache", "batched"],
                        help="TabPFN fit_mode (default: fit_preprocessors)")
    parser.add_argument("--memory-saving-mode", type=str, default="auto",
                        help="TabPFN memory_saving_mode (default: auto)")
    parser.add_argument("--ignore-pretraining-limits", action="store_true",
                        help="Pass ignore_pretraining_limits=True to TabPFNClassifier")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task4_tabpfn.json",
                        help="Output JSON path")
    parser.add_argument("--preds-output", type=Path, default=OUTPUT_DIR / "task4_tabpfn_preds.npz",
                        help="Output NPZ path for per-fold val/test probabilities (for Track C ensembling)")
    args = parser.parse_args()

    t_start = time.time()
    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"tabpfn {getattr(tabpfn, '__version__', 'unknown')} | torch {torch.__version__} | "
          f"device: {device} ({gpu_name})", flush=True)
    print(f"Config: folds={args.folds}/{N_FOLDS}, n_estimators={args.n_estimators}, "
          f"max_train_rows={args.max_train_rows}, fit_mode={args.fit_mode}, seed={RANDOM_STATE}", flush=True)

    # 1. Load Task 0 tabular dataset (native NaN handling, float32 for GPU efficiency)
    data = np.load(EXTRACT_DIR / "task0_tabular_dataset.npz")
    X_all = data["X"].astype(np.float32)
    y_all = data["y"].astype(np.int64)
    patient_ids = data["ids"]
    print(f"Loaded X {X_all.shape} ({X_all.dtype}), y {y_all.shape}, "
          f"NaN frac={np.isnan(X_all).mean():.3f}, mortality={y_all.mean():.4f}", flush=True)

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = [idx for _, idx in skf.split(X_all, y_all)]

    # 2. Run outer folds
    fold_results = []
    saved_predictions = []
    for k in range(args.folds):
        t_fold = time.time()
        fold_result, predictions = run_outer_fold(X_all, y_all, folds, k, args, device)
        fold_results.append(fold_result)
        saved_predictions.append(predictions)
        print(f"[{time.time() - t_start:6.1f}s] fold {k} ({time.time() - t_fold:5.1f}s | "
              f"fit={fold_result['fit_seconds']:.1f}s, pred={fold_result['predict_seconds']:.1f}s) | "
              f"val={fold_result['val_pr_auc']:.4f} | test={fold_result['test_pr_auc']:.4f}", flush=True)

    # 3. Compare with Tasks 1 - 3 baselines on the exact same folds
    final_scores = [r["test_pr_auc"] for r in fold_results]
    paired_diffs = {}
    for name, path in BASELINES.items():
        ref = load_tuned_scores(path)
        if ref is not None:
            paired_diffs[name] = paired_summary(final_scores, ref[: args.folds])

    total_seconds = time.time() - t_start
    fixed_config = {
        "tabpfn_version": getattr(tabpfn, "__version__", "unknown"),
        "model_path": "auto (TabPFN 3.5 default)",
        "n_estimators": args.n_estimators,
        "max_train_rows": args.max_train_rows if args.max_train_rows is not None else "all (9600)",
        "fit_mode": args.fit_mode,
        "memory_saving_mode": args.memory_saving_mode,
        "preprocessing": "none (float32 cast, native NaN handling)",
        "hardware": gpu_name,
        "total_elapsed_seconds": round(total_seconds, 2),
    }
    report = {
        "task": "task4",
        "model": "TabPFN 3.5 (Track B: pretrained tabular foundation model, in-context learning)",
        "metric": "test PR-AUC",
        "n_folds": len(fold_results),
        "seed": RANDOM_STATE,
        "split": "outer fold k = test, fold (k + 1) % 10 = validation, the 8 other folds = train",
        "fixed_config": fixed_config,
        "default_hp": {},
        "grid": {},
        "final": summarise(final_scores),
        "paired_diff_final_minus": paired_diffs,
        "folds": fold_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.output}", flush=True)

    # 4. Save per-fold val/test probabilities (same NPZ format as Tasks 2 and 3 for ensembling)
    args.preds_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.preds_output,
        val_idx=np.stack([p["val_idx"] for p in saved_predictions]),
        val_probs=np.stack([p["val_probs"] for p in saved_predictions]),
        test_idx=np.stack([p["test_idx"] for p in saved_predictions]),
        test_probs=np.stack([p["test_probs"] for p in saved_predictions]),
        y=y_all,
        ids=patient_ids,
    )
    print(f"Saved per-fold predictions to {args.preds_output}", flush=True)

    # 5. Summary
    print("\n=== Summary ===", flush=True)
    print(f"TabPFN 3.5 (final)  : {report['final']['mean']:.4f} +/- {report['final']['std']:.4f}", flush=True)
    for ref_name, diff in paired_diffs.items():
        print(f"Final - {ref_name:20s}: {diff['mean']:+.4f} +/- {diff['std']:.4f} "
              f"(won {diff['folds_won']}/{args.folds} folds)", flush=True)
    print(f"Total elapsed       : {total_seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
