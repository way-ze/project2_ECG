"""Task 3: Gradient boosted trees (XGBoost) on PhysioNet 2012.

Run from the repository root:
    python task_3_xgboost.py                                    # full 10-fold run
    python task_3_xgboost.py --folds 2 --rounds 20 --patience 5 # quick smoke test

How much of the code was adapted (compared with task_3.ipynb):
    (notebook)  copied unchanged from the notebook
    (adapted)   notebook code with a small change (reason given next to it)
    (new)       written for this script
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

# (notebook)
warnings.filterwarnings("ignore", message=".*mismatched devices.*")  

EXTRACT_DIR = Path("extracts")
OUTPUT_DIR = Path("output")
RANDOM_STATE = 42
N_FOLDS = 10

# (notebook) fixed tree parameters (XGBoost defaults) and the two tuned hyper-parameters
FIXED_CONFIG = dict(max_depth=6, min_child_weight=1, subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0)
DEFAULT_HP = dict(lr=0.3, weight_decay=1.0)
FACTORS = (0.5, 1.0, 2.0)


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def get_device():
    """(adapted) Same rule as the notebook (cuda if torch sees a GPU, else cpu), but returned instead of a global."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def pr_auc(y_true, scores):
    """(notebook)"""
    return average_precision_score(y_true, scores)


def get_split(folds, k):
    """(adapted) Index arrays (train, val, test) of outer fold k. `folds` is an argument instead of a global."""
    val_k = (k + 1) % len(folds)
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j not in (k, val_k)])
    return train_idx, folds[val_k], folds[k]


def make_xgb(config, n_rounds, patience, device, seed=0):
    """(adapted) An XGBClassifier for `config`. NaN are handled natively. `device` is an argument instead of a global."""
    return xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device=device,
        n_estimators=n_rounds, early_stopping_rounds=patience, random_state=seed,
        learning_rate=config["lr"], reg_lambda=config["weight_decay"],
        max_depth=config["max_depth"], min_child_weight=config["min_child_weight"],
        subsample=config["subsample"], colsample_bytree=config["colsample_bytree"], reg_alpha=config["reg_alpha"],
    )


def predict_proba(model, X):
    """(notebook) Probability of death for each row of X (numpy array, with NaN), shape (n,)."""
    return model.predict_proba(X)[:, 1]


def train_xgboost(X_train, y_train, X_val, y_val, config, n_rounds, patience, device, seed=0):
    """(adapted) Train XGBoost with early stopping on the validation PR-AUC (`device` passed through).

    Returns (model, best_round, best_val_pr_auc).
    """
    model = make_xgb(config, n_rounds, patience, device, seed)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)       # early stopping on the (last) eval_set
    return model, int(model.best_iteration), float(pr_auc(y_val, predict_proba(model, X_val)))


def make_grid(default_hp, factors=FACTORS):
    """(notebook) The 3 x 3 grid of (lr, weight_decay) around the default values."""
    return [dict(lr=default_hp["lr"] * a, weight_decay=default_hp["weight_decay"] * b) for a in factors for b in factors]


def summarise(scores):
    """(adapted) Per-fold scores -> dict with list, mean and std (ddof=1). std = 0 for a single fold (smoke test)."""
    s = np.asarray(scores, dtype=float)
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    return {"test_pr_auc": [float(v) for v in s], "mean": float(s.mean()), "std": std}


def paired_summary(scores, reference):
    """(adapted) Paired difference `scores - reference` over folds: mean, std and folds won. std = 0 for a single fold."""
    d = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean": float(d.mean()), "std": std, "folds_won": int((d > 0).sum())}


def make_report(fold_results, task, model, default_hp, fixed_config=None, references=None):
    """(notebook) The JSON structure shared by Tasks 1 - 3. `references` maps a name to the per-fold scores of another model."""
    default_scores = [r["default"]["test_pr_auc"] for r in fold_results]
    tuned_scores = [r["tuned"]["test_pr_auc"] for r in fold_results]
    grid = fold_results[0]["grid_results"]
    return {
        "task": task,
        "model": model,
        "metric": "test PR-AUC",
        "n_folds": len(fold_results),
        "seed": RANDOM_STATE,
        "split": "outer fold k = test, fold (k + 1) % 10 = validation, the 8 other folds = train",
        "fixed_config": fixed_config or {},
        "default_hp": default_hp,
        "grid": {name: sorted({g["config"][name] for g in grid}) for name in ("lr", "weight_decay")},
        "default": summarise(default_scores),
        "tuned": summarise(tuned_scores),
        "paired_diff_tuned_minus": {"default": paired_summary(tuned_scores, default_scores),
                                    **{name: paired_summary(tuned_scores, ref) for name, ref in (references or {}).items()}},
        "folds": fold_results,
    }


def load_tuned_scores(path):
    """(notebook) Per-fold test PR-AUC of the tuned model of a previous task, or None if the file does not exist."""
    path = Path(path)
    if not path.exists():
        print(f"{path} not found: this comparison is skipped.", flush=True)
        return None
    return json.loads(path.read_text())["tuned"]["test_pr_auc"]


def run_outer_fold(X_all, y_all, folds, k, n_rounds, patience, device, seed=RANDOM_STATE):
    """(adapted) Train the 9 configurations on outer fold k, select the best one on the validation fold.

    Same logic as the notebook. Changes: data, folds and device are arguments (no globals), and the
    val/test probabilities of the tuned model are also returned (saved for Task 4 ensembling).
    """
    train_idx, val_idx, test_idx = get_split(folds, k)
    X_tr, X_va, X_te = X_all[train_idx], X_all[val_idx], X_all[test_idx]
    y_tr, y_va, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    results = []
    best_val_score = -1.0   # (new) remember the predictions of the best model so far (for Task 4)
    for hp in make_grid(DEFAULT_HP):
        config = {**FIXED_CONFIG, **hp}
        model, best_round, val_score = train_xgboost(X_tr, y_tr, X_va, y_va, config, n_rounds, patience, device, seed=seed)

        val_probs = predict_proba(model, X_va)
        test_probs = predict_proba(model, X_te)
        results.append({"config": hp, "best_epoch": best_round, "val_pr_auc": val_score,
                        "test_pr_auc": float(pr_auc(y_te, test_probs))})

        if val_score > best_val_score:   # (new) strict ">" keeps the first best, like max() below
            best_val_score = val_score
            best_val_probs = val_probs
            best_test_probs = test_probs

    default = next(r for r in results if r["config"] == DEFAULT_HP)
    tuned = max(results, key=lambda r: r["val_pr_auc"])       # selected on the validation fold only

    fold_result = {"fold": k, "default": default, "tuned": tuned,
                   "grid_results": [{key: r[key] for key in ("config", "best_epoch", "val_pr_auc")} for r in results]}
    tuned_predictions = {"val_idx": val_idx, "val_probs": best_val_probs,
                         "test_idx": test_idx, "test_probs": best_test_probs}
    return fold_result, tuned_predictions


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    # (new) command-line options, to run the full experiment or a tiny smoke test with the same code
    parser = argparse.ArgumentParser(description="Task 3: XGBoost 10-fold CV")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of outer folds to run (default: 10)")
    parser.add_argument("--rounds", type=int, default=1000, help="Max number of trees per training run (default: 1000)")
    parser.add_argument("--patience", type=int, default=50, help="Early-stopping patience in trees (default: 50)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task3_xgboost.json", help="Output JSON path")
    parser.add_argument("--preds-output", type=Path, default=OUTPUT_DIR / "task3_xgboost_preds.npz",
                        help="Output NPZ path for per-fold val/test probabilities (for Task 4 ensembling)")
    args = parser.parse_args()

    # (new) run-configuration logging
    t_start = time.time()
    device = get_device()
    print(f"xgboost {xgb.__version__} | device: {device}", flush=True)
    print(f"Config: folds={args.folds}/{N_FOLDS}, max_rounds={args.rounds}, patience={args.patience}, seed={RANDOM_STATE}",
          flush=True)

    # 1. (similar to notebook) load the dataset (no preprocessing: XGBoost handles NaN) and build the shared folds
    data = np.load(EXTRACT_DIR / "task0_tabular_dataset.npz")
    X_all, y_all, patient_ids = data["X"], data["y"], data["ids"]
    print(f"Loaded X {X_all.shape}, y {y_all.shape}, NaN frac={np.isnan(X_all).mean():.3f}, mortality={y_all.mean():.4f}",
          flush=True)

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = [idx for _, idx in skf.split(X_all, y_all)]

    # 2. (adapted) run the outer folds one after the other, with a progress line per fold
    fold_results = []
    saved_predictions = []
    for k in range(args.folds):
        t_fold = time.time()
        fold_result, tuned_predictions = run_outer_fold(X_all, y_all, folds, k, args.rounds, args.patience, device)
        fold_results.append(fold_result)
        saved_predictions.append(tuned_predictions)

        default = fold_result["default"]
        tuned = fold_result["tuned"]
        tuned_lr = tuned["config"]["lr"]
        tuned_wd = tuned["config"]["weight_decay"]
        print(f"[{time.time() - t_start:6.1f}s] fold {k} ({time.time() - t_fold:5.1f}s) | "
              f"default test={default['test_pr_auc']:.4f} (round {default['best_epoch']}) | "
              f"tuned test={tuned['test_pr_auc']:.4f} (val={tuned['val_pr_auc']:.4f}, "
              f"round {tuned['best_epoch']}, lr={tuned_lr:.3g}, wd={tuned_wd:.3g})", flush=True)

    # 3. (adapted) compare with the tuned models of Tasks 1 and 2 (cut to the folds that were run)
    references = {}
    for name, path in (("task1_logreg_tuned", OUTPUT_DIR / "task1_logreg.json"),
                       ("task2_resnet_tuned", OUTPUT_DIR / "task2_resnet.json")):
        scores = load_tuned_scores(path)
        if scores is not None:
            references[name] = scores[: args.folds]

    # (new) training settings in fixed_config, as in task1_logreg.json / task2_resnet.json
    fixed_config = {**FIXED_CONFIG, "tree_method": "hist", "n_rounds": args.rounds, "patience": args.patience,
                    "preprocessing": "none (native NaN handling)"}
    report = make_report(fold_results, task="task3", model="XGBoost (hist, early stopping on val PR-AUC)",
                         default_hp=DEFAULT_HP, fixed_config=fixed_config, references=references)

    # (new) write the JSON report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.output}", flush=True)

    # 4. (new) save the per-fold val/test probabilities of the tuned model, for Task 4 ensembling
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

    # 5. (new) final summary for the log
    print("\n=== Summary ===", flush=True)
    print(f"Default XGBoost : {report['default']['mean']:.4f} +/- {report['default']['std']:.4f}", flush=True)
    print(f"Tuned XGBoost   : {report['tuned']['mean']:.4f} +/- {report['tuned']['std']:.4f}", flush=True)
    for ref_name, diff in report["paired_diff_tuned_minus"].items():
        print(f"Tuned - {ref_name:18s}: {diff['mean']:+.4f} +/- {diff['std']:.4f} "
              f"(won {diff['folds_won']}/{args.folds} folds)", flush=True)
    print(f"Total elapsed   : {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
