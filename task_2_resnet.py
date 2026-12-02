"""Task 2: Tabular ResNet (Gorishniy et al., NeurIPS 2021) on PhysioNet 2012.

Run from the repository root:
    python task_2_resnet.py                         # full 10-fold run
    python task_2_resnet.py --folds 2 --epochs 1    # quick smoke test
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rtdl_revisiting_models import ResNet
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXTRACT_DIR = Path("extracts")
OUTPUT_DIR = Path("output")
RANDOM_STATE = 42
N_FOLDS = 10
BATCH_SIZE = 256

ARCH_CONFIG = dict(
    n_blocks=2,
    d_block=192,
    d_hidden_multiplier=2.0,
    dropout1=0.3,
    dropout2=0.0,
)
DEFAULT_HP = dict(lr=3e-4, weight_decay=1e-5)
FACTORS = (0.5, 1.0, 2.0)


# Helpers (same as in task_2.ipynb)
def pr_auc(y_true, scores):
    return average_precision_score(y_true, scores)


def get_split(folds, k): # folds is now an argument 
    """Index arrays (train, val, test) of outer fold k."""
    val_k = (k + 1) % len(folds)
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j not in (k, val_k)])
    return train_idx, folds[val_k], folds[k]


def fit_preprocessor(X_train):
    """Median imputation + standardisation, fitted on training rows only."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    ).fit(X_train)


def build_resnet(d_in, config):
    return ResNet(
        d_in=d_in,
        d_out=1,
        n_blocks=config["n_blocks"],
        d_block=config["d_block"],
        d_hidden=None,
        d_hidden_multiplier=config["d_hidden_multiplier"],
        dropout1=config["dropout1"],
        dropout2=config["dropout2"],
    )


@torch.no_grad()
def predict_proba(model, X, device, batch_size=8192): # device is now an argument instead of a global variable
    """Probability of death for each row of X (numpy array), shape (n,)."""
    model.eval()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    logits = torch.cat([model(X_t[i : i + batch_size]).squeeze(-1) for i in range(0, len(X_t), batch_size)])
    return torch.sigmoid(logits).cpu().numpy()


def train_resnet(X_train, y_train, X_val, y_val, config, n_epochs, patience, device, batch_size=BATCH_SIZE, seed=RANDOM_STATE):
    # device is now an argument
    """Train a ResNet with AdamW and early stopping on validation PR-AUC.

    Returns (model, best_epoch, best_val_pr_auc).
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    model = build_resnet(X_train.shape[1], config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    X_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)

    best = {"score": -math.inf, "epoch": -1, "state": None}
    for epoch in range(n_epochs):
        model.train()
        order = torch.as_tensor(rng.permutation(len(X_t)), device=device)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(X_t[batch]).squeeze(-1), y_t[batch])
            loss.backward()
            optimizer.step()

        score = pr_auc(y_val, predict_proba(model, X_val, device))
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= patience:
            break

    model.load_state_dict(best["state"])
    model.eval()
    return model, best["epoch"], best["score"]


def make_grid(default_hp, factors=FACTORS):
    """3 x 3 grid of (lr, weight_decay) around the default values."""
    return [
        dict(lr=default_hp["lr"] * a, weight_decay=default_hp["weight_decay"] * b)
        for a in factors
        for b in factors
    ]


def summarise(scores):
    """Per-fold scores -> dict with list, mean and std (ddof=1)."""
    s = np.asarray(scores, dtype=float)
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    return {"test_pr_auc": [float(v) for v in s], "mean": float(s.mean()), "std": std}


def paired_summary(scores, reference):
    """Paired difference `scores - reference` over folds: mean, std and folds won."""
    d = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean": float(d.mean()), "std": std, "folds_won": int((d > 0).sum())}


def make_report(fold_results, task, model, default_hp, fixed_config=None, references=None):
    """JSON report structure shared by Tasks 1 - 3."""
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
        "paired_diff_tuned_minus": {
            "default": paired_summary(tuned_scores, default_scores),
            **{name: paired_summary(tuned_scores, ref) for name, ref in (references or {}).items()},
        },
        "folds": fold_results,
    }


def load_tuned_scores(path):
    """Per-fold test PR-AUC of the tuned model of a previous task, or None."""
    path = Path(path)
    if not path.exists():
        print(f"{path} not found: this comparison is skipped.", flush=True)
        return None
    return json.loads(path.read_text())["tuned"]["test_pr_auc"]


def main(): # Added argparse to make it easier to run on cluster & smoke-test
    parser = argparse.ArgumentParser(description="Task 2: Tabular ResNet 10-fold CV")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of outer folds to run (default: 10)")
    parser.add_argument("--epochs", type=int, default=200, help="Max epochs per training run (default: 200)")
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience in epochs (default: 15)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task2_resnet.json", help="Output JSON path")
    parser.add_argument(
        "--preds-output",
        type=Path,
        default=OUTPUT_DIR / "task2_resnet_preds.npz",
        help="Output NPZ path for per-fold val/test probabilities (for Task 4 ensembling)",
    )
    args = parser.parse_args()

    t_start = time.time()
    # From notebook device selection
    # GPU name & run-config logging
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"Config: folds={args.folds}/{N_FOLDS}, max_epochs={args.epochs}, "
        f"patience={args.patience}, batch_size={BATCH_SIZE}, seed={RANDOM_STATE}",
        flush=True,
    )

    # 1. (from notebook) Load dataset and build the shared 10 stratified folds
    data = np.load(EXTRACT_DIR / "task0_tabular_dataset.npz")
    X_all = data["X"]
    y_all = data["y"]
    patient_ids = data["ids"]
    print(
        f"Loaded X {X_all.shape}, y {y_all.shape}, "
        f"NaN frac={np.isnan(X_all).mean():.3f}, mortality={y_all.mean():.4f}",
        flush=True,
    )

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = [idx for _, idx in skf.split(X_all, y_all)]
    hp_grid = make_grid(DEFAULT_HP)

    # 2. (from notebook Sec. 4) Run outer folds sequentially
    fold_results = []
    # (new) Buffers to save per-fold tuned predictions for Task 4 ensembling
    saved_val_idx = []
    saved_val_probs = []
    saved_test_idx = []
    saved_test_probs = []

    for k in range(args.folds):
        t_fold = time.time()
        # (from notebook) Split fold k and fit preprocessing on train only
        train_idx, val_idx, test_idx = get_split(folds, k)

        prep = fit_preprocessor(X_all[train_idx])
        X_tr = prep.transform(X_all[train_idx]).astype(np.float32)
        X_va = prep.transform(X_all[val_idx]).astype(np.float32)
        X_te = prep.transform(X_all[test_idx]).astype(np.float32)
        y_tr, y_va, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]

        # (from notebook) Train all 9 (lr, weight_decay) combinations
        grid_runs = []
        best_val_probs = None   # (new) keep probabilities of the winning val model
        best_test_probs = None  # similar
        best_val_score = -math.inf

        for hp in hp_grid:
            config = {**ARCH_CONFIG, **hp}
            model, best_epoch, val_score = train_resnet(
                X_tr, y_tr, X_va, y_va,
                config=config,
                n_epochs=args.epochs,
                patience=args.patience,
                device=device,
                batch_size=BATCH_SIZE,
                seed=RANDOM_STATE,
            )
            val_probs = predict_proba(model, X_va, device)   # [NEW] saved for Task 4
            test_probs = predict_proba(model, X_te, device)  # [FROM NOTEBOOK Sec. 4]
            test_score = pr_auc(y_te, test_probs)

            run_info = {
                "config": hp,
                "best_epoch": int(best_epoch),
                "val_pr_auc": float(val_score),
                "test_pr_auc": float(test_score),
            }
            grid_runs.append(run_info)

            # (new) Update stored predictions if this HP config has the best val PR-AUC
            if val_score > best_val_score:
                best_val_score = val_score
                best_val_probs = val_probs
                best_test_probs = test_probs

        # (new) Select default and tuned (on validation fold only)
        default_res = next(r for r in grid_runs if r["config"] == DEFAULT_HP)
        tuned_res = max(grid_runs, key=lambda r: r["val_pr_auc"])

        fold_results.append(
            {
                "fold": k,
                "default": default_res,
                "tuned": tuned_res,
                "grid_results": [
                    {key: r[key] for key in ("config", "best_epoch", "val_pr_auc")}
                    for r in grid_runs
                ],
            }
        )
        # (new) Record this fold's winning val/test predictions
        saved_val_idx.append(val_idx)
        saved_val_probs.append(best_val_probs)
        saved_test_idx.append(test_idx)
        saved_test_probs.append(best_test_probs)

        # (new) Per-fold progress logging for the Slurm log file
        print(
            f"[{time.time() - t_start:6.1f}s] fold {k} ({time.time() - t_fold:5.1f}s) | "
            f"default test={default_res['test_pr_auc']:.4f} (ep {default_res['best_epoch']}) | "
            f"tuned test={tuned_res['test_pr_auc']:.4f} (val={tuned_res['val_pr_auc']:.4f}, "
            f"ep {tuned_res['best_epoch']}, lr={tuned_res['config']['lr']:.1e}, "
            f"wd={tuned_res['config']['weight_decay']:.1e})",
            flush=True,
        )

    # 3. (From notebook) Compare with Task 1 and build shared JSON report
    task1_scores = load_tuned_scores(OUTPUT_DIR / "task1_logreg.json")
    references = {"task1_logreg_tuned": task1_scores[: args.folds]} if task1_scores is not None else None

    # (new) Include training settings in fixed_config (matches task1_logreg.json)
    fixed_config = {
        **ARCH_CONFIG,
        "batch_size": BATCH_SIZE,
        "n_epochs": args.epochs,
        "patience": args.patience,
        "preprocessing": "median imputation + standardisation",
    }
    report = make_report(
        fold_results,
        task="task2",
        model="ResNet (rtdl_revisiting_models, AdamW, early stopping)",
        default_hp=DEFAULT_HP,
        fixed_config=fixed_config,
        references=references,
    )

    # (new) Write JSON report to disk
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.output}", flush=True)

    # 4. (new) Save per-fold tuned val/test probabilities for Task 4 ensembling
    args.preds_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.preds_output,
        val_idx=np.stack(saved_val_idx),
        val_probs=np.stack(saved_val_probs),
        test_idx=np.stack(saved_test_idx),
        test_probs=np.stack(saved_test_probs),
        y=y_all,
        ids=patient_ids,
    )
    print(f"Saved per-fold predictions to {args.preds_output}", flush=True)

    # 5. (new) Print final summary to the Slurm log
    print("\n=== Summary ===", flush=True)
    print(
        f"Default ResNet : {report['default']['mean']:.4f} +/- {report['default']['std']:.4f}",
        flush=True,
    )
    print(
        f"Tuned ResNet   : {report['tuned']['mean']:.4f} +/- {report['tuned']['std']:.4f}",
        flush=True,
    )
    for ref_name, diff in report["paired_diff_tuned_minus"].items():
        print(
            f"Tuned - {ref_name:18s}: {diff['mean']:+.4f} +/- {diff['std']:.4f} "
            f"(won {diff['folds_won']}/{args.folds} folds)",
            flush=True,
        )
    print(f"Total elapsed  : {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
