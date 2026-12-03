"""Task 4 (Track C), experiment 2: multi-seed ensembles of the ResNet and of XGBoost.

Question: does the gain of the ResNet + XGBoost ensemble (task_4_ensemble.py) come from combining two *different*
models, or just from averaging several models? To answer it, each model is retrained with several seeds.

Run from the repository root:
    python task_4_multiseed.py                                               # full run (10 folds x 10 seeds x 2 models)
    python task_4_multiseed.py --folds 1 --seeds 2 --epochs 2 --rounds 20    # smoke test
    python task_4_multiseed.py --analyse-only                                # redo the analysis from the saved predictions

Protocol (nothing new is selected, nothing looks at the test fold):
    - same outer folds and get_split as Tasks 1 - 3;
    - in outer fold k, each model uses the (lr, weight_decay) that Task 2 / Task 3 selected on the validation
      fold k+1 (read from their JSON files), and is early-stopped on the same validation fold;
    - ResNet: identical to Task 2, only the seed changes (seed 42 = the Task 2 run);
    - XGBoost: the Task 3 configuration is deterministic (seeds give identical trees), so row / column subsampling
      (subsample = colsample_bytree = 0.8) is switched on to make the seed matter: this is a *changed* member,
      its single-seed score is reported against Task 3;
    - the seeds and their order are fixed in advance; all ensembles are unweighted means of probabilities.

Final model of this experiment (fixed before running it):
    mean( mean of the 10 ResNet seeds , mean of the 10 stochastic-XGBoost seeds )   (equal weight per model family)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

EXTRACT_DIR = Path("extracts")
OUTPUT_DIR = Path("output")
RANDOM_STATE = 42
N_FOLDS = 10
FAMILIES = ("resnet", "xgboost")
TUNED_JSON = {"resnet": OUTPUT_DIR / "task2_resnet.json", "xgboost": OUTPUT_DIR / "task3_xgboost.json"}
XGB_STOCHASTIC = dict(subsample=0.8, colsample_bytree=0.8)


def seed_list(n):
    """Seed 42 first (the seed of Tasks 2 / 3), then 1, 2, ... (fixed order, never re-ordered by score)."""
    return [RANDOM_STATE] + list(range(1, n))


def preds_path(family):
    return OUTPUT_DIR / f"task4_multiseed_{family}_preds.npz"


def pr_auc(y_true, scores):
    return float(average_precision_score(y_true, scores))


def summarise(scores):
    s = np.asarray(scores, dtype=float)
    std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    return {"test_pr_auc": [float(v) for v in s], "mean": float(s.mean()), "std": std}


def paired_summary(scores, reference):
    d = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean": float(d.mean()), "std": std, "folds_won": int((d > 0).sum())}


def tuned_configs(family):
    """Per-fold (lr, weight_decay) selected on the validation fold in Task 2 / Task 3."""
    return [f["tuned"]["config"] for f in json.loads(TUNED_JSON[family].read_text())["folds"]]


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
def train_family(family, X_all, y_all, folds, n_folds, seeds, args):
    """Train `family` with every seed in every outer fold; returns the arrays saved in the npz."""
    configs = tuned_configs(family)
    task_json = json.loads(TUNED_JSON[family].read_text())
    if family == "resnet":
        import torch
        import task_2_resnet as t2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[resnet] device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
              flush=True)
    else:
        import xgboost
        import task_3_xgboost as t3
        device = t3.get_device()
        print(f"[xgboost] xgboost {xgboost.__version__}, device: {device}", flush=True)

    out = {key: [] for key in ("val_idx", "test_idx", "val_probs", "test_probs", "best_epoch", "fold_seconds")}
    t_family = time.time()
    for k in range(n_folds):
        t_fold = time.time()
        train_idx, val_idx, test_idx = t3_get_split(folds, k)
        y_tr, y_va, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]
        hp = configs[k]
        if family == "resnet":
            prep = t2.fit_preprocessor(X_all[train_idx])                       # train rows only, as in Task 2
            X_tr, X_va, X_te = (prep.transform(X_all[i]).astype(np.float32) for i in (train_idx, val_idx, test_idx))
        else:
            X_tr, X_va, X_te = X_all[train_idx], X_all[val_idx], X_all[test_idx]   # native NaN, as in Task 3

        val_p, test_p, epochs = [], [], []
        for s in seeds:
            if family == "resnet":
                model, ep, _ = t2.train_resnet(X_tr, y_tr, X_va, y_va, {**t2.ARCH_CONFIG, **hp}, args.epochs,
                                               args.patience, device, seed=s)
                val_p.append(t2.predict_proba(model, X_va, device))
                test_p.append(t2.predict_proba(model, X_te, device))
            else:
                config = {**t3.FIXED_CONFIG, **XGB_STOCHASTIC, **hp}
                model, ep, _ = t3.train_xgboost(X_tr, y_tr, X_va, y_va, config, args.rounds, args.xgb_patience,
                                                device, seed=s)
                val_p.append(t3.predict_proba(model, X_va))
                test_p.append(t3.predict_proba(model, X_te))
            epochs.append(int(ep))

        out["val_idx"].append(val_idx)
        out["test_idx"].append(test_idx)
        out["val_probs"].append(np.stack(val_p))     # (n_seeds, n_val)
        out["test_probs"].append(np.stack(test_p))
        out["best_epoch"].append(epochs)
        out["fold_seconds"].append(time.time() - t_fold)

        singles = [pr_auc(y_te, p) for p in test_p]
        ens = pr_auc(y_te, np.mean(test_p, axis=0))
        ref = task_json["tuned"]["test_pr_auc"][k]
        print(f"[{time.time() - t_family:6.1f}s] {family} fold {k} ({time.time() - t_fold:5.1f}s) | "
              f"seed {seeds[0]} test={singles[0]:.4f} (task {'2' if family == 'resnet' else '3'} tuned={ref:.4f}) | "
              f"single seeds {np.mean(singles):.4f} +/- {np.std(singles, ddof=1) if len(singles) > 1 else 0:.4f} | "
              f"{len(seeds)}-seed ensemble test={ens:.4f} | lr={hp['lr']:.3g} wd={hp['weight_decay']:.3g}",
              flush=True)

    arrays = {key: np.asarray(v) for key, v in out.items()}
    arrays.update(seeds=np.asarray(seeds), y=y_all, total_seconds=np.asarray(time.time() - t_family),
                  device=np.asarray(str(device)))
    return arrays


def t3_get_split(folds, k):
    """get_split of Tasks 1 - 3."""
    val_k = (k + 1) % len(folds)
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j not in (k, val_k)])
    return train_idx, folds[val_k], folds[k]


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------
def analyse(args):
    P = {f: dict(np.load(preds_path(f))) for f in FAMILIES}
    r, x = P["resnet"], P["xgboost"]
    assert np.array_equal(r["test_idx"], x["test_idx"]) and np.array_equal(r["val_idx"], x["val_idx"])
    assert np.array_equal(r["seeds"], x["seeds"])
    y = r["y"]
    n_folds, n_seeds = r["test_probs"].shape[:2]
    seeds = r["seeds"].tolist()

    def score(fn, split="test"):
        """Per-fold PR-AUC of fn(resnet_probs (S, n), xgb_probs (S, n)) -> (n,) on the val or test fold."""
        return [pr_auc(y[r[f"{split}_idx"][k]], fn(r[f"{split}_probs"][k], x[f"{split}_probs"][k]))
                for k in range(n_folds)]

    def combined(m_r, m_x):
        """Equal weight per family: mean(mean of the first m_r ResNet seeds, mean of the first m_x XGB seeds)."""
        return lambda R, X: 0.5 * (R[:m_r].mean(0) + X[:m_x].mean(0))

    final_test = score(combined(n_seeds, n_seeds))
    final_val = score(combined(n_seeds, n_seeds), "val")
    resnet_ens = score(lambda R, X: R.mean(0))
    xgb_ens = score(lambda R, X: X.mean(0))
    xgb_single = score(lambda R, X: X[0])        # stochastic XGBoost, seed 42
    resnet_single = score(lambda R, X: R[0])     # ResNet seed 42 (should reproduce Task 2)

    # seed noise vs fold noise: test PR-AUC of every single seed, (n_folds, n_seeds)
    single = {name: np.array([[pr_auc(y[r["test_idx"][k]], probs[k][s]) for s in range(n_seeds)]
                              for k in range(n_folds)]) for name, probs in (("resnet", r["test_probs"]),
                                                                            ("xgboost", x["test_probs"]))}
    seed_noise = {name: {"mean_single_seed": float(a.mean()),
                         "within_fold_std_over_seeds": float(a.std(axis=1, ddof=1).mean()) if n_seeds > 1 else 0.0,
                         "between_fold_std_of_seed_mean": float(a.mean(1).std(ddof=1)) if n_folds > 1 else 0.0}
                  for name, a in single.items()}

    # ensemble-size curve (first m seeds, fixed order)
    curve = {"n_seeds": list(range(1, n_seeds + 1)),
             "resnet": [float(np.mean(score(lambda R, X, m=m: R[:m].mean(0)))) for m in range(1, n_seeds + 1)],
             "xgboost": [float(np.mean(score(lambda R, X, m=m: X[:m].mean(0)))) for m in range(1, n_seeds + 1)],
             "resnet_plus_xgboost": [float(np.mean(score(combined(m, m)))) for m in range(1, n_seeds + 1)]}

    # compute-matched comparisons: same number of trained models, one family vs both
    matched = {}
    for budget in sorted({2, n_seeds} - {1}):
        if budget > n_seeds:
            continue
        half = budget // 2
        one_r = score(lambda R, X, b=budget: R[:b].mean(0))
        one_x = score(lambda R, X, b=budget: X[:b].mean(0))
        mixed = score(combined(half, half))
        matched[f"{budget}_models"] = {
            f"resnet_x{budget}": summarise(one_r), f"xgboost_x{budget}": summarise(one_x),
            f"resnet_x{half}+xgboost_x{half}": summarise(mixed),
            "paired_diff_mixed_minus_resnet": paired_summary(mixed, one_r),
            "paired_diff_mixed_minus_xgboost": paired_summary(mixed, one_x)}

    baselines = {"task1_logreg_tuned": OUTPUT_DIR / "task1_logreg.json",
                 "task2_resnet_tuned": OUTPUT_DIR / "task2_resnet.json",
                 "task3_xgboost_tuned": OUTPUT_DIR / "task3_xgboost.json"}
    base = {n: json.loads(p.read_text())["tuned"]["test_pr_auc"][:n_folds] for n, p in baselines.items()}
    ens_json = OUTPUT_DIR / "task4_ensemble.json"
    if ens_json.exists():
        base["task4_ensemble_final"] = json.loads(ens_json.read_text())["final"]["test_pr_auc"][:n_folds]

    compute = {f: {"seconds": float(P[f]["total_seconds"]), "device": str(P[f]["device"]),
                   "n_models": int(n_folds * n_seeds),
                   "seconds_per_fold": [float(s) for s in P[f]["fold_seconds"]]} for f in FAMILIES}
    xgb3_seconds = 216.9   # full Task 3 run (9 HPs x 10 folds), log/task3_xgboost_35167861.out
    compute["note"] = (f"Task 3 XGBoost (single model incl. 3x3 grid): {xgb3_seconds}s. This experiment re-uses the "
                       "Task 2 / 3 HP search (not counted above) and trains n_seeds models per fold and family.")

    report = {
        "task": "task4",
        "model": f"Track C, experiment 2: mean of a {n_seeds}-seed ResNet ensemble and a {n_seeds}-seed stochastic "
                 "XGBoost ensemble (equal weight per family), per-fold HPs from Tasks 2 / 3",
        "metric": "test PR-AUC",
        "n_folds": int(n_folds),
        "seed": RANDOM_STATE,
        "split": "outer fold k = test, fold (k + 1) % 10 = validation, the 8 other folds = train",
        "fixed_config": {
            "seeds": seeds,
            "hp_source": "per-fold tuned (lr, weight_decay) of Task 2 / Task 3, selected on the validation fold",
            "resnet": "Task 2 architecture and training (epochs/patience/batch size), only the seed varies",
            "xgboost": {"task3_fixed_config_with": XGB_STOCHASTIC,
                        "reason": "Task 3 config is deterministic: different seeds give identical trees"},
            "rule": "unweighted mean of probabilities within a family, then equal weight per family",
            "training_args": {k: v for k, v in vars(args).items() if k in ("epochs", "patience", "rounds",
                                                                            "xgb_patience")},
        },
        "default_hp": {},
        "final": summarise(final_test),
        "paired_diff_final_minus": {n: paired_summary(final_test, ref) for n, ref in base.items()},
        "ablations": {
            "resnet_seed_ensemble": {**summarise(resnet_ens),
                                     "paired_diff_minus_task2_resnet_tuned": paired_summary(resnet_ens,
                                                                                           base["task2_resnet_tuned"])},
            "xgboost_seed_ensemble": {**summarise(xgb_ens),
                                      "paired_diff_minus_task3_xgboost_tuned": paired_summary(
                                          xgb_ens, base["task3_xgboost_tuned"])},
            "xgboost_stochastic_single_seed42": {**summarise(xgb_single),
                                                 "paired_diff_minus_task3_xgboost_tuned": paired_summary(
                                                     xgb_single, base["task3_xgboost_tuned"])},
            "resnet_single_seed42_vs_task2": {**summarise(resnet_single),
                                              "max_abs_diff_to_task2": float(np.max(np.abs(
                                                  np.asarray(resnet_single) - base["task2_resnet_tuned"])))},
            "seed_noise": seed_noise,
            "ensemble_size_curve_mean_test_pr_auc": curve,
            "compute_matched": matched,
        },
        "compute": compute,
        "folds": [{"fold": k, "config": {"resnet_hp": tuned_configs("resnet")[k],
                                         "xgboost_hp": tuned_configs("xgboost")[k], "seeds": seeds},
                   "val_pr_auc": final_val[k], "test_pr_auc": final_test[k],
                   "resnet_seed_ensemble_test": resnet_ens[k], "xgboost_seed_ensemble_test": xgb_ens[k]}
                  for k in range(n_folds)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.output}", flush=True)
    try:
        save_figure(args.figure, curve, base)
        print(f"Saved figure to {args.figure}", flush=True)
    except ImportError:
        print("matplotlib not available: figure skipped", flush=True)

    a = report["ablations"]
    print("\n=== Summary ===", flush=True)
    print(f"Final (ResNet x{n_seeds} + XGB x{n_seeds}): {report['final']['mean']:.4f} +/- {report['final']['std']:.4f}")
    for n, d in report["paired_diff_final_minus"].items():
        print(f"  final - {n:22s}: {d['mean']:+.4f} +/- {d['std']:.4f} (won {d['folds_won']}/{n_folds})")
    for name, key, ref in (("ResNet seed ensemble", "resnet_seed_ensemble", "paired_diff_minus_task2_resnet_tuned"),
                           ("XGB seed ensemble", "xgboost_seed_ensemble", "paired_diff_minus_task3_xgboost_tuned"),
                           ("XGB stochastic seed 42", "xgboost_stochastic_single_seed42",
                            "paired_diff_minus_task3_xgboost_tuned")):
        d = a[key][ref]
        print(f"{name:24s}: {a[key]['mean']:.4f} +/- {a[key]['std']:.4f} | vs single tuned "
              f"{d['mean']:+.4f} +/- {d['std']:.4f} (won {d['folds_won']}/{n_folds})")
    print(f"ResNet seed 42 vs Task 2: max |diff| = {a['resnet_single_seed42_vs_task2']['max_abs_diff_to_task2']:.2e}")
    for name, s in seed_noise.items():
        print(f"Seed noise {name:8s}: within-fold std over seeds {s['within_fold_std_over_seeds']:.4f} | "
              f"between-fold std {s['between_fold_std_of_seed_mean']:.4f}")
    for budget, d in matched.items():
        print(f"Compute-matched ({budget}): " + " | ".join(f"{k} {v['mean']:.4f}" for k, v in d.items()
                                                       if "test_pr_auc" in v)
              + f" | mixed-resnet {d['paired_diff_mixed_minus_resnet']['mean']:+.4f} "
                f"(won {d['paired_diff_mixed_minus_resnet']['folds_won']}), mixed-xgb "
                f"{d['paired_diff_mixed_minus_xgboost']['mean']:+.4f} "
                f"(won {d['paired_diff_mixed_minus_xgboost']['folds_won']})")
    print("Compute: " + ", ".join(f"{f} {compute[f]['seconds']:.0f}s on {compute[f]['device']}" for f in FAMILIES))


def save_figure(path, curve, base):
    """Mean test PR-AUC vs number of seeds per family, with the single tuned models as reference lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    m = curve["n_seeds"]
    for key, label, c in (("resnet", "ResNet seeds", "C0"), ("xgboost", "stochastic XGBoost seeds", "C1"),
                          ("resnet_plus_xgboost", "ResNet + XGBoost (m seeds each)", "C3")):
        ax.plot(m, curve[key], marker="o", ms=3, color=c, label=label)
    for key, label, ls in (("task2_resnet_tuned", "Task 2 ResNet", ":"), ("task3_xgboost_tuned", "Task 3 XGBoost", "--"),
                           ("task4_ensemble_final", "Exp. 1 ensemble", "-.")):
        if key in base:
            ax.axhline(np.mean(base[key]), color="0.5", ls=ls, lw=1, label=label)
    ax.set_xlabel("seeds per model family (m)")
    ax.set_ylabel("mean test PR-AUC (10 folds)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Task 4 experiment 2: multi-seed ResNet / XGBoost ensembles")
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES), help="Families to train")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of outer folds to run (default: 10)")
    parser.add_argument("--seeds", type=int, default=10, help="Seeds per model (default: 10: 42, 1, ..., 9)")
    parser.add_argument("--epochs", type=int, default=200, help="ResNet max epochs (Task 2: 200)")
    parser.add_argument("--patience", type=int, default=15, help="ResNet early-stopping patience (Task 2: 15)")
    parser.add_argument("--rounds", type=int, default=1000, help="XGBoost max trees (Task 3: 1000)")
    parser.add_argument("--xgb-patience", type=int, default=50, help="XGBoost early-stopping patience (Task 3: 50)")
    parser.add_argument("--analyse-only", action="store_true", help="Skip training, analyse the saved predictions")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task4_multiseed.json")
    parser.add_argument("--figure", type=Path, default=OUTPUT_DIR / "task4_multiseed_seeds.png")
    args = parser.parse_args()
    t_start = time.time()

    if not args.analyse_only:
        data = np.load(EXTRACT_DIR / "task0_tabular_dataset.npz")
        X_all, y_all, ids = data["X"], data["y"], data["ids"]
        folds = [idx for _, idx in StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X_all, y_all)]
        seeds = seed_list(args.seeds)
        print(f"Config: folds={args.folds}/{N_FOLDS}, seeds={seeds}, models={args.models}, "
              f"resnet epochs/patience={args.epochs}/{args.patience}, "
              f"xgb rounds/patience={args.rounds}/{args.xgb_patience}, xgb stochastic={XGB_STOCHASTIC}", flush=True)
        for family in args.models:
            arrays = train_family(family, X_all, y_all, folds, args.folds, seeds, args)
            preds_path(family).parent.mkdir(parents=True, exist_ok=True)
            np.savez(preds_path(family), ids=ids, **arrays)
            print(f"Saved {preds_path(family)} ({float(arrays['total_seconds']):.1f}s)", flush=True)

    if all(preds_path(f).exists() for f in FAMILIES):
        analyse(args)
    else:
        print("Predictions of both families are needed for the analysis: skipped", flush=True)
    print(f"Total elapsed: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
