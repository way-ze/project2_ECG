"""Task 4 (Track C): leakage-free ensemble of the tuned models of Tasks 2 and 3.

Run from the repository root (needs the prediction files saved by the Task 2 / Task 3 scripts):
    python task_4_ensemble.py

Final model (fixed BEFORE looking at any test score):
    unweighted mean of the predicted probabilities of the tuned ResNet (Task 2) and the tuned XGBoost (Task 3).
    Nothing is fitted, so nothing can leak: in outer fold k each member was trained on the 8 training folds,
    early-stopped / tuned on fold k+1 and predicts fold k; the average uses only these test predictions.

Ablations (reported, never promoted to "final"):
    - single members (sanity check: must equal the scores in their JSON files);
    - rank average instead of probability average (only the ordering matters for PR-AUC);
    - a blend weight w fitted on the validation fold, to measure how optimistic the validation fold is;
    - Spearman correlation of the members' test predictions (how different are their errors?).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

OUTPUT_DIR = Path("output")
RANDOM_STATE = 42
N_FOLDS = 10

# name -> (prediction file, results file) of the ensemble members
MEMBERS = {
    "task2_resnet": (OUTPUT_DIR / "task2_resnet_preds.npz", OUTPUT_DIR / "task2_resnet.json"),
    "task3_xgboost": (OUTPUT_DIR / "task3_xgboost_preds.npz", OUTPUT_DIR / "task3_xgboost.json"),
}
BASELINES = {
    "task1_logreg_tuned": OUTPUT_DIR / "task1_logreg.json",
    "task2_resnet_tuned": OUTPUT_DIR / "task2_resnet.json",
    "task3_xgboost_tuned": OUTPUT_DIR / "task3_xgboost.json",
}
# Wall-clock time of the full runs of the members (from "Total elapsed" in their slurm logs)
MEMBER_COST = {
    "task2_resnet": {"seconds": 284.3, "hardware": "1x NVIDIA L40S", "log": "log/task2_resnet_35146698.out"},
    "task3_xgboost": {"seconds": 216.9, "hardware": "CPU (4 cores; XGBoost fell back from GPU)",
                      "log": "log/task3_xgboost_35167861.out"},
}
TABPFN_JSON = OUTPUT_DIR / "task4_tabpfn.json"   # Track B results, only added to the figure if present
BLEND_WEIGHTS =np.round(np.linspace(0.0, 1.0, 21), 2)   # grid for the val-fitted blend (ablation only)


# ----------------------------------------------------------------------------------------------
# Helpers (summarise / paired_summary identical to Tasks 1 - 3)
# ----------------------------------------------------------------------------------------------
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


def tuned_scores(path):
    return json.loads(Path(path).read_text())["tuned"]["test_pr_auc"]


def prob_mean(probs):
    """Unweighted mean of the members' probabilities. probs: list of (n,) arrays."""
    return np.mean(probs, axis=0)


def rank_mean(probs):
    """Unweighted mean of the members' ranks, each rescaled to (0, 1]. Uses no labels."""
    return np.mean([rankdata(p) / len(p) for p in probs], axis=0)


# ----------------------------------------------------------------------------------------------
# Loading + sanity checks
# ----------------------------------------------------------------------------------------------
def load_members():
    """Load the prediction files and check that they all describe the same patients and folds."""
    preds = {name: dict(np.load(npz)) for name, (npz, _) in MEMBERS.items()}
    ref = next(iter(preds.values()))
    for name, p in preds.items():
        for key in ("y", "ids", "val_idx", "test_idx"):
            assert np.array_equal(p[key], ref[key]), f"{name}: '{key}' differs from the other members"

    # the folds of Tasks 1 - 3 depend only on the labels and their order: rebuild them and compare
    y = ref["y"]
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = [idx for _, idx in skf.split(np.zeros(len(y)), y)]
    assert ref["test_idx"].shape[0] == N_FOLDS, "the prediction files must contain all 10 folds"
    for k in range(N_FOLDS):
        _, val_idx, test_idx = get_split(folds, k)
        assert np.array_equal(ref["val_idx"][k], val_idx), f"fold {k}: validation indices do not match get_split"
        assert np.array_equal(ref["test_idx"][k], test_idx), f"fold {k}: test indices do not match get_split"

    # the saved probabilities must be those of the tuned models reported in Tasks 2 / 3
    for name, (_, json_path) in MEMBERS.items():
        p = preds[name]
        recomputed = [pr_auc(y[p["test_idx"][k]], p["test_probs"][k]) for k in range(N_FOLDS)]
        assert np.allclose(recomputed, tuned_scores(json_path), atol=1e-9), \
            f"{name}: test PR-AUC recomputed from the predictions != tuned scores in {json_path}"
    return preds, y, folds


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Task 4 Track C: ensemble of the tuned ResNet and XGBoost")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task4_ensemble.json")
    parser.add_argument("--figure", type=Path, default=OUTPUT_DIR / "task4_ensemble_folds.png")
    args = parser.parse_args()
    t_start = time.time()

    preds, y, folds = load_members()
    names = list(MEMBERS)
    print(f"Members: {names} | n={len(y)} | mortality={y.mean():.4f}", flush=True)
    print("Sanity checks passed: same patients/folds as get_split, member scores = their JSON tuned scores", flush=True)

    folds_out = []
    abl = {"members": {n: [] for n in names}, "rank_mean": [], "val_blend": [],
           "val_blend_val_gain": [], "val_blend_test_gain": [], "spearman_test": []}
    final_scores = []
    for k in range(N_FOLDS):
        y_va = y[preds[names[0]]["val_idx"][k]]
        y_te = y[preds[names[0]]["test_idx"][k]]
        va = [preds[n]["val_probs"][k] for n in names]
        te = [preds[n]["test_probs"][k] for n in names]

        # final model: unweighted probability mean (nothing fitted)
        val_score = pr_auc(y_va, prob_mean(va))
        test_score = pr_auc(y_te, prob_mean(te))
        final_scores.append(test_score)

        # ablations
        for n, p in zip(names, te):
            abl["members"][n].append(pr_auc(y_te, p))
        abl["rank_mean"].append(pr_auc(y_te, rank_mean(te)))
        abl["spearman_test"].append(float(spearmanr(te[0], te[1]).statistic))

        # blend weight on member 0 fitted on the validation fold (first maximum on the grid)
        val_grid = [pr_auc(y_va, w * va[0] + (1 - w) * va[1]) for w in BLEND_WEIGHTS]
        w_best = float(BLEND_WEIGHTS[int(np.argmax(val_grid))])
        blend_test = pr_auc(y_te, w_best * te[0] + (1 - w_best) * te[1])
        abl["val_blend"].append(blend_test)
        abl["val_blend_val_gain"].append(max(val_grid) - val_score)    # gain over the plain mean, seen on val
        abl["val_blend_test_gain"].append(blend_test - test_score)     # ... and what is left of it on test

        folds_out.append({"fold": k, "config": {"members": names, "rule": "mean of probabilities"},
                          "val_pr_auc": val_score, "test_pr_auc": test_score,
                          "ablation": {"rank_mean_test_pr_auc": abl["rank_mean"][-1],
                                       "val_blend_weight_" + names[0]: w_best,
                                       "val_blend_test_pr_auc": blend_test,
                                       "spearman_test": abl["spearman_test"][-1]}})
        print(f"fold {k} | ensemble val={val_score:.4f} test={test_score:.4f} | "
              + " ".join(f"{n}={s[-1]:.4f}" for n, s in abl["members"].items())
              + f" | rank={abl['rank_mean'][-1]:.4f} | blend(w={w_best:.2f})={blend_test:.4f}"
              + f" | rho={abl['spearman_test'][-1]:.3f}", flush=True)

    baselines = {name: tuned_scores(path) for name, path in BASELINES.items()}
    elapsed = time.time() - t_start
    report = {
        "task": "task4",
        "model": "Track C: unweighted mean of the predicted probabilities of the tuned ResNet (task 2) "
                 "and the tuned XGBoost (task 3), same outer folds, nothing fitted",
        "metric": "test PR-AUC",
        "n_folds": N_FOLDS,
        "seed": RANDOM_STATE,
        "split": "outer fold k = test, fold (k + 1) % 10 = validation, the 8 other folds = train",
        "fixed_config": {"members": {n: {"predictions": str(MEMBERS[n][0]), "results": str(MEMBERS[n][1])}
                                     for n in names},
                         "rule": "mean of probabilities", "weights": "equal (not fitted)"},
        "default_hp": {},
        "final": summarise(final_scores),
        "paired_diff_final_minus": {name: paired_summary(final_scores, ref) for name, ref in baselines.items()},
        "ablations": {
            "rank_mean": {**summarise(abl["rank_mean"]),
                          "paired_diff_minus_final": paired_summary(abl["rank_mean"], final_scores)},
            "val_fitted_blend": {**summarise(abl["val_blend"]),
                                 "weight_grid_" + names[0]: BLEND_WEIGHTS.tolist(),
                                 "paired_diff_minus_final": paired_summary(abl["val_blend"], final_scores),
                                 "mean_gain_over_mean_on_val": float(np.mean(abl["val_blend_val_gain"])),
                                 "mean_gain_over_mean_on_test": float(np.mean(abl["val_blend_test_gain"]))},
            "spearman_test_members": {"per_fold": abl["spearman_test"], "mean": float(np.mean(abl["spearman_test"]))},
        },
        "compute": {"members": MEMBER_COST,
                    "total_seconds": sum(c["seconds"] for c in MEMBER_COST.values()) + elapsed,
                    "ensembling_seconds": elapsed},
        "folds": folds_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.output}", flush=True)

    try:
        save_figure(args.figure, final_scores, baselines, prevalence=float(y.mean()))
        print(f"Saved figure to {args.figure}", flush=True)
    except ImportError:
        print("matplotlib not available: figure skipped", flush=True)

    print("\n=== Summary ===", flush=True)
    print(f"Ensemble (prob mean) : {report['final']['mean']:.4f} +/- {report['final']['std']:.4f}", flush=True)
    for name, d in report["paired_diff_final_minus"].items():
        print(f"Ensemble - {name:20s}: {d['mean']:+.4f} +/- {d['std']:.4f} (won {d['folds_won']}/{N_FOLDS} folds)",
              flush=True)
    a = report["ablations"]
    print(f"Ablation rank mean   : {a['rank_mean']['mean']:.4f} +/- {a['rank_mean']['std']:.4f}", flush=True)
    print(f"Ablation val blend   : {a['val_fitted_blend']['mean']:.4f} +/- {a['val_fitted_blend']['std']:.4f} "
          f"(gain over mean: val {a['val_fitted_blend']['mean_gain_over_mean_on_val']:+.4f}, "
          f"test {a['val_fitted_blend']['mean_gain_over_mean_on_test']:+.4f})", flush=True)
    print(f"Spearman(members)    : {a['spearman_test_members']['mean']:.3f}", flush=True)
    print(f"Ensembling time      : {elapsed:.1f}s (+ members {report['compute']['total_seconds'] - elapsed:.1f}s)",
          flush=True)


def save_figure(path, final_scores, baselines, prevalence):
    """Per-fold test PR-AUC: one grey line per fold through the baselines and the ensemble."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["LogReg", "ResNet", "XGBoost", "Ensemble\n(Track C)"]
    rows = [baselines["task1_logreg_tuned"], baselines["task2_resnet_tuned"],
            baselines["task3_xgboost_tuned"], final_scores]
    if TABPFN_JSON.exists():   # Track B model, shown for comparison only (not used by the ensemble)
        labels.append("TabPFN\n(Track B)")
        rows.append(json.loads(TABPFN_JSON.read_text())["final"]["test_pr_auc"])
    table = np.array(rows)     # (n_models, 10)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    x = np.arange(len(labels))
    for k in range(table.shape[1]):
        ax.plot(x, table[:, k], color="0.75", lw=0.8, marker="o", ms=3, zorder=1,
                label="one outer fold (test PR-AUC per model)" if k == 0 else None)
    ax.errorbar(x, table.mean(1), yerr=table.std(1, ddof=1), fmt="o", color="C3", capsize=4, zorder=2,
                label="mean ± std over folds")
    ax.set_xticks(x, labels)
    ax.set_ylabel("test PR-AUC")
    ax.axhline(prevalence, color="0.4", ls="--", lw=1, zorder=0,
               label=f"chance level (death rate = {prevalence:.3f})")   # PR-AUC of a random classifier
    ax.set_ylim(0, 0.7)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.27))   # above the chance line
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
