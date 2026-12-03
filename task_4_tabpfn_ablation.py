"""Task 4 (Track B) ablation: test PR-AUC of TabPFN as a function of the context size.

Reads the results written by task_4_tabpfn.py (see task_4_tabpfn_ablation.sbatch):
    output/task4_tabpfn_ctx{N}.json   N = 500, 1000, 2000, 4000 (stratified, nested subsample of the training folds)
    output/task4_tabpfn.json          full context, 9,600 rows (the final Track B model)
and writes output/task4_tabpfn_ablation.json and output/task4_tabpfn_ablation.png.

Nothing is selected here: every context size is reported, the full context was fixed in advance as the final model.

Run from the repository root:
    python task_4_tabpfn_ablation.py
"""

import json
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path("output")
SIZES = (500, 1000, 2000, 4000)
FULL_ROWS = 9600
REFERENCES = {   # per-fold test PR-AUC of the models the curve is compared with
    "task3_xgboost_tuned": (OUTPUT_DIR / "task3_xgboost.json", "tuned"),
    "task4_ensemble_track_c": (OUTPUT_DIR / "task4_ensemble.json", "final"),
}


def summarise(scores):
    s = np.asarray(scores, dtype=float)
    return {"test_pr_auc": [float(v) for v in s], "mean": float(s.mean()), "std": float(s.std(ddof=1))}


def paired_summary(scores, reference):
    d = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "folds_won": int((d > 0).sum())}


def load(path, key):
    return json.loads(Path(path).read_text())[key]["test_pr_auc"]


def main():
    runs = {n: json.loads((OUTPUT_DIR / f"task4_tabpfn_ctx{n}.json").read_text()) for n in SIZES}
    runs[FULL_ROWS] = json.loads((OUTPUT_DIR / "task4_tabpfn.json").read_text())
    refs = {name: load(path, key) for name, (path, key) in REFERENCES.items()}
    full = runs[FULL_ROWS]["final"]["test_pr_auc"]

    rows = {}
    print(f"{'context':>8s} | {'test PR-AUC':>15s} | {'val':>6s} | {'minus full':>22s} | {'minus XGBoost':>22s} | "
          f"{'pred s/fold':>11s}")
    for n in sorted(runs):
        r = runs[n]
        scores = r["final"]["test_pr_auc"]
        n_rows = {f["config"]["n_train_rows"] for f in r["folds"]}
        assert n_rows == {n}, f"context {n}: the folds used {n_rows} rows"
        rows[n] = {
            **summarise(scores),
            "val_pr_auc_mean": float(np.mean([f["val_pr_auc"] for f in r["folds"]])),
            "paired_diff_minus_full": paired_summary(scores, full) if n != FULL_ROWS else None,
            **{f"paired_diff_minus_{name}": paired_summary(scores, ref) for name, ref in refs.items()},
            "predict_seconds_per_fold": float(np.mean([f["predict_seconds"] for f in r["folds"]])),
            "total_seconds": r["fixed_config"].get("total_elapsed_seconds"),
        }
        x = rows[n]
        d_full = x["paired_diff_minus_full"]
        d_xgb = x["paired_diff_minus_task3_xgboost_tuned"]
        print(f"{n:8d} | {x['mean']:.4f} +/- {x['std']:.4f} | {x['val_pr_auc_mean']:.4f} | "
              + (f"{d_full['mean']:+.4f} +/- {d_full['std']:.4f} ({d_full['folds_won']:2d}/10)" if d_full else f"{'---':>22s}")
              + f" | {d_xgb['mean']:+.4f} +/- {d_xgb['std']:.4f} ({d_xgb['folds_won']:2d}/10) | "
              f"{x['predict_seconds_per_fold']:11.1f}")

    report = {
        "task": "task4",
        "model": "Track B ablation: TabPFN-3.5 with a stratified, nested subsample of the training folds as context",
        "metric": "test PR-AUC",
        "n_folds": 10,
        "seed": 42,
        "split": "outer fold k = test, fold (k + 1) % 10 = validation, the 8 other folds = train",
        "fixed_config": {"context_rows": sorted(runs), "subsample": "stratified, nested, seed 42 + k, training folds only",
                         "other_settings": "as in output/task4_tabpfn.json"},
        "context_size": {str(n): rows[n] for n in sorted(rows)},
        "references": {name: summarise(ref) for name, ref in refs.items()},
    }
    out = OUTPUT_DIR / "task4_tabpfn_ablation.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out}")

    try:
        save_figure(OUTPUT_DIR / "task4_tabpfn_ablation.png", rows, refs)
        print(f"Saved figure to {OUTPUT_DIR / 'task4_tabpfn_ablation.png'}")
    except ImportError:
        print("matplotlib not available: figure skipped")


def save_figure(path, rows, refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = sorted(rows)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.errorbar(n, [rows[k]["mean"] for k in n], yerr=[rows[k]["std"] for k in n], marker="o", color="C3", capsize=3,
                label="TabPFN (mean ± std over folds)")
    for (name, ref), (label, ls) in zip(refs.items(), (("Task 3 XGBoost (9,600 rows)", "--"),
                                                       ("Track C ensemble (9,600 rows)", "-."))):
        ax.axhline(np.mean(ref), color="0.4", ls=ls, lw=1, label=label)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k:,}" for k in n])
    ax.minorticks_off()
    ax.set_xlabel("context size (training rows)")
    ax.set_ylabel("test PR-AUC")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
