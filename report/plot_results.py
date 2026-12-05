"""Figure 1 of the report: per-fold test PR-AUC of the Tasks 1-3 baselines and TabPFN-3.5.

Run from the repo root:  uv run python report/plot_results.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path("output")
FIGURE = Path("report/figures/task4_results.png")


def tuned_scores(path):
    return json.loads(Path(path).read_text())["tuned"]["test_pr_auc"]


def main():
    labels = ["LogReg\n(Task 1)", "ResNet\n(Task 2)", "XGBoost\n(Task 3)", "TabPFN-3.5\n(Task 4)"]
    rows = [tuned_scores(OUTPUT_DIR / "task1_logreg.json"),
            tuned_scores(OUTPUT_DIR / "task2_resnet.json"),
            tuned_scores(OUTPUT_DIR / "task3_xgboost.json"),
            json.loads((OUTPUT_DIR / "task4_tabpfn.json").read_text())["final"]["test_pr_auc"]]
    table = np.array(rows)   # (n_models, 10)
    prevalence = float(np.load(OUTPUT_DIR / "task2_resnet_preds.npz")["y"].mean())   # PR-AUC of a random classifier

    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    x = np.arange(len(labels))
    for k in range(table.shape[1]):
        ax.plot(x, table[:, k], color="0.75", lw=0.8, marker="o", ms=3, zorder=1,
                label="same test fold" if k == 0 else None)
    ax.errorbar(x, table.mean(1), yerr=table.std(1, ddof=1), fmt="o", color="C3", capsize=4, zorder=2,
                label="mean ± std")
    ax.set_xticks(x, labels)
    ax.set_ylabel("test PR-AUC")
    ax.axhline(prevalence, color="0.4", ls="--", lw=1, zorder=0, label=f"chance ({prevalence:.3f})")
    ax.set_ylim(0, 0.7)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))   # outside, to the right
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200, bbox_inches="tight")
    print(f"Saved {FIGURE}")


if __name__ == "__main__":
    main()
