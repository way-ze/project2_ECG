# Task 4: Beat the tabular baselines (open-ended final project)

In Tasks 1 – 3 you predicted the **in-hospital mortality** of ICU patients from the **tabular dataset** of Task 0, in which every patient's 48-hour record was summarised by hand-made statistics (min / max / mean / std / last, trajectories, missingness counts).
All three tasks used the **same protocol**: 10 stratified folds (test = fold `k`, validation = fold `k+1`, train = the 8 other folds), a fixed model whose **learning rate and weight decay** were tuned on a 3 × 3 grid around their defaults, early stopping on the validation fold, and no ensembling.
Each task saved its results in a JSON file of the same structure:

| Task | Model | Results file | Per-fold test PR-AUC of the tuned model |
|---|---|---|---|
| 1 | Logistic regression (AdamW) | `output/task1_logreg.json` | `["tuned"]["test_pr_auc"]` |
| 2 | ResNet | `output/task2_resnet.json` | `["tuned"]["test_pr_auc"]` |
| 3 | XGBoost | `output/task3_xgboost.json` | `["tuned"]["test_pr_auc"]` |

**Goal of Task 4: build a model that beats these three models**, using whatever you think is best. In contrast to the previous tasks this task is **open-ended**: there is no step-by-step guidance, no exercise to fill in and no modal answer. You decide what to try, you justify your choices, and you report honestly what worked and what did not. A well-run, well-analysed attempt that does *not* beat the baselines is better than a lucky number obtained with a flawed protocol.

You can choose between three tracks (or combine them): **A** time-series models, **B** tabular foundation models, **C** a leakage-free ensemble of the models of Tasks 1 – 3.

---

## Data

Everything you need is in `extracts/` (produced in Task 0; re-run `task_0` if the files are missing):

| file | content |
|---|---|
| `task0_raw_arrays.npz` | `ids` `(12000,)`, `static` `(12000, 5)` (Age, Gender, Height, ICUType, Weight, `NaN` = missing), `ts` `(12000, 48, 35)` (hourly grid of the 35 time-varying variables, `NaN` = not measured in that hour, ≈ 80 % of the cells), `y` `(12000,)` (death in hospital) |
| `task0_tabular_dataset.npz` | `X` `(12000, 358)`, `y`, `ids`, `feature_names`: the tabular dataset of Task 0 |

The patient order is the same in both files. Remember the key properties of the data: the series are **irregularly sampled and very sparse**, the **missingness itself is informative** (sicker patients are measured more often), the classes are **imbalanced** (≈ 14 % deaths) and PR-AUC is the metric.

---

## Track A: use the time series directly

Instead of compressing the series into the statistics of Task 0, model the **temporal structure**. Some possible directions (you are free to choose others or to mix them):

- **Imputation as a strategy.** Fill the `NaN` of `ts` (forward-fill, linear interpolation, population mean / median, Kalman smoothing, Gaussian processes, a learned imputer, ...) and feed the completed series to a downstream model. Does a better imputation give a better prediction? Keep the mask (`~np.isnan(ts)`) and the time since the last measurement as inputs, they carry information.
- **Classical time-series models** as feature extractors or generative classifiers: ARIMA / exponential smoothing per variable (the fitted coefficients, the one-step forecast or the residual variance become features), a **Kalman filter / state-space model** (the filtered latent state at hour 48 as a patient embedding), a **Hidden Markov Model** (the posterior state sequence as features, or one HMM per class and a likelihood-ratio classifier). Note that most patients have only a few observations of most variables: think about which variables are dense enough (e.g. `HR`, `MAP`, `RespRate`, `Temp`) and how to handle the other ones.
- **Sequence models**: GRU / LSTM / 1D-CNN / Transformer on the (imputed) series, with the mask and time deltas as extra channels, or architectures designed for irregular series (e.g. GRU-D, SAnD, mTAND, ...).
- **Combining static and temporal data** is part of the task: for instance concatenate the static variables to the sequence encoder output, use them to initialise the hidden state, add them to the features of the downstream classifier, or stack a model on the temporal data with the tabular model of Task 3.

## Track B: stay tabular, use a tabular foundation model

Keep the tabular dataset (possibly with better features) and use a **pretrained tabular foundation model** that does *in-context learning*: the training rows and labels are given as context and the model predicts the labels of the test rows in one forward pass, without gradient training. Candidates:

- [**TabFM**](https://github.com/google-research/tabfm) (Google Research, `pip install tabfm`, Python ≥ 3.11, PyTorch or JAX backend; weights under a non-commercial licence),
- [TabPFN](https://github.com/PriorLabs/TabPFN) (`pip install tabpfn`), [TabICL](https://github.com/soda-inria/tabicl) (`pip install tabicl`) or any other you find.

Practical hints (these models are heavy, read their documentation first):
- they have **limits on the context size** (rows) and on the number of features, and the memory grows quickly with both: a GPU of 8 GB runs out of memory with the full 10 800 × 358 context. Use the options of the estimators (e.g. `max_num_rows`, `max_num_features`, `n_estimators`, a smaller `batch_size`, predicting the test rows in chunks) or select / compress the features and **subsample the context rows** (e.g. a stratified subsample that keeps all the deaths);
- some of them do not accept `NaN`: apply a **train-only** imputation first (see Task 2);
- the cost is in the *inference*, so each outer fold is a heavy job: run it on the cluster with a **slurm** script (one GPU) and log the progress, as in Task 2.

Be aware that the choice of the context (which rows, how many, which features) is *your* modelling decision and is subject to the same leakage rules as any other choice.

## Track C: ensemble the models of Tasks 1 – 3 (without leakage)

Tasks 1 – 3 deliberately used no ensembling. Averaging the predictions of several models (several seeds or hyper-parameter combinations of the ResNet, as in the paper of Task 2, and/or the ResNet, XGBoost and logistic regression together) often improves the PR-AUC,
because the errors of different models are partly independent. The challenge of this track is to **build such an ensemble without data leakage** and to show that it **beats the three single models**.

The classical pitfalls, which you must avoid and discuss in your report:
- **The test predictions must come from models that never saw the test fold** (same folds as in Tasks 1 – 3: the model of the outer fold `k` is trained on the 8 training folds, early-stopped on the validation fold `k+1` and predicts the test fold `k`). Do not mix predictions of models trained with other fold assignments.
- **Anything that is learned about the ensemble** (the members, the top-`k`, the blending weights, a stacking meta-model, a calibration) must be learned from the **training / validation** predictions of the fold only, never from the test predictions. An unweighted average of fixed members has nothing to fit, so it cannot leak.
- **The validation predictions are optimistic**: the validation fold was already used for the early stopping and for the selection of the hyper-parameters, so the weights fitted on it are biased towards the models that were selected on it. Think about how to limit this
  (a simple average or a very constrained blend, a nested cross-validation inside the training folds, out-of-fold predictions of the training set to fit a stacking model, ...).
- Compare with the **tuned single models on the same test folds**; an ensemble with *more compute* than the single models is only an improvement if you say so and measure it.

Practical hint: the scripts of Tasks 2 and 3 only saved the scores. Modify them so that they also save, for each fold, the **validation and test probabilities** (and the indices of the patients) of the models you want to ensemble, e.g. in `output/task2_resnet_preds.npz`, and run the models again on the cluster. The ensembling itself is then cheap.

---

## Rules of the evaluation (all tracks)

To make the comparison with Tasks 1 – 3 meaningful, **everybody uses the same protocol**:

1. **Same folds.** Use the 10 outer folds of Tasks 1 – 3: `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` on the patients, in the order of the files of `extracts/`, and the same function `get_split(k)`: fold `k` is the **test** set, fold `k+1` (mod 10) the **validation** set and the 8 other folds the **training** set (80 % / 10 % / 10 %).
   Training, early stopping, tuning and model selection use the training and validation folds only (you may split them differently, e.g. an inner cross-validation of the 9 non-test folds, as long as the test fold `k` stays untouched).
2. **No leakage.** Every fitted object (imputer, scaler, quantile transformation, HMM, Kalman filter parameters, ARIMA orders, selected features, chosen context rows, hyper-parameters, number of epochs, ensemble members and weights, ...) must be fitted using the training / validation data of the fold **only**. The test fold is used **once**, to report the score.
   Using the test set to choose anything (including looking at the test score of several variants and keeping the best one) is a failure of the task.
3. **Metric.** Test **PR-AUC** (`average_precision_score`) in each of the 10 outer folds, reported as mean ± standard deviation, together with the **paired differences** with the baselines and the number of folds won (the helpers `summarise` and `paired_summary` of Tasks 1 – 3).
   Differences smaller than the fold-to-fold standard deviation are not evidence of an improvement: say so if this is the case.
4. **Baselines.** Compare with the three models of Tasks 1 – 3 **on the same test folds**: read their per-fold scores with `json.load(open("output/task1_logreg.json"))["tuned"]["test_pr_auc"]` (and `task2_resnet.json`, `task3_xgboost.json`); do not re-run them with other settings.
5. **Reproducibility.** Fixed seeds, no manual step, runs from the repository root. Long runs are **scripts submitted with slurm** (`log/`, `output/`), tested first on a tiny configuration (e.g. 1 fold, a few epochs / trials).

---

## What to submit (20 points)

1. The **code**: a Python script (or a small package) and the **slurm** script(s) used for the final run, plus an optional exploration notebook.
2. The **log file(s)** of the successful full run, with the progress per fold, as in Tasks 2 and 3.
3. The **results file** `output/task4_<name>.json`, in the **same style as `output/task1_logreg.json`, `output/task2_resnet.json` and `output/task3_xgboost.json`**, so that results can be compared automatically:
   - the settings: `task` (`"task4"`), `model` (a short description of your approach and track), `metric`, `n_folds`, `seed`, `split`, and the fixed and tuned hyper-parameters (`fixed_config`, `default_hp`, `grid` if you tuned);
   - `final`: `{"test_pr_auc": [10 per-fold scores], "mean": ..., "std": ...}` for your final model (and, if you have one, `default` for the same model before tuning, with the same three keys);
   - `paired_diff_final_minus`: for each of `task1_logreg_tuned`, `task2_resnet_tuned` and `task3_xgboost_tuned`, `{"mean": ..., "std": ..., "folds_won": ...}` of the paired differences `final - baseline` over the 10 folds;
   - `folds`: one entry per outer fold with its `fold` index, the selected hyper-parameters / configuration, the `val_pr_auc` and the `test_pr_auc`.
4. A short **report** (1 – 2 pages, PDF or Markdown) containing:
   - the **idea** and the motivation of your model (what do you expect it to capture that the tabular models cannot, why do you expect a foundation model to help, or why do you expect your ensemble to be better than its members?);
   - the **full pipeline**: how the static and the temporal data are used, how the missing values are handled, how the hyper-parameters (and, for an ensemble, the members and the weights) were chosen, and **how leakage was avoided**;
   - the **results table** (mean ± std of the test PR-AUC for the logistic regression, the ResNet, XGBoost and your model, the paired differences and the number of folds won) and one figure;
   - an **analysis**: does your model beat the baselines, and is the difference larger than the noise? An **ablation** of at least one design choice (e.g. with / without imputation, with / without the mask, with / without the static data, context size for a foundation model, the members of the ensemble) and the main **failure modes / limitations**;
   - the **compute cost** (training / inference time, hardware) compared with XGBoost.

---

A model that does not beat the baselines but is carefully evaluated and analysed can still obtain most of the points.
