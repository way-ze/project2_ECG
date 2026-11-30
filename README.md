# ML4H Project 2: PhysioNet 2012 ICU Mortality Prediction

Group 4 (Wayne + Pengfei)'s submission for the Machine Learning for Health Course at University of Basel, Autumn Semester 2026

## Quick Start (Local Setup with `uv`)

### 1. Install `uv`
- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 2. Clone & sync the environment
```bash
git clone <repo-url>
cd project2_ECG
uv sync
```
`uv sync` reads `.python-version`, `pyproject.toml`, and `uv.lock`, automatically downloads Python 3.12 if needed, and creates a `.venv/` with exact locked package versions.

---

## Running Notebooks & Scripts

- **Jupyter notebooks (VS Code / Cursor):** Open any `task_*.ipynb` and select the `.venv` Python interpreter (`.venv/bin/python` on macOS/Linux or `.venv\Scripts\python.exe` on Windows) as the notebook kernel.
- **Python scripts:** Run from the repository root with:
  ```bash
  uv run python <script>.py
  ```
- **First-time data setup:** Raw data (`data/`) and extracted features (`extracts/`) are gitignored. Run `task_0.ipynb` first to download PhysioNet 2012 and generate `extracts/*.npz`.

---

## Adding New Packages (e.g. for Task 4)

Always add dependencies via `uv` so both `pyproject.toml` and `uv.lock` stay in sync:
```bash
uv add <package-name>
```
Commit the updated `pyproject.toml` and `uv.lock`. Then update with:
```bash
git pull && uv sync
```

---

## Cluster Workflow (sciCORE)

Local development use `uv` (`.venv/`). Full GPU training runs (Tasks 2–4) run on sciCORE via Slurm:
1. Pull the latest changes on sciCORE (`git pull`).
2. Activate the cluster environment: `conda activate physionet2012`.
3. If `extracts/` is not yet present on the cluster, run Task 0 once to generate `extracts/*.npz` (sorted file order matches the shared 10-fold CV split).
4. Submit Slurm jobs from the repository root so relative paths (`extracts/`, `output/`, `log/`) resolve consistently.
5. Commit small results (`output/*.json`, `log/`) and push back; keep large files (`data/`, `extracts/`, `output/*.npz`) gitignored.

---

## Repository Structure

- **Committed:** notebooks (`task_0..3.ipynb`), `task_4.md`, training scripts (`task_*.py`), `slurm/*.sbatch`, `output/*.json`, `log/`, `pyproject.toml`, `uv.lock`, `.python-version`, `README.md`.
- **Gitignored:** `data/`, `extracts/`, `output/*.npz`, `.venv/`, local environments.
