# CAP5771 Data Mining Project

`Alex E. Sanchez, Andres Acosta, Parker J. Esco`

## Directory layout

- `data/raw/adult.data.txt`: input dataset.
- `data/preprocessed/adult_cleaned.csv`: cleaned dataset used by the notebooks.
- `src/preprocessing.py`: load, clean, and split the dataset.
- `src/discretization.py`: equal-width, equal-depth, and 1-D k-means binning.
- `src/models.py`: classifier definitions and hyperparameter grids.
- `experiments/RQ1.ipynb`: holdout, repeated holdout, and 3-fold cross-validation comparisons for decision tree, k-NN, and random forest.
- `experiments/RQ2.ipynb`: 10 feature representations and decision tree and k-NN comparisons.
- `experiments/RQ3.ipynb`: classifier and baseline comparisons, metrics, timings, and plots.
- `results/tables/`: saved RQ1 and RQ2 CSV tables.
- `results/figures/`: saved RQ2 and RQ3 plots.

## Setup and inputs

Use Python with the packages in `requirements.txt`. Jupyter is also needed to open and run the notebooks:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyter
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. If you need to regenerate the cleaned CSV, run this from the project root:

```bash
python -m src.preprocessing
```

This recreates `data/preprocessed/adult_cleaned.csv` from `data/raw/adult.data.txt`. The notebooks use a stratified 85/15 development/test split with random state 42.

## Run the experiments

**Start Jupyter from `experiments/`**, then open and run each notebook from top to bottom, in the order RQ2, RQ1, RQ3:

```bash
cd experiments
jupyter lab
```

RQ1 and RQ2 save tables under `results/tables/RQ1/` and `results/tables/RQ2/`; RQ2 also saves `results/figures/RQ2/rq2_test_f1_vs_bins.png`. RQ3 saves plots under `results/figures/RQ3/`. The notebooks also display tables and metrics inline.
