# CAP5771 Data Mining Project

`Andres Acosta, Parker J. Esco, Alex E. Sanchez`

## Directory layout

```text
cap5771-project/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── adult.data.txt             # Input dataset
│   └── preprocessed/
│       └── adult_cleaned.csv          # Cleaned dataset
├── docs/
│   ├── Project_Instructions.pdf      # Project instructions
│   └── CAP5771_Project_Part1.pdf     # Part I report
├── src/
│   ├── preprocessing.py              # Data loading, cleaning, and splitting
│   ├── discretization.py             # Equal-width, equal-depth, and 1-D k-means binning
│   └── models.py                     # Classifiers and hyperparameter grids
├── experiments/
│   ├── RQ1.ipynb                     # Model-selection strategies
│   ├── RQ2.ipynb                     # Discretization comparisons
│   └── RQ3.ipynb                     # Classifiers, baselines, metrics, and runtime
└── results/
    ├── tables/
    │   ├── RQ1/                      # Hyperparameter results
    │   ├── RQ2/                      # F1 scores and bin ranges
    │   └── RQ3/                      # Test-set performance metrics
    └── figures/
        ├── RQ2/                      # Test F1 versus number of bins
        └── RQ3/                      # Model comparisons and timing plots
```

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

RQ1 and RQ2 save tables under `results/tables/RQ1/` and `results/tables/RQ2/`; RQ2 also saves `results/figures/RQ2/rq2_test_f1_vs_bins.png`. RQ3 saves tables under `results/tables/RQ3/` and plots under `results/figures/RQ3/`. The notebooks also display tables and metrics inline.
