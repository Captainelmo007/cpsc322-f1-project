# F1 Podium Prediction

**Team:** Alex Nguyen and Tommy Snycerski
**Class:** CPSC 322, Fall 2026

Can we tell, before a Formula 1 race starts, which drivers will finish on the podium (1st, 2nd, or 3rd)?
We predict a yes/no **podium** label for every driver in every race from 2003 to 2024
(8,946 driver-race instances, 14.4% podium finishes) using only information known before the race,
mainly starting grid position, team, the team's championship standing, and the driver's age.

The classifiers used are random forest (`MyRandomForestClassifier`), a decision tree, k-nearest neighbors, Naive Bayes,
and a "most frequent class" Dummy baseline.

## Results

Mean over 5 random stratified train/test splits (1/3 test set):

| Classifier | Accuracy | Podium precision | Podium recall | Podium F1 |
|---|---|---|---|---|
| Dummy (always "no podium") | 0.856 | 0.000 | 0.000 | 0.000 |
| kNN (k = 21) | 0.899 | 0.693 | 0.537 | 0.605 |
| Naive Bayes | 0.873 | 0.538 | 0.827 | 0.651 |
| Decision tree | 0.905 | 0.708 | 0.577 | 0.632 |
| **Random forest (N = 50, M = 5, F = 3)** | **0.908** | 0.701 | 0.629 | **0.663** |

The random forest is the best classifier. Because only 14% of instances are podiums, a classifier that
always says "no" is already 86% accurate, so we compare classifiers on podium precision, recall, and F1
as well as accuracy. The full write-up is in [technical_report.ipynb](technical_report.ipynb).

## Dataset

[Formula 1 World Championship (1950-present)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)
by Rohan Rao on Kaggle: CSV files linked by ID columns (`raceId`, `driverId`, `constructorId`, ...).
Missing values are stored as `\N`.

## How to run

Requires Python 3.10+.

```bash
# 1. create and activate a virtual environment
python -m venv venv-win
source venv-win/Scripts/activate      # Git Bash on Windows
# .\venv-win\Scripts\Activate.ps1     # PowerShell on Windows
# source venv-win/bin/activate        # Linux / macOS

# 2. install the dependencies
pip install -r requirements.txt

# 3. run the unit tests
pytest

# 4. (optional) rebuild data/f1_joined.csv from the Kaggle CSV files
python join_data.py

# 5. run the experiments (each writes its results to results/), in this order
python feature_selection.py     # ~2 minutes
python tune_random_forest.py    # ~10 minutes
python compare_classifiers.py   # ~1 minute (uses the best N, M, F saved by tune_random_forest.py)
```

The results in `results/` are already included, so the notebook can be read without rerunning anything.
To rerun the notebook itself (about 10 seconds, it reads `results/`): `jupyter notebook technical_report.ipynb`.

## How the project is organized

```
.
├── README.md
├── requirements.txt
├── technical_report.ipynb        technical report (data analysis, classification results, conclusion)
├── proposal.ipynb                project proposal
├── join_data.py                  joins the Kaggle CSVs into data/f1_joined.csv (one row per driver per race)
├── feature_selection.py          information gain, attribute subsets, and grid position binning
├── tune_random_forest.py         tunes the random forest's N, M, F (5 runs per setting)
├── compare_classifiers.py        compares all classifiers on the same 5 splits
├── mysklearn/                    our machine learning package
│   ├── myclassifiers.py          MyRandomForestClassifier, MyDecisionTreeClassifier,
│   │                             MyKNeighborsClassifier, MyNaiveBayesClassifier, MyDummyClassifier
│   ├── myevaluation.py           stratified train/test split, bootstrap sampling, accuracy,
│   │                             precision, recall, F1, confusion matrix
│   ├── myutils.py                entropy and attribute selection, F1 data loading,
│   │                             derived attributes, and discretization
│   └── myplotutils.py            chart and table helpers for the report notebook
├── test_myclassifiers.py         unit tests for the classifiers (incl. random forest)
├── test_myevaluation.py          unit tests for the evaluation functions
├── test_myutils.py               unit tests for the helper and discretization functions
├── data/                         input dataset (Kaggle CSV files + the joined f1_joined.csv)
└── results/                      output result files
    ├── attribute_information_gain.csv, attribute_correlation.csv
    ├── feature_selection.csv, binning_comparison.csv
    ├── rf_tuning_runs.csv, rf_tuning_summary.csv, rf_best.json
    └── knn_k_sweep.csv, classifier_comparison.csv, confusion_matrices.txt
```

### Attributes

The decision tree and random forest use the four attributes marked "yes". Naive Bayes uses those four plus
`qualifying_position` and `home_race` (6 attributes). kNN uses the seven numeric attributes: `grid`, `qualifying_position`,
`constructor_standing`, `driver_age`, `year`, `round`, and `home_race`.

| Attribute | Source | Used |
|---|---|---|
| `grid` | starting position (pit lane starts placed last) | yes |
| `constructor` | team name | yes |
| `constructor_standing` | team's championship position before the race | yes |
| `driver_age` | race date minus driver's date of birth | yes |
| `qualifying_position` | qualifying result | Naive Bayes and kNN only: 0.96 correlated with `grid` |
| `home_race` | race information | Naive Bayes and kNN only: almost no information gain |
| `year`, `round` | race information | kNN only: almost no information gain |
| `circuit` | race information | dropped: almost no information gain |

### Random forest

`MyRandomForestClassifier(N, M, F)` generates N decision trees, each trained on a bootstrap sample of the
training set and validated on the instances left out of that sample. At each node a tree splits on the
lowest-entropy attribute among F randomly chosen remaining attributes. The M trees with the highest
validation accuracy form the forest, which predicts by simple majority vote.
