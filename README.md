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

# 4. run the experiments (writes the results to results/)
python experiments.py           # all three stages in order, ~12 minutes
python experiments.py features  # ~2.5 minutes: attribute selection and binning
python experiments.py tune      # ~7 minutes: random forest N, M, F
python experiments.py compare   # ~2 minutes: all classifiers (needs the best N, M, F saved by tune)
```

The results in `results/` are already included, so the notebook can be read without rerunning anything.
To rerun the notebook itself (about 10 seconds, it reads `results/`): `jupyter notebook technical_report.ipynb`.

## How the project is organized

```
technical_report.ipynb   technical report (data analysis, classification results, conclusion)
proposal.ipynb           project proposal
experiments.py           features (information gain, attribute subsets, binning), tune (random forest
                         N, M, F), compare (all classifiers on the same 5 splits)
mysklearn/               our ML package: myclassifiers (the 5 classifiers), myevaluation (split,
                         bootstrap, metrics), myutils (entropy, data loading, discretization),
                         myplotutils (report charts)
test_*.py                unit tests for the three modules above
data/                    the 7 Kaggle CSV files we use
results/                 experiment output (CSV/JSON), read by the report notebook
```

### Attributes

Decision tree and random forest use four attributes, Naive Bayes six, and kNN the seven numeric ones
(DT = decision tree, RF = random forest, NB = Naive Bayes).

| Attribute | Source | Used by |
|---|---|---|
| `grid` | starting position (pit lane starts placed last) | DT, RF, NB, kNN |
| `constructor` | team name | DT, RF, NB |
| `constructor_standing` | team's championship position before the race | DT, RF, NB, kNN |
| `driver_age` | race date minus driver's date of birth | DT, RF, NB, kNN |
| `qualifying_position` | qualifying result | NB, kNN (0.96 correlated with `grid`) |
| `home_race` | race information | NB, kNN (almost no information gain) |
| `year`, `round` | race information | kNN only (almost no information gain) |
| `circuit` | race information | none (almost no information gain) |

### Random forest

`MyRandomForestClassifier(N, M, F)` generates N decision trees, each trained on a bootstrap sample of the
training set and validated on the instances left out of that sample. At each node a tree splits on the
lowest-entropy attribute among F randomly chosen remaining attributes. The M trees with the highest
validation accuracy form the forest, which predicts by simple majority vote.
