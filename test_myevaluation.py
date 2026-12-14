# pylint: skip-file
"""test_myevaluation.py

@author gsprint23
@reused_by sluitel2025 (reused with permission)
Note: do not modify this file
"""
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

from mysklearn import myevaluation

# in-class binary example for precision, recall, f1score
win_lose_y_true = ["win"] * 20 + ["lose"] * 20
win_lose_y_pred = ["win"] * 18 + ["lose"] * 2 + ["win"] * 12 + ["lose"] * 8

# bramer ch. 12 binary example for precision, recall, f1
P = 60
N = 40
pos_neg_y_true = ["+"] * P + ["-"] * N
pos_neg_perfect_classifier_y_pred = ["+"] * P + ["-"] * N
pos_neg_worst_possible_classifier_y_pred = ["-"] * P + ["+"] * N
pos_neg_ultra_liberal_classifier_y_pred = ["+"] * (P + N)
pos_neg_ultra_conservative_classifier_y_pred = ["-"] * (P + N)

# note: order is actual/received student value, expected/solution
def test_binary_precision_score():
    """
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """
    # bramer ch. 12 binary examples
    labels = ["+", "-"]
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 1.0)
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 0.0)
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, (P / (P + N)))
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 0.0) # "Precision is not applicable as TP + FP = 0"

    # in-class binary examples
    labels = ["win", "lose"]
    for label in labels: # treat each label as the pos_label
        precision_solution = precision_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        precision = myevaluation.binary_precision_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(precision, precision_solution)

def test_binary_recall_score():
    """
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    # bramer ch. 12 binary examples
    labels = ["+", "-"]
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 1.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 0.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 1.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 0.0)

    # in-class binary examples
    labels = ["win", "lose"]
    for label in labels: # treat each label as the pos_label
        recall_solution = recall_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        recall = myevaluation.binary_recall_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(recall, recall_solution)

def test_binary_f1_score():
    """
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """
    # bramer ch. 12 binary examples
    labels = ["+", "-"]
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 1.0)
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 0.0) # "F1 Score is not applicable as Precision + Recall = 0"
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, (2 * P / (2 * P + N)))
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 0.0) # "F1 Score is not applicable as Precision + Recall = 0"

    # in-class binary examples
    labels = ["win", "lose"]
    for label in labels: # treat each label as the pos_label
        f1_solution = f1_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        f1 = myevaluation.binary_f1_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(f1, f1_solution)

# ---------------------------------------------------------------- final project
# 30 instances: 20 "no" and 10 "yes"; each row is its own index so rows are unique
X_strat = [[i] for i in range(30)]
y_strat = ["yes" if i % 3 == 0 else "no" for i in range(30)]

def test_stratified_train_test_split():
    X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
        X_strat, y_strat, test_size=1/3, random_state=0)

    # one third of each class goes to the test set: 20 / 3 -> 7 "no", 10 / 3 -> 3 "yes"
    assert len(X_test) == len(y_test) == 10
    assert len(X_train) == len(y_train) == 20
    assert y_test.count("no") == 7 and y_test.count("yes") == 3
    assert y_train.count("no") == 13 and y_train.count("yes") == 7

    # train and test are disjoint and together hold every instance exactly once
    train_rows = sorted(row[0] for row in X_train)
    test_rows = sorted(row[0] for row in X_test)
    assert not set(train_rows) & set(test_rows)
    assert sorted(train_rows + test_rows) == list(range(30))

    # X and y stay parallel
    for X_part, y_part in [(X_train, y_train), (X_test, y_test)]:
        for row, label in zip(X_part, y_part):
            assert label == y_strat[row[0]]

    # interview dataset: 9 "True" and 5 "False" -> 3 "True" and 2 "False" in the test set
    y_interview = ["False", "False", "True", "True", "True", "False", "True",
                   "False", "True", "True", "True", "True", "True", "False"]
    X_interview = [[i] for i in range(len(y_interview))]
    _, X_test, _, y_test = myevaluation.stratified_train_test_split(
        X_interview, y_interview, test_size=1/3, random_state=1)
    assert len(X_test) == 5
    assert y_test.count("True") == 3 and y_test.count("False") == 2

def test_stratified_train_test_split_random_state():
    # the same seed gives the same split
    split_a = myevaluation.stratified_train_test_split(X_strat, y_strat, test_size=1/3, random_state=7)
    split_b = myevaluation.stratified_train_test_split(X_strat, y_strat, test_size=1/3, random_state=7)
    assert split_a == split_b

    # the test set is random: different seeds give different test sets
    test_sets = set()
    for seed in range(10):
        _, X_test, _, _ = myevaluation.stratified_train_test_split(
            X_strat, y_strat, test_size=1/3, random_state=seed)
        test_sets.add(tuple(sorted(row[0] for row in X_test)))
    assert len(test_sets) > 1

def test_classification_summary():
    # in-class win/lose example: tp = 18, fn = 2, fp = 12, tn = 8
    summary = myevaluation.classification_summary(win_lose_y_true, win_lose_y_pred,
                                                  labels=["win", "lose"], pos_label="win")
    assert np.isclose(summary["accuracy"], 26 / 40)
    assert np.isclose(summary["precision"], 18 / 30)
    assert np.isclose(summary["recall"], 18 / 20)
    assert np.isclose(summary["f1"], 2 * (18 / 30) * (18 / 20) / (18 / 30 + 18 / 20))
    assert summary["confusion_matrix"] == [[18, 2], [12, 8]]

    # a classifier that never predicts the positive class: precision, recall, f1 are 0
    summary = myevaluation.classification_summary(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred,
                                                  labels=["+", "-"], pos_label="+")
    assert np.isclose(summary["accuracy"], N / (P + N))
    assert summary["precision"] == summary["recall"] == summary["f1"] == 0.0

def test_summarize_runs():
    runs = [
        {"accuracy": 0.8, "precision": 0.5, "recall": 0.4, "f1": 0.4444, "confusion_matrix": [[2, 3], [2, 18]]},
        {"accuracy": 0.9, "precision": 0.7, "recall": 0.6, "f1": 0.6462, "confusion_matrix": [[3, 2], [1, 19]]},
    ]
    summary = myevaluation.summarize_runs(runs)
    assert np.isclose(summary["accuracy"], 0.85)
    assert np.isclose(summary["accuracy_std"], 0.05)
    assert np.isclose(summary["precision"], 0.6)
    assert np.isclose(summary["recall"], 0.5)
    assert np.isclose(summary["f1"], (0.4444 + 0.6462) / 2)
    assert summary["confusion_matrix"] == [[5, 5], [3, 37]] # summed over the runs
    assert summary["runs"] == 2
