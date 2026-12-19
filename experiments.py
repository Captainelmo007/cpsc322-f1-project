"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: All the experiments for podium prediction, run as three stages in this order:
    features (feature selection and discretization), tune (the random forest's N, M, F),
    and compare (all the classifiers). Every evaluation averages 5 random stratified
    splits (1/3 test set, seeds 0-4).
Usage: python experiments.py [features] [tune] [compare]   (no arguments runs all three;
    writes to results/; "compare" needs "tune" to have run first)
"""
import functools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mysklearn import myutils, myevaluation
from mysklearn.myclassifiers import MyDummyClassifier, MyKNeighborsClassifier, \
    MyNaiveBayesClassifier, MyDecisionTreeClassifier, MyRandomForestClassifier

SEEDS = range(5)
LABELS = myutils.F1_LABELS
METRIC_HEADER = ["accuracy", "accuracy_std", "podium_precision", "podium_recall", "podium_f1"]

# features stage
RF_SETTINGS = {"N": 100, "M": 25, "F": 2} # fixed, reasonable forest for comparing attribute sets
KNN_K = 15
SUBSETS = {
    "all 9 attributes": myutils.F1_ATTRIBUTES,
    "drop circuit, year, round, home_race":
        ["grid", "qualifying_position", "constructor", "driver_age", "constructor_standing"],
    "... and drop qualifying_position (selected)": myutils.F1_SELECTED_ATTRIBUTES,
    "grid, constructor, constructor_standing": ["grid", "constructor", "constructor_standing"],
    "grid, constructor_standing": ["grid", "constructor_standing"],
    "grid only": ["grid"],
}
POSITION_SCHEMES = {
    "default": "1, 2, 3, 4-6, 7-10, 11+",
    "coarse": "1-3, 4+",
    "none": "every position its own value",
}

# tune stage
N_VALUES = [10, 25, 50, 100, 250, 500]
M_VALUES = [1, 5, 15, 25, 50, 100, 250]
F_VALUES = [1, 2, 3, 4]

# compare stage
K_VALUES = [1, 5, 11, 15, 21, 31, 51]


# mean metrics of a classifier over the 5 stratified splits
evaluate = functools.partial(myevaluation.evaluate_summary, seeds=SEEDS,
                             labels=LABELS, pos_label="yes")


def metric_values(summary):
    """The values under METRIC_HEADER for a summarize_runs() result."""
    return [summary[metric] for metric in ("accuracy", "accuracy_std", "precision", "recall", "f1")]


# ---------------------------------------------------------------------------------------
# 1. features
# ---------------------------------------------------------------------------------------

def make_rf():
    """New random forest with the fixed comparison settings."""
    return MyRandomForestClassifier(random_state=0, **RF_SETTINGS)


# these three share the same dataset; kNN gets its own numeric-only one (see subset_jobs)
CLASSIFIERS = {"decision tree": MyDecisionTreeClassifier,
               "naive bayes": MyNaiveBayesClassifier,
               "random forest": make_rf}


def run_job(job):
    """Evaluates one (classifier, dataset) job. Runs in a worker process."""
    make, X, y, normalize = job[2:]
    return evaluate(make, X, y, normalize=normalize)


def subset_jobs(instances):
    """One job per (attribute subset, classifier):
    (csv prefix, classifier name, make classifier, X, y, normalize)."""
    jobs = []
    for name, subset in SUBSETS.items():
        X, y = myutils.build_f1_dataset(instances, subset)
        for clf_name, make in CLASSIFIERS.items():
            jobs.append(([name, " ".join(subset)], clf_name, make, X, y, False))
        numeric = [att for att in subset if att in myutils.F1_NUMERIC_ATTRIBUTES]
        X_num, y_num = myutils.build_f1_dataset(instances, numeric, discretize=False)
        jobs.append(([name, " ".join(subset)], f"knn (k={KNN_K}, numeric attributes only)",
                     functools.partial(MyKNeighborsClassifier, KNN_K), X_num, y_num, True))
    return jobs


def binning_jobs(instances):
    """One job per (grid position binning, classifier), on the selected attributes."""
    jobs = []
    for scheme, description in POSITION_SCHEMES.items():
        X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES,
                                        position_scheme=scheme)
        for clf_name, make in CLASSIFIERS.items():
            jobs.append(([scheme, description], clf_name, make, X, y, False))
    return jobs


def write_results(jobs, summaries, path, header):
    """Writes each job's metrics to a CSV (its csv prefix, classifier name, then the metrics)."""
    rows = [prefix + [clf_name] + metric_values(summary)
            for (prefix, clf_name, *_), summary in zip(jobs, summaries)]
    myutils.write_csv(path, header + METRIC_HEADER, rows)


def features():
    instances = myutils.load_f1_instances()

    # information gain of each attribute
    X, y = myutils.build_f1_dataset(instances, myutils.F1_ATTRIBUTES)
    gains = sorted(((myutils.information_gain(X, y, i), att, len(set(row[i] for row in X)))
                    for i, att in enumerate(myutils.F1_ATTRIBUTES)), reverse=True)
    myutils.write_csv("results/attribute_information_gain.csv",
                      ["attribute", "information_gain", "n_values"],
                      [[att, gain, n_values] for gain, att, n_values in gains])

    # correlation between the numeric attributes (raw values)
    atts = myutils.F1_NUMERIC_ATTRIBUTES
    X_numeric, _ = myutils.build_f1_dataset(instances, atts, discretize=False)
    corr = np.corrcoef(np.array(X_numeric, dtype=float).T)
    myutils.write_csv("results/attribute_correlation.csv", ["attribute"] + atts,
                      [[att] + [float(v) for v in corr[i]] for i, att in enumerate(atts)])

    # attribute subsets and grid position binning. Every (dataset, classifier) evaluation
    # is independent, so they all run in parallel (the results come back in order)
    jobs3, jobs4 = subset_jobs(instances), binning_jobs(instances)
    with ProcessPoolExecutor() as pool:
        summaries3 = pool.map(run_job, jobs3)
        summaries4 = pool.map(run_job, jobs4)
        write_results(jobs3, summaries3, "results/feature_selection.csv",
                      ["subset", "attributes", "classifier"])
        write_results(jobs4, summaries4, "results/binning_comparison.csv",
                      ["grid_bins", "description", "classifier"])

    print("wrote results/attribute_information_gain.csv, attribute_correlation.csv, "
          "feature_selection.csv, binning_comparison.csv")


# ---------------------------------------------------------------------------------------
# 2. tune
# ---------------------------------------------------------------------------------------

def tune_task(task):
    """All the forests (every N, and every M <= N) for one split and one F.
    Runs in a worker process. Returns {(N, M, F): classification summary}."""
    seed, F, X, y = task
    X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
        X, y, random_state=seed)
    summaries = {}
    for N in N_VALUES:
        rf_clf = MyRandomForestClassifier(N=N, M=N, F=F, random_state=seed)
        rf_clf.fit(X_train, y_train)
        for M in sorted({m for m in M_VALUES if m <= N} | {N}):
            rf_clf.select_best_trees(M)
            summaries[(N, M, F)] = myevaluation.classification_summary(
                y_test, rf_clf.predict(X_test), LABELS, "yes")
    return summaries


def tune():
    instances = myutils.load_f1_instances()
    X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES)

    # every (split, F) task is independent, so they run in parallel; the results come back
    # in order, so each setting's runs are listed in split order
    runs = {} # (N, M, F) -> list of classification summaries
    tasks = [(seed, F, X, y) for seed in SEEDS for F in F_VALUES]
    with ProcessPoolExecutor() as pool:
        for (seed, F, *_), summaries in zip(tasks, pool.map(tune_task, tasks)):
            for setting, summary in summaries.items():
                runs.setdefault(setting, []).append(summary)
            print(f"  run {seed + 1}/{len(SEEDS)}, F = {F} done")

    # a single normal decision tree on the same splits
    tree_runs = []
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
            X, y, random_state=seed)
        tree_clf = MyDecisionTreeClassifier()
        tree_clf.fit(X_train, y_train)
        tree_runs.append(myevaluation.classification_summary(
            y_test, tree_clf.predict(X_test), LABELS, "yes"))

    # every run of every setting
    rows = []
    for (N, M, F), setting_runs in sorted(runs.items()):
        for seed, run in zip(SEEDS, setting_runs):
            (tp, fn), (fp, tn) = run["confusion_matrix"]
            rows.append([N, M, F, seed, run["accuracy"], run["precision"], run["recall"],
                         run["f1"], tp, fn, fp, tn])
    myutils.write_csv("results/rf_tuning_runs.csv",
                      ["N", "M", "F", "run", "accuracy", "podium_precision", "podium_recall",
                       "podium_f1", "tp", "fn", "fp", "tn"], rows)

    # mean over the runs, best accuracy first (podium F1 breaks ties)
    summaries = {setting: myevaluation.summarize_runs(setting_runs)
                 for setting, setting_runs in runs.items()}
    ranked = sorted(summaries.items(), key=lambda item: (-round(item[1]["accuracy"], 4),
                                                         -item[1]["f1"]))
    myutils.write_csv("results/rf_tuning_summary.csv", ["N", "M", "F"] + METRIC_HEADER,
                      [[N, M, F] + metric_values(s) for (N, M, F), s in ranked])

    tree_summary = myevaluation.summarize_runs(tree_runs)
    (best_N, best_M, best_F), best = ranked[0]
    with open("results/rf_best.json", "w", encoding="utf-8") as outfile:
        json.dump({"attributes": myutils.F1_SELECTED_ATTRIBUTES,
                   "N": best_N, "M": best_M, "F": best_F, "random_forest": best,
                   "decision_tree": tree_summary, "confusion_matrix_labels": LABELS},
                  outfile, indent=2)

    print("wrote results/rf_tuning_runs.csv, rf_tuning_summary.csv, rf_best.json")


# ---------------------------------------------------------------------------------------
# 3. compare
# ---------------------------------------------------------------------------------------

def compare():
    with open("results/rf_best.json", encoding="utf-8") as infile:
        rf_best = json.load(infile)
    instances = myutils.load_f1_instances()
    X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES)
    X_bayes, _ = myutils.build_f1_dataset(instances, myutils.F1_NAIVE_BAYES_ATTRIBUTES)
    X_numeric, _ = myutils.build_f1_dataset(instances, myutils.F1_KNN_ATTRIBUTES, discretize=False)

    # kNN: choose k
    k_results = {k: evaluate(lambda k=k: MyKNeighborsClassifier(k), X_numeric, y, normalize=True)
                 for k in K_VALUES}
    myutils.write_csv("results/knn_k_sweep.csv", ["k"] + METRIC_HEADER,
                      [[k] + metric_values(s) for k, s in k_results.items()])
    best_k = max(K_VALUES, key=lambda k: (round(k_results[k]["accuracy"], 4), k_results[k]["f1"]))

    N, M, F = rf_best["N"], rf_best["M"], rf_best["F"]
    # each split's forest is seeded with that split's seed, the same as in the tune stage,
    # so the forest results match the tuning results
    forest_seeds = iter(SEEDS)
    results = {
        "Dummy (most frequent)": evaluate(MyDummyClassifier, X, y),
        f"kNN (k = {best_k})": k_results[best_k],
        "Naive Bayes": evaluate(MyNaiveBayesClassifier, X_bayes, y),
        "Decision tree": evaluate(MyDecisionTreeClassifier, X, y),
        f"Random forest (N = {N}, M = {M}, F = {F})": evaluate(
            lambda: MyRandomForestClassifier(N=N, M=M, F=F, random_state=next(forest_seeds)), X, y),
    }

    myutils.write_csv("results/classifier_comparison.csv",
                      ["classifier"] + METRIC_HEADER + ["tp", "fn", "fp", "tn"],
                      [[name] + metric_values(s) + s["confusion_matrix"][0] + s["confusion_matrix"][1]
                       for name, s in results.items()])
    print("wrote results/knn_k_sweep.csv, classifier_comparison.csv")


STAGES = {"features": features, "tune": tune, "compare": compare}


def main():
    names = sys.argv[1:] or list(STAGES)
    unknown = [name for name in names if name not in STAGES]
    if unknown:
        sys.exit(f"unknown stage {unknown}; choose from {list(STAGES)}")
    os.makedirs("results", exist_ok=True)
    for name in names:
        print(f"===== {name} =====")
        STAGES[name]()


if __name__ == "__main__":
    main()
