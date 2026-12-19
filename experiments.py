"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: All the experiments for podium prediction, run as three stages in this order.
    Every evaluation averages 5 random stratified splits (1/3 test set, seeds 0-4).
    1. features: feature selection and discretization.
        - Information gain of each (discretized) attribute on the whole dataset.
        - Correlation between the numeric attributes (finds redundant attributes).
        - Attribute subsets: decision tree, Naive Bayes, random forest, and kNN on each.
        - Discretization: three ways of binning grid position, on the selected attributes.
    2. tune: tunes MyRandomForestClassifier's N (trees generated), M (trees kept), and
        F (random attributes per node) on the selected F1 attributes, and compares it with
        a single normal decision tree on the same splits. For each run and F, the N trees
        are built once and every M <= N is selected from them
        (MyRandomForestClassifier.select_best_trees), so M values share the same trees.
    3. compare: compares Dummy (always the most frequent class, the baseline), kNN (all 7
        numeric attributes, min-max normalized, k chosen from a sweep), Naive Bayes (the 4
        selected attributes plus qualifying position and home race), a single decision
        tree, and the random forest with the best N, M, F from the tune stage (both on the
        4 selected attributes). Accuracy alone is misleading here (always predicting "no
        podium" is about 86% accurate), so podium precision, recall, and F1 are reported too.
Usage: python experiments.py [features] [tune] [compare]   (no arguments runs all three;
    writes CSV, JSON, and text files to results/; "compare" needs "tune" to have run first)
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
    make, X, y, normalize = job[3:]
    return evaluate(make, X, y, normalize=normalize)


def subset_jobs(instances):
    """One job per (attribute subset, classifier):
    (heading, csv prefix, classifier name, make classifier, X, y, normalize)."""
    jobs = []
    for name, subset in SUBSETS.items():
        X, y = myutils.build_f1_dataset(instances, subset)
        for clf_name, make in CLASSIFIERS.items():
            jobs.append((name, [name, " ".join(subset)], clf_name, make, X, y, False))
        numeric = [att for att in subset if att in myutils.F1_NUMERIC_ATTRIBUTES]
        X_num, y_num = myutils.build_f1_dataset(instances, numeric, discretize=False)
        jobs.append((name, [name, " ".join(subset)], f"knn (k={KNN_K}, numeric attributes only)",
                     functools.partial(MyKNeighborsClassifier, KNN_K), X_num, y_num, True))
    return jobs


def binning_jobs(instances):
    """One job per (grid position binning, classifier), on the selected attributes."""
    jobs = []
    for scheme, description in POSITION_SCHEMES.items():
        X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES,
                                        position_scheme=scheme)
        for clf_name, make in CLASSIFIERS.items():
            jobs.append((f"{scheme} ({description})", [scheme, description], clf_name,
                         make, X, y, False))
    return jobs


def report(jobs, summaries, path, header):
    """Prints each job's accuracy / F1 (grouped under its heading) and writes all metrics to a CSV."""
    rows = []
    last_heading = None
    for (heading, prefix, clf_name, *_), summary in zip(jobs, summaries):
        if heading != last_heading:
            print(f"  {heading}")
            last_heading = heading
        print(f"    {clf_name:<40}{summary['accuracy']:.3f} / {summary['f1']:.3f}")
        rows.append(prefix + [clf_name] + metric_values(summary))
    myutils.write_csv(path, header + METRIC_HEADER, rows)


def features():
    instances = myutils.load_f1_instances()
    print(f"{len(instances)} instances, podium rate "
          f"{sum(inst['podium'] == 'yes' for inst in instances) / len(instances):.3f}\n")

    # information gain of each attribute
    X, y = myutils.build_f1_dataset(instances, myutils.F1_ATTRIBUTES)
    gains = sorted(((myutils.information_gain(X, y, i), att, len(set(row[i] for row in X)))
                    for i, att in enumerate(myutils.F1_ATTRIBUTES)), reverse=True)
    myutils.write_csv("results/attribute_information_gain.csv",
                      ["attribute", "information_gain", "n_values"],
                      [[att, gain, n_values] for gain, att, n_values in gains])
    print("INFORMATION GAIN (entropy of podium = "
          f"{myutils.compute_entropy([[label] for label in y]):.3f})")
    for gain, att, n_values in gains:
        print(f"  {att:<24}{gain:.4f}   ({n_values} values)")

    # correlation between the numeric attributes (raw values)
    atts = myutils.F1_NUMERIC_ATTRIBUTES
    X_numeric, _ = myutils.build_f1_dataset(instances, atts, discretize=False)
    corr = np.corrcoef(np.array(X_numeric, dtype=float).T)
    myutils.write_csv("results/attribute_correlation.csv", ["attribute"] + atts,
                      [[att] + [float(v) for v in corr[i]] for i, att in enumerate(atts)])
    print(f"\nCORRELATION grid vs qualifying_position: {corr[0][1]:.3f}")

    # attribute subsets and grid position binning. Every (dataset, classifier) evaluation
    # is independent, so they all run in parallel; the results come back in order and are
    # reported section by section
    jobs3, jobs4 = subset_jobs(instances), binning_jobs(instances)
    with ProcessPoolExecutor() as pool:
        summaries3 = pool.map(run_job, jobs3)
        summaries4 = pool.map(run_job, jobs4)

        print("\nATTRIBUTE SUBSETS (mean accuracy / podium F1 over 5 splits)")
        report(jobs3, summaries3, "results/feature_selection.csv",
               ["subset", "attributes", "classifier"])

        print("\nGRID POSITION BINS on the selected attributes (mean accuracy / podium F1)")
        report(jobs4, summaries4, "results/binning_comparison.csv",
               ["grid_bins", "description", "classifier"])

    print("\nwrote results/attribute_information_gain.csv, attribute_correlation.csv, "
          "feature_selection.csv, binning_comparison.csv")


# ---------------------------------------------------------------------------------------
# 2. tune
# ---------------------------------------------------------------------------------------

def tune():
    instances = myutils.load_f1_instances()
    X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES)
    print(f"attributes: {myutils.F1_SELECTED_ATTRIBUTES}")
    print(f"N {N_VALUES}, M {M_VALUES} (and M = N), F {F_VALUES}, {len(SEEDS)} runs each\n")

    runs = {} # (N, M, F) -> list of classification summaries
    tree_runs = []
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
            X, y, random_state=seed)
        tree_clf = MyDecisionTreeClassifier()
        tree_clf.fit(X_train, y_train)
        tree_runs.append(myevaluation.classification_summary(
            y_test, tree_clf.predict(X_test), LABELS, "yes"))
        for F in F_VALUES:
            for N in N_VALUES:
                rf_clf = MyRandomForestClassifier(N=N, M=N, F=F, random_state=seed)
                rf_clf.fit(X_train, y_train)
                for M in sorted({m for m in M_VALUES if m <= N} | {N}):
                    rf_clf.select_best_trees(M)
                    summary = myevaluation.classification_summary(
                        y_test, rf_clf.predict(X_test), LABELS, "yes")
                    runs.setdefault((N, M, F), []).append(summary)
            print(f"  run {seed + 1}/{len(SEEDS)}, F = {F} done")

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

    print("\nTOP 10 SETTINGS (mean over 5 runs)")
    print(f"  {'N':>4}{'M':>5}{'F':>3}{'accuracy':>10}{'std':>7}{'prec':>7}{'recall':>8}{'F1':>7}")
    for (N, M, F), s in ranked[:10]:
        print(f"  {N:>4}{M:>5}{F:>3}{s['accuracy']:>10.3f}{s['accuracy_std']:>7.3f}"
              f"{s['precision']:>7.3f}{s['recall']:>8.3f}{s['f1']:>7.3f}")
    print(f"\nsingle decision tree: accuracy {tree_summary['accuracy']:.3f}, "
          f"podium F1 {tree_summary['f1']:.3f}")
    print(f"best forest confusion matrix (summed over 5 runs, rows = actual {LABELS}):")
    for label, row in zip(LABELS, best["confusion_matrix"]):
        print(f"  {label:>4} {row}")
    print("\nwrote results/rf_tuning_runs.csv, rf_tuning_summary.csv, rf_best.json")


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
    print(f"decision tree and random forest: {myutils.F1_SELECTED_ATTRIBUTES}")
    print(f"Naive Bayes:                     {myutils.F1_NAIVE_BAYES_ATTRIBUTES}")
    print(f"kNN:                             {myutils.F1_KNN_ATTRIBUTES}\n")

    # kNN: choose k
    print("kNN k SWEEP (mean accuracy / podium F1)")
    k_results = {}
    for k in K_VALUES:
        k_results[k] = evaluate(lambda k=k: MyKNeighborsClassifier(k), X_numeric, y, normalize=True)
        print(f"  k = {k:<4}{k_results[k]['accuracy']:.3f} / {k_results[k]['f1']:.3f}")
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
    lines = ["Confusion matrices summed over 5 random stratified splits "
             f"({sum(sum(row) for row in results['Decision tree']['confusion_matrix'])} "
             "test predictions in total).",
             "Rows = actual class, columns = predicted class.", ""]
    for name, s in results.items():
        (tp, fn), (fp, tn) = s["confusion_matrix"]
        lines += [name,
                  f"{'':>14}{'pred yes':>10}{'pred no':>10}",
                  f"{'actual yes':>14}{tp:>10}{fn:>10}",
                  f"{'actual no':>14}{fp:>10}{tn:>10}",
                  f"accuracy {s['accuracy']:.3f}, podium precision {s['precision']:.3f}, "
                  f"recall {s['recall']:.3f}, F1 {s['f1']:.3f}", ""]
    with open("results/confusion_matrices.txt", "w", encoding="utf-8") as outfile:
        outfile.write("\n".join(lines))

    print("\nCLASSIFIER COMPARISON (mean over 5 runs)")
    print(f"  {'classifier':<36}{'accuracy':>9}{'std':>7}{'prec':>7}{'recall':>8}{'F1':>7}")
    for name, s in results.items():
        print(f"  {name:<36}{s['accuracy']:>9.3f}{s['accuracy_std']:>7.3f}"
              f"{s['precision']:>7.3f}{s['recall']:>8.3f}{s['f1']:>7.3f}")
    print("\nwrote results/knn_k_sweep.csv, classifier_comparison.csv, confusion_matrices.txt")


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
        print()


if __name__ == "__main__":
    main()
