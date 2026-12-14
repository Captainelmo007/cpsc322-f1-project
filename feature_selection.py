"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Feature selection and discretization experiments for podium prediction.
    1. Information gain of each (discretized) attribute on the whole dataset.
    2. Correlation between the numeric attributes (finds redundant attributes).
    3. Attribute subsets: decision tree, Naive Bayes, random forest, and kNN on each.
    4. Discretization: three ways of binning grid position, on the selected attributes.
    Every evaluation averages 5 random stratified splits (1/3 test set, seeds 0-4).
Usage: python feature_selection.py   (writes CSV files to results/)
"""
import os

import numpy as np

from mysklearn import myutils, myevaluation
from mysklearn.myclassifiers import MyDecisionTreeClassifier, MyNaiveBayesClassifier, \
    MyRandomForestClassifier, MyKNeighborsClassifier

SEEDS = range(5)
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


def make_rf():
    """New random forest with the fixed comparison settings."""
    return MyRandomForestClassifier(random_state=0, **RF_SETTINGS)


def evaluate(make_classifier, X, y, normalize=False):
    """Mean metrics of a classifier over the 5 stratified splits."""
    runs = myevaluation.evaluate_on_splits(make_classifier, X, y, SEEDS, myutils.F1_LABELS,
                                           "yes", normalize=normalize)
    return myevaluation.summarize_runs(runs)


def metric_row(prefix, summary):
    """CSV row: prefix columns followed by the mean metrics."""
    return prefix + [summary["accuracy"], summary["accuracy_std"], summary["precision"],
                     summary["recall"], summary["f1"]]


METRIC_HEADER = ["accuracy", "accuracy_std", "podium_precision", "podium_recall", "podium_f1"]


def main():
    os.makedirs("results", exist_ok=True)
    instances = myutils.load_f1_instances()
    print(f"{len(instances)} instances, podium rate "
          f"{sum(inst['podium'] == 'yes' for inst in instances) / len(instances):.3f}\n")

    # 1. information gain of each attribute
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

    # 2. correlation between the numeric attributes (raw values)
    atts = myutils.F1_NUMERIC_ATTRIBUTES
    X_numeric, _ = myutils.build_f1_dataset(instances, atts, discretize=False)
    corr = np.corrcoef(np.array(X_numeric, dtype=float).T)
    myutils.write_csv("results/attribute_correlation.csv", ["attribute"] + atts,
                      [[att] + [float(v) for v in corr[i]] for i, att in enumerate(atts)])
    print(f"\nCORRELATION grid vs qualifying_position: {corr[0][1]:.3f}")

    # 3. attribute subsets
    print("\nATTRIBUTE SUBSETS (mean accuracy / podium F1 over 5 splits)")
    rows = []
    for name, subset in SUBSETS.items():
        X, y = myutils.build_f1_dataset(instances, subset)
        results = {"decision tree": evaluate(MyDecisionTreeClassifier, X, y),
                   "naive bayes": evaluate(MyNaiveBayesClassifier, X, y),
                   "random forest": evaluate(make_rf, X, y)}
        numeric = [att for att in subset if att in myutils.F1_NUMERIC_ATTRIBUTES]
        X_num, y_num = myutils.build_f1_dataset(instances, numeric, discretize=False)
        results[f"knn (k={KNN_K}, numeric attributes only)"] = evaluate(
            lambda: MyKNeighborsClassifier(KNN_K), X_num, y_num, normalize=True)
        print(f"  {name}")
        for clf_name, summary in results.items():
            rows.append(metric_row([name, " ".join(subset), clf_name], summary))
            print(f"    {clf_name:<40}{summary['accuracy']:.3f} / {summary['f1']:.3f}")
    myutils.write_csv("results/feature_selection.csv",
                      ["subset", "attributes", "classifier"] + METRIC_HEADER, rows)

    # 4. discretization of grid position on the selected attributes
    print("\nGRID POSITION BINS on the selected attributes (mean accuracy / podium F1)")
    rows = []
    for scheme, description in POSITION_SCHEMES.items():
        X, y = myutils.build_f1_dataset(instances, myutils.F1_SELECTED_ATTRIBUTES,
                                        position_scheme=scheme)
        print(f"  {scheme} ({description})")
        for clf_name, make in [("decision tree", MyDecisionTreeClassifier),
                               ("naive bayes", MyNaiveBayesClassifier),
                               ("random forest", make_rf)]:
            summary = evaluate(make, X, y)
            rows.append(metric_row([scheme, description, clf_name], summary))
            print(f"    {clf_name:<40}{summary['accuracy']:.3f} / {summary['f1']:.3f}")
    myutils.write_csv("results/binning_comparison.csv",
                      ["grid_bins", "description", "classifier"] + METRIC_HEADER, rows)
    print("\nwrote results/attribute_information_gain.csv, attribute_correlation.csv, "
          "feature_selection.csv, binning_comparison.csv")


if __name__ == "__main__":
    main()
