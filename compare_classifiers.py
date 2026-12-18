"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Compares the classifiers, all evaluated on the same 5 random stratified
    splits (1/3 test set, seeds 0-4):
        Dummy (always the most frequent class, the baseline), kNN (all 7 numeric
        attributes, min-max normalized, k chosen from a sweep), Naive Bayes (the 4 selected
        attributes plus qualifying position and home race), a single decision tree, and
        the random forest with the best N, M, F from tune_random_forest.py (both on the
        4 selected attributes).
    Accuracy alone is misleading here (always predicting "no podium" is about 86%
    accurate), so podium precision, recall, and F1 are reported too.
Usage: python compare_classifiers.py   (run tune_random_forest.py first; writes to results/)
"""
import json
import os

from mysklearn import myutils, myevaluation
from mysklearn.myclassifiers import MyDummyClassifier, MyKNeighborsClassifier, \
    MyNaiveBayesClassifier, MyDecisionTreeClassifier, MyRandomForestClassifier

SEEDS = range(5)
K_VALUES = [1, 5, 11, 15, 21, 31, 51]
LABELS = myutils.F1_LABELS
METRIC_HEADER = ["accuracy", "accuracy_std", "podium_precision", "podium_recall", "podium_f1"]


def evaluate(make_classifier, X, y, normalize=False):
    """Mean metrics of a classifier over the 5 stratified splits."""
    return myevaluation.summarize_runs(myevaluation.evaluate_on_splits(
        make_classifier, X, y, SEEDS, LABELS, "yes", normalize=normalize))


def main():
    os.makedirs("results", exist_ok=True)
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
                      [[k, s["accuracy"], s["accuracy_std"], s["precision"], s["recall"], s["f1"]]
                       for k, s in k_results.items()])
    best_k = max(K_VALUES, key=lambda k: (round(k_results[k]["accuracy"], 4), k_results[k]["f1"]))

    N, M, F = rf_best["N"], rf_best["M"], rf_best["F"]
    # each split's forest is seeded with that split's seed, the same as in
    # tune_random_forest.py, so the forest results match the tuning results
    forest_seeds = iter(SEEDS)
    results = {
        "Dummy (most frequent)": evaluate(MyDummyClassifier, X, y),
        f"kNN (k = {best_k})": k_results[best_k],
        "Naive Bayes": evaluate(MyNaiveBayesClassifier, X_bayes, y),
        "Decision tree": evaluate(MyDecisionTreeClassifier, X, y),
        f"Random forest (N = {N}, M = {M}, F = {F})": evaluate(
            lambda: MyRandomForestClassifier(N=N, M=M, F=F, random_state=next(forest_seeds)), X, y),
    }

    myutils.write_csv("results/classifier_comparison.csv", ["classifier"] + METRIC_HEADER +
                      ["tp", "fn", "fp", "tn"],
                      [[name, s["accuracy"], s["accuracy_std"], s["precision"], s["recall"],
                        s["f1"]] + s["confusion_matrix"][0] + s["confusion_matrix"][1]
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


if __name__ == "__main__":
    main()
