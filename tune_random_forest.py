"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Tunes MyRandomForestClassifier's N (trees generated), M (trees kept), and
    F (random attributes per node) on the selected F1 attributes.
    Each setting runs 5 times, each on a different random stratified split (1/3 test set),
    and is compared with a single normal decision tree on the same splits.
    For each run and F, the N trees are built once and every M <= N is selected from
    them (MyRandomForestClassifier.select_best_trees), so M values share the same trees.
Usage: python tune_random_forest.py   (writes CSV and JSON files to results/)
"""
import json
import os

from mysklearn import myutils, myevaluation
from mysklearn.myclassifiers import MyDecisionTreeClassifier, MyRandomForestClassifier

SEEDS = range(5)
N_VALUES = [10, 25, 50, 100, 250, 500]
M_VALUES = [1, 5, 15, 25, 50, 100, 250]
F_VALUES = [1, 2, 3, 4]
LABELS = myutils.F1_LABELS


def main():
    os.makedirs("results", exist_ok=True)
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
    myutils.write_csv("results/rf_tuning_summary.csv",
                      ["N", "M", "F", "accuracy", "accuracy_std", "podium_precision",
                       "podium_recall", "podium_f1"],
                      [[N, M, F, s["accuracy"], s["accuracy_std"], s["precision"], s["recall"],
                        s["f1"]] for (N, M, F), s in ranked])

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


if __name__ == "__main__":
    main()
