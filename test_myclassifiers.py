"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Unit tests for the mysklearn classifiers: decision tree (interview and
    iPhone datasets), random forest (interview dataset, N = 20, M = 7, F = 2), kNN,
    Dummy, and Naive Bayes.
"""

import numpy as np

from mysklearn.myclassifiers import MyDecisionTreeClassifier,\
    MyKNeighborsClassifier,\
    MyDummyClassifier,\
    MyNaiveBayesClassifier,    MyRandomForestClassifier

# interview dataset (14 instances, traced in class)
header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
X_train_interview = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"]
]
y_train_interview = ["False", "False", "True", "True", "True", "False", "True",
                     "False", "True", "True", "True", "True", "True", "False"]

# note: this tree uses the generic "att#" attribute labels because fit() does not
# and should not accept attribute names
# note: the attribute values are sorted alphabetically
tree_interview = \
        ["Attribute", "att0",
            ["Value", "Junior",
                ["Attribute", "att3",
                    ["Value", "no",
                        ["Leaf", "True", 3, 5]
                    ],
                    ["Value", "yes",
                        ["Leaf", "False", 2, 5]
                    ]
                ]
            ],
            ["Value", "Mid",
                ["Leaf", "True", 4, 14]
            ],
            ["Value", "Senior",
                ["Attribute", "att2",
                    ["Value", "no",
                        ["Leaf", "False", 3, 5]
                    ],
                    ["Value", "yes",
                        ["Leaf", "True", 2, 5]
                    ]
                ]
            ]
        ]

# LA6 iPhone dataset (15 instances)
# standing: 1 = lower division, 2 = upper division
# job_status: 1 = none, 2 = < 20 hrs, 3 = >= 20 hrs
header_iphone = ["standing", "job_status", "credit_rating", "buys_iphone"]
X_train_iphone = [
    [1, 3, "fair"],
    [1, 3, "excellent"],
    [2, 3, "fair"],
    [2, 2, "fair"],
    [2, 1, "fair"],
    [2, 1, "excellent"],
    [2, 1, "excellent"],
    [1, 2, "fair"],
    [1, 1, "fair"],
    [2, 2, "fair"],
    [1, 2, "excellent"],
    [2, 2, "excellent"],
    [2, 3, "fair"],
    [2, 2, "excellent"],
    [2, 3, "fair"]
]
y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no",
                  "yes", "yes", "yes", "yes", "yes", "no", "yes"]

# desk check solution tree (see the notes in the PA7 notebook):
# root split on att0 (standing) since it has the lowest E_new (0.80 vs 0.91 and 0.86)
# standing == 2, credit_rating == "excellent" has 2 "yes" and 2 "no"; splitting it on
# job_status leaves an empty partition (job_status == 3), so it becomes a majority vote
# leaf instead, and the 2-2 tie goes to "no" (alphabetically first)
tree_iphone = \
        ["Attribute", "att0",
            ["Value", 1,
                ["Attribute", "att1",
                    ["Value", 1,
                        ["Leaf", "yes", 1, 5]
                    ],
                    ["Value", 2,
                        ["Attribute", "att2",
                            ["Value", "excellent",
                                ["Leaf", "yes", 1, 2]
                            ],
                            ["Value", "fair",
                                ["Leaf", "no", 1, 2]
                            ]
                        ]
                    ],
                    ["Value", 3,
                        ["Leaf", "no", 2, 5]
                    ]
                ]
            ],
            ["Value", 2,
                ["Attribute", "att2",
                    ["Value", "excellent",
                        ["Leaf", "no", 4, 10]
                    ],
                    ["Value", "fair",
                        ["Leaf", "yes", 6, 10]
                    ]
                ]
            ]
        ]

def test_decision_tree_classifier_fit():
    # interview dataset
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_interview, y_train_interview)
    assert tree_clf.tree == tree_interview

    # iPhone dataset
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_iphone, y_train_iphone)
    assert tree_clf.tree == tree_iphone

def test_decision_tree_classifier_predict():
    # interview dataset (C Attribute Selection Lab Task #2)
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_interview, y_train_interview)
    X_test_interview = [["Junior", "Java", "yes", "no"], ["Junior", "Java", "yes", "yes"]]
    assert tree_clf.predict(X_test_interview) == ["True", "False"]

    # iPhone dataset (same two unseen instances as LA6)
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_iphone, y_train_iphone)
    X_test_iphone = [[2, 2, "fair"], [1, 1, "excellent"]]
    assert tree_clf.predict(X_test_iphone) == ["yes", "yes"]

# example #1 (4 instances)
X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
y_train_class_example1 = ["bad", "bad", "good", "good"]

# example #2 (8 instances)
# assume normalized
X_train_class_example2 = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]]

y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

# from Bramer
header_bramer_example = ["Attribute 1", "Attribute 2"]
X_train_bramer_example = [
    [0.8, 6.3],
    [1.4, 8.1],
    [2.1, 7.4],
    [2.6, 14.3],
    [6.8, 12.6],
    [8.8, 9.8],
    [9.2, 11.6],
    [10.8, 9.6],
    [11.8, 9.9],
    [12.4, 6.5],
    [12.8, 1.1],
    [14.0, 19.9],
    [14.2, 18.5],
    [15.6, 17.4],
    [15.8, 12.2],
    [16.6, 6.7],
    [17.4, 4.5],
    [18.2, 6.9],
    [19.0, 3.4],
    [19.6, 11.1]]

y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
           "-", "-", "+", "+", "+", "-", "+"]

def test_kneighbors_classifier_kneighbors():
    # Case A: example 1 (4 instances), k = 3
    X_test_example1 = [[0.33, 1]]
    expected_distances_example1 = [[0.670, 1.000, 1.053]]
    expected_indices_example1 = [[0, 2, 3]]
    kn = MyKNeighborsClassifier(3)
    kn.fit(X_train_class_example1, y_train_class_example1)
    dists, indices = kn.kneighbors(X_test_example1)
    assert np.allclose(dists, expected_distances_example1, atol=1e-3)
    assert indices == expected_indices_example1

    # Case B: example 2 (8 instances), k = 3
    X_test_example2 = [[2, 3]]
    expected_distances_example2 = [[1.414, 1.414, 2.000]]
    expected_indices_example2 = [[0, 4, 6]]
    kn.fit(X_train_class_example2, y_train_class_example2)
    dists2, indices2 = kn.kneighbors(X_test_example2)
    assert np.allclose(dists2, expected_distances_example2, atol=1e-3)
    assert indices2 == expected_indices_example2

    # Case C: Bramer 3.6 exercise 2 (20 instances), k = 5
    X_test_bramer_example = [[9.1, 11.0]]
    expected_distances_bramer_example = [[0.608, 1.237, 2.202, 2.802, 2.915]]
    expected_indices_bramer_example = [[6, 5, 7, 4, 8]]
    kn2 = MyKNeighborsClassifier(5)
    kn2.fit(X_train_bramer_example, y_train_bramer_example)
    dists3, indices3 = kn2.kneighbors(X_test_bramer_example)
    assert np.allclose(dists3, expected_distances_bramer_example, atol=1e-3)
    assert indices3 == expected_indices_bramer_example

def test_kneighbors_classifier_predict():
    # Case A: example 1 (4 instances), k = 3
    X_test_example1 = [[0.33, 1]]
    kn = MyKNeighborsClassifier(3)
    kn.fit(X_train_class_example1, y_train_class_example1)
    assert kn.predict(X_test_example1) == ["good"]


    # Case B: example 2 (8 instances), k = 3
    X_test_example2 = [[2, 3]]
    kn.fit(X_train_class_example2, y_train_class_example2)
    assert kn.predict(X_test_example2) == ["yes"]

    # Case C: Bramer 3.6 exercise 2 (20 instances), k = 5
    X_test_bramer_example = [[9.1, 11.0]]
    kn2 = MyKNeighborsClassifier(5)
    kn2.fit(X_train_bramer_example, y_train_bramer_example)
    assert kn2.predict(X_test_bramer_example) == ["+"]

def test_dummy_classifier_fit():
    np.random.seed(0)
    X_train = [[val] for val in range(100)]

    # Case A: "yes" should be more frequent than "no"
    y_train_a = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    dc1 = MyDummyClassifier()
    dc1.fit(X_train, y_train_a)
    assert dc1.most_common_label == "yes"
    # Case B: "no" should be more frequent than "yes" and "maybe"
    y_train_b = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    dc2 = MyDummyClassifier()
    dc2.fit(X_train, y_train_b)
    assert dc2.most_common_label == "no"
    # Case C: 
    y_train_c = list(np.random.choice(["gold", "silver", "bronze"], 100, replace=True, p=[0.1, 0.3, 0.6]))
    dc3 = MyDummyClassifier()
    dc3.fit(X_train, y_train_c)
    assert dc3.most_common_label == "bronze"
def test_dummy_classifier_predict():
    np.random.seed(0)
    X_train = [[val] for val in range(100)]

    # Case A: "yes" should be more frequent than "no"
    y_train_a = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    dc1 = MyDummyClassifier()
    dc1.fit(X_train, y_train_a)
    predictions = dc1.predict(X_train)
    for prediction in predictions:
        assert prediction == "yes"
    # Case B: "no" should be more frequent than "yes" and "maybe"
    y_train_b = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    dc2 = MyDummyClassifier()
    dc2.fit(X_train, y_train_b)
    predictions2 = dc2.predict(X_train)
    for prediction in predictions2:
        assert prediction == "no"
    # Case C:
    y_train_c = list(np.random.choice(["gold", "silver", "bronze"], 100, replace=True, p=[0.1, 0.3, 0.6]))
    dc3 = MyDummyClassifier()
    dc3.fit(X_train, y_train_c)
    predictions3 = dc3.predict(X_train)
    for prediction in predictions3:
        assert prediction == "bronze"

# in-class Naive Bayes example (lab task #1)
X_train_inclass_example = [
    [1, 5], # yes
    [2, 6], # yes
    [1, 5], # no
    [1, 5], # no
    [1, 6], # yes
    [2, 6], # no
    [1, 5], # yes
    [1, 6] # yes
]
y_train_inclass_example = ["yes", "yes", "no", "no", "yes", "no", "yes", "yes"]
inclass_col_values = [[1, 2], [5, 6]]
inclass_counts = {"yes": [[4, 1], [2, 3]],
                  "no":  [[2, 1], [2, 1]]}

# LA7 iPhone dataset: X_train_iphone / y_train_iphone defined above
iphone_col_values = [[1, 2], [1, 2, 3], ["fair", "excellent"]]
iphone_counts = {"yes": [[2, 8], [3, 4, 3], [7, 3]],
                 "no":  [[3, 2], [1, 2, 2], [2, 3]]}

# Bramer 3.2 train dataset
header_train = ["day", "season", "wind", "rain"]
X_train_train = [
    ["weekday", "spring", "none", "none"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "high", "heavy"],
    ["saturday", "summer", "normal", "none"],
    ["weekday", "autumn", "normal", "none"],
    ["holiday", "summer", "high", "slight"],
    ["sunday", "summer", "normal", "none"],
    ["weekday", "winter", "high", "heavy"],
    ["weekday", "summer", "none", "slight"],
    ["saturday", "spring", "high", "heavy"],
    ["weekday", "summer", "high", "slight"],
    ["saturday", "winter", "normal", "none"],
    ["weekday", "summer", "high", "none"],
    ["weekday", "winter", "normal", "heavy"],
    ["saturday", "autumn", "high", "slight"],
    ["weekday", "autumn", "none", "heavy"],
    ["holiday", "spring", "normal", "slight"],
    ["weekday", "spring", "normal", "none"],
    ["weekday", "spring", "normal", "slight"]
]
y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                 "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                 "very late", "on time", "on time", "on time", "on time", "on time"]
train_col_values = [["weekday", "saturday", "sunday", "holiday"],
                    ["spring", "summer", "autumn", "winter"],
                    ["none", "high", "normal"],
                    ["none", "slight", "heavy"]]
train_counts = {"on time":   [[9, 2, 1, 2], [4, 6, 2, 2], [5, 4, 5], [5, 8, 1]],
                "late":      [[1, 1, 0, 0], [0, 0, 0, 2], [0, 1, 1], [1, 0, 1]],
                "very late": [[3, 0, 0, 0], [0, 0, 1, 2], [0, 1, 2], [1, 0, 2]],
                "cancelled": [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0], [0, 0, 1]]}

def assert_naive_bayes_fit(X_train, y_train, col_values, counts):
    """Fits a MyNaiveBayesClassifier and checks its priors and conditionals against desk-check counts.

    Args:
        col_values(list of list of obj): the possible values of each attribute column
        counts(dict): {label: [[count of each value] for each column]}
    """
    nb_clf = MyNaiveBayesClassifier()
    nb_clf.fit(X_train, y_train)
    totals = {label: sum(label_counts[0]) for label, label_counts in counts.items()}
    assert nb_clf.priors == {label: n / len(y_train) for label, n in totals.items()}
    assert nb_clf.conditionals == {
        label: [{value: count / totals[label] for value, count in zip(values, col_counts)}
                for values, col_counts in zip(col_values, label_counts)]
        for label, label_counts in counts.items()}

def test_naive_bayes_classifier_fit():
    assert_naive_bayes_fit(X_train_inclass_example, y_train_inclass_example, inclass_col_values, inclass_counts)
    assert_naive_bayes_fit(X_train_iphone, y_train_iphone, iphone_col_values, iphone_counts)
    assert_naive_bayes_fit(X_train_train, y_train_train, train_col_values, train_counts)

def test_naive_bayes_classifier_predict():
    nb_clf = MyNaiveBayesClassifier()
    nb_clf.fit(X_train_inclass_example, y_train_inclass_example)
    assert nb_clf.predict([[1, 5]]) == ["yes"]

    nb_clf = MyNaiveBayesClassifier()
    nb_clf.fit(X_train_iphone, y_train_iphone)
    assert nb_clf.predict([[2, 2, "fair"], [1, 1, "excellent"]]) == ["yes", "no"]

    nb_clf = MyNaiveBayesClassifier()
    nb_clf.fit(X_train_train, y_train_train)
    assert nb_clf.predict([["weekday", "winter", "high", "heavy"]]) == ["very late"]
    assert nb_clf.predict([["weekday", "summer", "high", "heavy"], ["sunday", "summer", "normal", "slight"]]) == ["on time", "on time"]

# ---------------------------------------------------------------- final project: random forest support
def test_decision_tree_classifier_fit_random_attribute_subsets():
    # F >= the number of attributes: every remaining attribute is a candidate at every
    # node, so the tree is the normal TDIDT tree
    tree_clf = MyDecisionTreeClassifier(max_features=4, random_state=0)
    tree_clf.fit(X_train_interview, y_train_interview)
    assert tree_clf.tree == tree_interview

    # the same random_state gives the same tree
    tree_a = MyDecisionTreeClassifier(max_features=2, random_state=3)
    tree_a.fit(X_train_interview, y_train_interview)
    tree_b = MyDecisionTreeClassifier(max_features=2, random_state=3)
    tree_b.fit(X_train_interview, y_train_interview)
    assert tree_a.tree == tree_b.tree

    # F = 1: the root splits on one randomly chosen attribute, so different seeds
    # give different roots (the normal tree always splits on att0 first)
    roots = set()
    for seed in range(20):
        tree_clf = MyDecisionTreeClassifier(max_features=1, random_state=seed)
        tree_clf.fit(X_train_interview, y_train_interview)
        assert tree_clf.tree[0] in ("Attribute", "Leaf")
        if tree_clf.tree[0] == "Attribute":
            roots.add(tree_clf.tree[1])
    assert len(roots) > 1

def test_decision_tree_classifier_predict_unseen_value():
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_interview, y_train_interview)
    # "Intern" is not a value of att0 (the root): fall back to the majority class of
    # the whole tree's leaves (True 3 + 4 + 2 = 9, False 2 + 3 = 5)
    # "maybe" is not a value of att2 (Senior subtree): majority of that subtree (False 3, True 2)
    X_test = [["Intern", "Java", "yes", "no"], ["Senior", "Java", "maybe", "no"]]
    assert tree_clf.predict(X_test) == ["True", "False"]

# ---------------------------------------------------------------- final project: random forest
# interview dataset with N = 20 trees, M = 7 kept, F = 2 attributes per node
def majority_label(labels):
    """Most frequent label; ties go to the alphabetically first label."""
    return sorted(set(labels), key=lambda label: (-labels.count(label), label))[0]

def test_random_forest_classifier_fit():
    rf_clf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf_clf.fit(X_train_interview, y_train_interview)

    # N trees are generated, each with a validation (out of bag) accuracy
    assert len(rf_clf.candidate_accuracies) == 20
    for accuracy in rf_clf.candidate_accuracies:
        assert 0.0 <= accuracy <= 1.0

    # the forest keeps the M most accurate of the N trees, best first
    assert len(rf_clf.trees) == 7
    assert rf_clf.tree_accuracies == sorted(rf_clf.candidate_accuracies, reverse=True)[:7]

    # every tree is a decision tree that picks from F random attributes at each node
    for tree_clf in rf_clf.trees:
        assert isinstance(tree_clf, MyDecisionTreeClassifier)
        assert tree_clf.max_features == 2
        assert tree_clf.tree is not None

    # the trees are built from different bootstrap samples, so they are not all the same
    assert len({str(tree_clf.tree) for tree_clf in rf_clf.trees}) > 1

    # the same random_state gives the same forest
    rf_clf2 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf_clf2.fit(X_train_interview, y_train_interview)
    assert [t.tree for t in rf_clf.trees] == [t.tree for t in rf_clf2.trees]
    assert rf_clf.candidate_accuracies == rf_clf2.candidate_accuracies

def test_random_forest_classifier_predict():
    rf_clf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf_clf.fit(X_train_interview, y_train_interview)
    X_test = [["Junior", "Java", "yes", "no"], ["Junior", "Java", "yes", "yes"],
              ["Mid", "Python", "no", "no"], ["Senior", "R", "yes", "yes"]]

    # each prediction is the simple majority vote of the M trees in the forest
    y_predicted = rf_clf.predict(X_test)
    assert len(y_predicted) == len(X_test)
    tree_predictions = [tree_clf.predict(X_test) for tree_clf in rf_clf.trees]
    for i, prediction in enumerate(y_predicted):
        votes = [predictions[i] for predictions in tree_predictions]
        assert prediction == majority_label(votes)

    # if every training instance has the same label, the forest predicts that label
    rf_clf = MyRandomForestClassifier(N=5, M=3, F=2, random_state=1)
    rf_clf.fit(X_train_interview, ["True"] * len(X_train_interview))
    assert rf_clf.predict(X_test) == ["True"] * len(X_test)
