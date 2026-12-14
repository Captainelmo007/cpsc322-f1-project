"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Classifier evaluation functions for the mysklearn package: train/test
    splitting (including a random stratified split), k-fold and bootstrap sampling,
    accuracy, confusion matrix, precision, recall, and F1 metrics. First written for PA6/PA7.
"""

import numpy as np # use numpy's random number generation

from mysklearn import myutils

def train_test_split(X, y, test_size=0.33, random_state=None, shuffle=True):
    """Split dataset into train and test sets based on a test set size.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float or int): float for proportion of dataset to be in test set (e.g. 0.33 for a 2:1 split)
            or int for absolute number of instances to be in test set (e.g. 5 for 5 instances in test set)
        random_state(int): integer used for seeding a random number generator for reproducible results
            Use random_state to seed your random number generator
                you can use the math module or use numpy for your generator
                choose one and consistently use that generator throughout your code
        shuffle(bool): whether or not to randomize the order of the instances before splitting
            Shuffle the rows in X and y before splitting and be sure to maintain the parallel order of X and y!!

    Returns:
        X_train(list of list of obj): The list of training samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Note:
        Loosely based on sklearn's train_test_split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    """
    n = len(X)
    if isinstance(test_size, float):
        n_test = int(np.ceil(n * test_size))
    else:
        n_test = test_size
    indices = list(range(n))
    np.random.seed(random_state)
    if shuffle:
        for i in range(n):
            j = np.random.randint(0,n)
            indices[i], indices[j] = indices[j], indices[i]

    split = n - n_test
    X_train = [X[i] for i in indices[:split]]
    X_test = [X[i] for i in indices[split:]]
    y_train = [y[i] for i in indices[:split]]
    y_test = [y[i] for i in indices[split:]]
    return X_train, X_test, y_train, y_test

def stratified_train_test_split(X, y, test_size=1/3, random_state=None):
    """Split dataset into a random stratified test set and a "remainder" (training) set.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float): proportion of each class to put in the test set (e.g. 1/3)
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_train(list of list of obj): The list of training (remainder) samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Notes:
        Each class label is shuffled separately and round(test_size * class count) of its
            instances go to the test set, so both sets keep the original class distribution.
        Instances keep their original relative order within each set.
    """
    rng = np.random.default_rng(random_state)
    indices_by_label = {}
    for i, label in enumerate(y):
        indices_by_label.setdefault(label, []).append(i)

    test_indices = set()
    for label in sorted(indices_by_label, key=str):
        label_indices = indices_by_label[label]
        n_test = int(len(label_indices) * test_size + 0.5) # round half up
        chosen = rng.choice(len(label_indices), size=n_test, replace=False)
        test_indices.update(label_indices[int(j)] for j in chosen)

    X_train = [X[i] for i in range(len(X)) if i not in test_indices]
    X_test = [X[i] for i in range(len(X)) if i in test_indices]
    y_train = [y[i] for i in range(len(y)) if i not in test_indices]
    y_test = [y[i] for i in range(len(y)) if i in test_indices]
    return X_train, X_test, y_train, y_test

def kfold_split(X, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into cross validation folds.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        The first n_samples % n_splits folds have size n_samples // n_splits + 1,
            other folds have size n_samples // n_splits, where n_samples is the number of samples
            (e.g. 11 samples and 4 splits, the sizes of the 4 folds are 3, 3, 3, 2 samples)
        Loosely based on sklearn's KFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
    """
    n = len(X)
    indices = list(range(n))
    if shuffle:
        np.random.seed(random_state)
        for i in range(n):
            j = np.random.randint(0,n)
            indices[i], indices[j] = indices[j], indices[i]
    folds = []
    b = n // n_splits + 1
    b2 = n // n_splits
    fh = n % n_splits
    start = 0
    for i in range(fh):
        j = start + b
        test = indices[start: j]
        train = indices[:start] + indices[j:]
        folds.append((train, test))
        start = j

    for i in range(n_splits - fh):
        j = start + b2
        test = indices[start: j]
        train = indices[:start] + indices[j:]
        folds.append((train, test))
        start = j
    return folds

# BONUS function
def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    # The bonus is not implemented, so the arguments are intentionally unused.
    # pylint: disable=unused-argument
    return []

def bootstrap_sample(X, y=None, n_samples=None, random_state=None):
    """Split dataset into bootstrapped training set and out of bag test set.

    Args:
        X(list of list of obj): The list of samples
        y(list of obj): The target y values (parallel to X)
            Default is None (in this case, the calling code only wants to sample X)
        n_samples(int): Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of X.
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_sample(list of list of obj): The list of samples
        X_out_of_bag(list of list of obj): The list of "out of bag" samples (e.g. left-over samples)
        y_sample(list of obj): The list of target y values sampled (parallel to X_sample)
            None if y is None
        y_out_of_bag(list of obj): The list of target y values "out of bag" (parallel to X_out_of_bag)
            None if y is None
    Notes:
        Loosely based on sklearn's resample():
            https://scikit-learn.org/stable/modules/generated/sklearn.utils.resample.html
        Sample indexes of X with replacement, then build X_sample and X_out_of_bag
            as lists of instances using sampled indexes (use same indexes to build
            y_sample and y_out_of_bag)
    """
    if n_samples == None:
        n_samples = len(X)
    np.random.seed(random_state)
    sample = []

    for _ in range(n_samples):
        j = np.random.randint(0, len(X))
        sample.append(j)
    X_sample = []
    sampled = set(sample)
    y_sample = []
    y_out_of_bag = []
    X_out_of_bag = []
    for j in sample:
        X_sample.append(X[j])
        y_sample.append(y[j])

    for i in range(len(X)):
        if i not in sampled:
            X_out_of_bag.append(X[i])
            y_out_of_bag.append(y[i])


    return X_sample, X_out_of_bag, y_sample, y_out_of_bag

def confusion_matrix(y_true, y_pred, labels):
    """Compute confusion matrix to evaluate the accuracy of a classification.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of str): The list of all possible target y labels used to index the matrix

    Returns:
        matrix(list of list of int): Confusion matrix whose i-th row and j-th column entry
            indicates the number of samples with true label being i-th class
            and predicted label being j-th class

    Notes:
        Loosely based on sklearn's confusion_matrix():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    grid = [[0 for _ in range(len(labels))] for _ in range(len(labels))]
    zipped = zip(y_true, y_pred)
    for t, p in zipped:
        grid[labels.index(t)][labels.index(p)] += 1

    return grid

def accuracy_score(y_true, y_pred, normalize=True):
    """Compute the classification prediction accuracy score.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        normalize(bool): If False, return the number of correctly classified samples.
            Otherwise, return the fraction of correctly classified samples.

    Returns:
        score(float): If normalize == True, return the fraction of correctly classified samples (float),
            else returns the number of correctly classified samples (int).

    Notes:
        Loosely based on sklearn's accuracy_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
    """
    l= len(y_pred)
    count = 0
    for i in range(l):
        if y_true[i] == y_pred[i]:
            count += 1
    if normalize:
        return count/len(y_true)
    else:
        return count

def fit_and_predict(classifier, X_train, y_train, X_test, normalize=False):
    """Fits a classifier on a training set and predicts a test set.

    Args:
        classifier(obj): A classifier with fit() and predict() methods
        X_train(list of list of numeric vals): The training samples
        y_train(list of obj): The training target y values (parallel to X_train)
        X_test(list of list of numeric vals): The testing samples
        normalize(bool): Whether to min-max normalize X_train and X_test
            using the training set's mins and maxes

    Returns:
        y_pred(list of obj): The predicted target y values (parallel to X_test)
    """
    if normalize:
        mins, maxes = myutils.compute_min_max(X_train)
        X_train = myutils.normalize_min_max(X_train, mins, maxes)
        X_test = myutils.normalize_min_max(X_test, mins, maxes)
    classifier.fit(X_train, y_train)
    return classifier.predict(X_test)

def random_subsample(X, y, classifier, k=10, test_size=0.33, normalize=False):
    """Estimates a classifier's accuracy using random sub-sampling.

    Args:
        X(list of list of numeric vals): The list of samples
        y(list of obj): The target y values (parallel to X)
        classifier(obj): A classifier with fit() and predict() methods
        k(int): The number of random train/test splits to average over
        test_size(float): The proportion of the dataset in each test set
        normalize(bool): Whether to min-max normalize X (see fit_and_predict())

    Returns:
        accuracy(float): The average accuracy over the k splits
        error_rate(float): 1 - accuracy
    """
    total_accuracy = 0.0
    for i in range(k):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=i)
        y_pred = fit_and_predict(classifier, X_train, y_train, X_test, normalize)
        total_accuracy += accuracy_score(y_test, y_pred)
    accuracy = total_accuracy / k
    return accuracy, 1 - accuracy

def cross_val_predict(X, y, classifier, n_splits=10, random_state=0, shuffle=True,
                      normalize=False):
    """Predicts every sample's label using k-fold cross validation.

    Args:
        X(list of list of numeric vals): The list of samples
        y(list of obj): The target y values (parallel to X)
        classifier(obj): A classifier with fit() and predict() methods
        n_splits(int): The number of folds
        random_state(int): The seed used when shuffling the folds
        shuffle(bool): Whether to shuffle the samples before creating folds
        normalize(bool): Whether to min-max normalize X (see fit_and_predict())

    Returns:
        y_true(list of obj): The actual target y values, in fold order
        y_pred(list of obj): The predicted target y values (parallel to y_true)
    """

    folds = kfold_split(X, n_splits=n_splits, random_state=random_state, shuffle=shuffle)

    y_true = []
    y_pred = []
    for train_indices, test_indices in folds:
        X_train = [X[i] for i in train_indices]
        y_train = [y[i] for i in train_indices]
        X_test = [X[i] for i in test_indices]
        y_true += [y[i] for i in test_indices]
        y_pred += fit_and_predict(classifier, X_train, y_train, X_test, normalize)
    return y_true, y_pred

def bootstrap_method(X, y, classifier, k=10, normalize=False):
    """Estimates a classifier's accuracy using the bootstrap method.

    Args:
        X(list of list of numeric vals): The list of samples
        y(list of obj): The target y values (parallel to X)
        classifier(obj): A classifier with fit() and predict() methods
        k(int): The number of bootstrap samples to average over
        normalize(bool): Whether to min-max normalize X (see fit_and_predict())

    Returns:
        accuracy(float): The average out-of-bag accuracy over the k samples
        error_rate(float): 1 - accuracy
    """
    total_accuracy = 0.0
    for i in range(k):
        X_sample, X_out_of_bag, y_sample, y_out_of_bag = bootstrap_sample(X, y, random_state=i)
        y_pred = fit_and_predict(classifier, X_sample, y_sample, X_out_of_bag, normalize)
        total_accuracy += accuracy_score(y_out_of_bag, y_pred)
    accuracy = total_accuracy / k
    return accuracy, 1 - accuracy

def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the precision (for binary classification). The precision is the ratio tp / (tp + fp)
        where tp is the number of true positives and fp the number of false positives.
        The precision is intuitively the ability of the classifier not to label as
        positive a sample that is negative. The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        precision(float): Precision of the positive class

    Notes:
        Loosely based on sklearn's precision_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """
    if labels is None:
        labels = sorted(set(y_true))
    if pos_label is None:
        pos_label = labels[0]
    tp = 0
    fp = 0
    for actual, predicted in zip(y_true, y_pred):
        if predicted == pos_label:
            if actual == pos_label:
                tp += 1
            else:
                fp += 1
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)
def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the recall (for binary classification). The recall is the ratio tp / (tp + fn) where tp is
        the number of true positives and fn the number of false negatives.
        The recall is intuitively the ability of the classifier to find all the positive samples.
        The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        recall(float): Recall of the positive class

    Notes:
        Loosely based on sklearn's recall_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    if labels is None:
        labels = sorted(set(y_true))
    if pos_label is None:
        pos_label = labels[0]
    tp = 0
    fn = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == pos_label:
            if predicted == pos_label:
                tp += 1
            else:
                fn += 1
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)
def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the F1 score (for binary classification), also known as balanced F-score or F-measure.
        The F1 score can be interpreted as a harmonic mean of the precision and recall,
        where an F1 score reaches its best value at 1 and worst score at 0.
        The relative contribution of precision and recall to the F1 score are equal.
        The formula for the F1 score is: F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        f1(float): F1 score of the positive class

    Notes:
        Loosely based on sklearn's f1_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """
    precision = binary_precision_score(y_true, y_pred, labels, pos_label)
    recall = binary_recall_score(y_true, y_pred, labels, pos_label)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
def classification_summary(y_true, y_pred, labels, pos_label):
    """Computes the accuracy, precision, recall, F1, and confusion matrix of a set of predictions.

    Args:
        y_true(list of obj): The ground_truth target y values
        y_pred(list of obj): The predicted target y values (parallel to y_true)
        labels(list of obj): The class labels (sets the confusion matrix row/column order)
        pos_label(obj): The positive class label for precision, recall, and F1

    Returns:
        dict: {"accuracy", "precision", "recall", "f1": float,
            "confusion_matrix": list of list of int (rows = actual, columns = predicted)}
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": binary_precision_score(y_true, y_pred, labels, pos_label),
        "recall": binary_recall_score(y_true, y_pred, labels, pos_label),
        "f1": binary_f1_score(y_true, y_pred, labels, pos_label),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels),
    }

def evaluate_on_splits(make_classifier, X, y, seeds, labels, pos_label, test_size=1/3, normalize=False):
    """Evaluates a classifier on several random stratified train/test splits.

    Args:
        make_classifier(function): Called with no arguments, returns a new unfitted classifier
        X(list of list of obj): The instances
        y(list of obj): The class labels (parallel to X)
        seeds(list of int): One random_state per split (one run per seed)
        labels(list of obj): The class labels (confusion matrix order)
        pos_label(obj): The positive class label
        test_size(float): Proportion of each class in the test set (1/3 by default)
        normalize(bool): Whether to min-max normalize using the training set (for kNN)

    Returns:
        list of dict: One classification_summary() per split
    """
    runs = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_size, random_state=seed)
        y_pred = fit_and_predict(make_classifier(), X_train, y_train, X_test, normalize)
        runs.append(classification_summary(y_test, y_pred, labels, pos_label))
    return runs

def summarize_runs(runs):
    """Averages the metrics of several classification_summary() results.

    Args:
        runs(list of dict): classification_summary() results (one per run)

    Returns:
        dict: mean "accuracy", "precision", "recall", "f1", the standard deviation
            "accuracy_std", the confusion matrices summed over the runs, and the number of "runs"
    """
    summary = {metric: float(np.mean([run[metric] for run in runs]))
               for metric in ["accuracy", "precision", "recall", "f1"]}
    summary["accuracy_std"] = float(np.std([run["accuracy"] for run in runs]))
    matrices = [run["confusion_matrix"] for run in runs]
    summary["confusion_matrix"] = [[sum(matrix[i][j] for matrix in matrices)
                                    for j in range(len(matrices[0][i]))]
                                   for i in range(len(matrices[0]))]
    summary["runs"] = len(runs)
    return summary
