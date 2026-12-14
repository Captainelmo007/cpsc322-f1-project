"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Reusable helper functions for the mysklearn package: min-max
    normalization, accuracy, entropy-based attribute selection and partitioning for
    decision trees, and random attribute selection and voting for random forests.
"""

import numpy as np

def most_freq(values):
    """Finds the most frequent value in a list.

    Args:
        values(list of obj): The values to count (each must be hashable)

    Returns:
        obj: The most frequent value (the one seen first wins a tie)
    """
    counts = {}
    for v in values:
        counts[v] = counts.get(v,0) + 1
    return max(counts, key=lambda v: counts[v])

def compute_min_max(X):
    """Computes the min and max of each column (attribute) in a 2D list.

    Args:
        X(list of list of numeric vals): The instances to compute column mins and maxes of
            The shape of X is (n_samples, n_features)

    Returns:
        mins(list of numeric vals): The min of each column
        maxes(list of numeric vals): The max of each column (parallel to mins)
    """
    columns = list(zip(*X))
    mins = [min(col) for col in columns]
    maxes = [max(col) for col in columns]
    return mins, maxes


def normalize_min_max(X, mins, maxes):
    """Scales each column of X to [0, 1] using the given column mins and maxes.

    Args:
        X(list of list of numeric vals): The instances to normalize
            The shape of X is (n_samples, n_features)
        mins(list of numeric vals): The min of each column (e.g. from compute_min_max())
        maxes(list of numeric vals): The max of each column (parallel to mins)

    Returns:
        list of list of float: A new 2D list of normalized instances

    Notes:
        Columns where max == min are normalized to 0.0 to avoid division by zero.
        Pass the training set's mins and maxes when normalizing a test set so both
            sets are on the same scale (test values may fall outside [0, 1]).
    """
    normalized = []
    for row in X:
        new_row = []
        for i, val in enumerate(row):
            value_range = maxes[i] - mins[i]
            new_row.append((val - mins[i]) / value_range if value_range != 0 else 0.0)
        normalized.append(new_row)
    return normalized


def compute_accuracy(y_true, y_predicted):
    """Computes the fraction of predictions that match the actual labels.

    Args:
        y_true(list of obj): The actual target y values
        y_predicted(list of obj): The predicted target y values (parallel to y_true)

    Returns:
        float: The accuracy in [0, 1] (0.0 if y_true is empty)
    """
    if len(y_true) == 0:
        return 0.0
    n_correct = sum(1 for actual, pred in zip(y_true, y_predicted) if actual == pred)
    return n_correct / len(y_true)

def get_attribute_domains(X, header):
    """Finds the sorted set of values each attribute takes in X.

    Args:
        X(list of list of obj): The instances
        header(list of str): The attribute names (parallel to the columns of X)

    Returns:
        dict: {attribute name: sorted list of the attribute's values}
    """
    domains = {}
    for i, att in enumerate(header):
        domains[att] = sorted(set(row[i] for row in X))
    return domains

def partition_instances(instances, att_index, att_domain):
    """Groups instances by their value of one attribute.

    Args:
        instances(list of list of obj): The instances to partition
        att_index(int): The column index of the attribute to partition on
        att_domain(list of obj): Every value of the attribute (sets the key order)

    Returns:
        dict: {attribute value: list of instances with that value}, one key per
            domain value (empty list if no instance has that value)
    """
    partitions = {att_value: [] for att_value in att_domain}
    for instance in instances:
        value = instance[att_index]
        if value in partitions:
            partitions[value].append(instance)
    return partitions

def compute_entropy(instances):
    """Computes the entropy of the class labels (last column) of a list of instances.

    Args:
        instances(list of list of obj): The instances (class label is the last item)

    Returns:
        float: The entropy in bits (0.0 if every instance has the same label)
    """
    counts = {}
    for instance in instances:
        label = instance[-1]
        counts[label] = counts.get(label, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / len(instances)
        entropy -= p * np.log2(p)
    return entropy

def select_attribute(instances, attributes, header, attribute_domains):
    """Chooses the attribute whose partitions have the lowest weighted entropy (E_new).

    Args:
        instances(list of list of obj): The instances (class label is the last item)
        attributes(list of str): The candidate attribute names
        header(list of str): All attribute names (gives each attribute's column index)
        attribute_domains(dict): {attribute name: list of its values}

    Returns:
        str: The candidate with the lowest E_new (the first one listed on a tie)
    """
    best_att = None
    best_e_new = None
    for att in attributes:
        att_index = header.index(att)
        partitions = partition_instances(instances, att_index, attribute_domains[att])
        e_new = 0.0
        for partition in partitions.values():
            if len(partition) > 0:
                e_new += len(partition) / len(instances) * compute_entropy(partition)
        if best_e_new is None or e_new < best_e_new:
            best_e_new = e_new
            best_att = att
    return best_att

def all_same_class(instances):
    """Returns True if every instance has the same class label (last column)."""
    first_label = instances[0][-1]
    for instance in instances:
        if instance[-1] != first_label:
            return False
    return True

def majority_vote(instances):
    """Returns the most frequent class label; ties go to the alphabetically first label."""
    counts = {}
    for instance in instances:
        label = instance[-1]
        counts[label] = counts.get(label, 0) + 1
    best_label = None
    for label in sorted(counts):
        if best_label is None or counts[label] > counts[best_label]:
            best_label = label
    return best_label

def select_random_attributes(available_attributes, n_attributes, rng):
    """Randomly chooses F of the available attributes as split candidates (random forest).

    Args:
        available_attributes(list of str): The attributes not yet used on this branch
        n_attributes(int): F, the number of candidate attributes to choose
        rng(numpy.random.Generator): The random number generator to use

    Returns:
        list of str: F distinct attributes, or all of them (in their original order)
            if F >= the number available
    """
    if n_attributes >= len(available_attributes):
        return list(available_attributes)
    chosen = rng.choice(len(available_attributes), size=n_attributes, replace=False)
    return [available_attributes[int(i)] for i in chosen]

def count_leaf_labels(tree, counts=None):
    """Adds up the instance counts of every leaf in a decision (sub)tree by class label.

    Args:
        tree(nested list): A decision tree or subtree in the nested list representation
        counts(dict or None): Running totals (None to start a new count)

    Returns:
        dict: {class label: number of training instances in leaves with that label}
    """
    if counts is None:
        counts = {}
    if tree[0] == "Leaf":
        counts[tree[1]] = counts.get(tree[1], 0) + tree[2]
    else:
        for value_list in tree[2:]:
            count_leaf_labels(value_list[2], counts)
    return counts

def most_common_label(counts):
    """Returns the label with the highest count; ties go to the alphabetically first label.

    Args:
        counts(dict): {class label: count}

    Returns:
        obj: The label with the highest count
    """
    best_label = None
    for label in sorted(counts, key=str):
        if best_label is None or counts[label] > counts[best_label]:
            best_label = label
    return best_label
