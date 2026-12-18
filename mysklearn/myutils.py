"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Reusable helper functions for the mysklearn package: min-max
    normalization, accuracy, entropy-based attribute selection and partitioning for
    decision trees, random attribute selection and voting for random forests, and
    loading, deriving, and discretizing the F1 dataset attributes.
"""

import csv
from datetime import date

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

# ---------------------------------------------------------------- F1 dataset
F1_ATTRIBUTES = ["grid", "qualifying_position", "constructor", "circuit", "year",
                 "round", "driver_age", "home_race", "constructor_standing"]
# attributes with a meaningful numeric distance (kNN); constructor and circuit are names
F1_NUMERIC_ATTRIBUTES = ["grid", "qualifying_position", "constructor_standing", "driver_age",
                         "year", "round", "home_race"]
# chosen by feature_selection.py: drops the attributes with almost no information gain
# (circuit, year, round, home_race) and qualifying_position (nearly the same as grid)
F1_SELECTED_ATTRIBUTES = ["grid", "constructor", "constructor_standing", "driver_age"]
# Naive Bayes: the selected attributes plus qualifying_position and home_race (6 attributes)
F1_NAIVE_BAYES_ATTRIBUTES = F1_SELECTED_ATTRIBUTES + ["qualifying_position", "home_race"]
# kNN: every numeric attribute (it cannot use the constructor and circuit names)
F1_KNN_ATTRIBUTES = F1_NUMERIC_ATTRIBUTES
F1_LABELS = ["yes", "no"] # podium label order for confusion matrices ("yes" = positive class)
F1_MISSING = "\\N"

# driver nationality -> circuit countries that count as that driver's home race
F1_HOME_COUNTRIES = {
    "American": {"USA", "United States"}, "Argentinian": {"Argentina"},
    "Australian": {"Australia"}, "Austrian": {"Austria"}, "Belgian": {"Belgium"},
    "Brazilian": {"Brazil"}, "British": {"UK"}, "Canadian": {"Canada"},
    "Chinese": {"China"}, "Dutch": {"Netherlands"}, "French": {"France"},
    "German": {"Germany"}, "Hungarian": {"Hungary"}, "Indian": {"India"},
    "Italian": {"Italy"}, "Japanese": {"Japan"}, "Mexican": {"Mexico"},
    "Monegasque": {"Monaco"}, "Portuguese": {"Portugal"}, "Russian": {"Russia"},
    "Spanish": {"Spain"},
}

def write_csv(filename, header, rows):
    """Writes a header row and data rows to a CSV file (floats rounded to 4 decimals)."""
    with open(filename, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(header)
        for row in rows:
            writer.writerow([round(v, 4) if isinstance(v, float) else v for v in row])

def information_gain(X, y, att_index):
    """Computes the information gain (entropy reduction) of splitting on one categorical attribute.

    Args:
        X(list of list of obj): The instances
        y(list of obj): The class labels (parallel to X)
        att_index(int): The column of the attribute

    Returns:
        float: H(y) - E_new, where E_new is the weighted entropy of the attribute's partitions
    """
    instances = [row + [label] for row, label in zip(X, y)]
    domain = sorted(set(row[att_index] for row in X), key=str)
    partitions = partition_instances(instances, att_index, domain)
    e_new = sum(len(part) / len(instances) * compute_entropy(part)
                for part in partitions.values() if part)
    return compute_entropy(instances) - e_new

def read_csv_dicts(filename):
    """Reads a CSV file with a header row into a list of dictionaries (one per row)."""
    with open(filename, newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))

def load_f1_instances(data_dir="data", first_year=2003, last_year=2024):
    """Loads one instance per driver per race with the raw (undiscretized) attributes.

    Args:
        data_dir(str): Folder holding f1_joined.csv (from join_data.py) and constructor_standings.csv
        first_year(int): First season to keep
        last_year(int): Last season to keep

    Returns:
        list of dict: One dict per driver per race with the F1_ATTRIBUTES (numeric values
            as numbers, home_race as 0/1), "race_id", and the class label "podium" ("yes"/"no")

    Notes:
        Rows with no qualifying position are dropped (not imputed).
        grid 0 means a pit lane start; it becomes one place behind the last grid slot.
        constructor_standing is the team's championship position before the race: its
            standing after the previous race (for round 1, the end of the previous season).
            A team with no standing yet (new or renamed team) is placed last.
    """
    rows = read_csv_dicts(f"{data_dir}/f1_joined.csv")
    standings = {}
    n_teams = {}
    for row in read_csv_dicts(f"{data_dir}/constructor_standings.csv"):
        standings[(row["raceId"], row["constructorId"])] = int(row["position"])
        n_teams[row["raceId"]] = n_teams.get(row["raceId"], 0) + 1

    # every race in date order, so each race knows the race before it
    race_order = sorted({(int(r["year"]), int(r["round"]), r["raceId"]) for r in rows})
    previous_race = {}
    for i, (_, _, race_id) in enumerate(race_order):
        previous_race[race_id] = race_order[i - 1][2] if i > 0 else None
    last_grid_slot = {}
    for row in rows:
        last_grid_slot[row["raceId"]] = max(last_grid_slot.get(row["raceId"], 0), int(row["grid"]))

    instances = []
    for row in rows:
        year = int(row["year"])
        if not first_year <= year <= last_year or row["qualifying_position"] == F1_MISSING:
            continue
        grid = int(row["grid"])
        prev = previous_race[row["raceId"]]
        standing = standings.get((prev, row["constructorId"]), n_teams.get(prev, 0) + 1)
        race_day = date.fromisoformat(row["race_date"])
        birthday = date.fromisoformat(row["driver_dob"])
        home = row["circuit_country"] in F1_HOME_COUNTRIES.get(row["driver_nationality"].strip(), set())
        instances.append({
            "race_id": row["raceId"],
            "grid": grid if grid > 0 else last_grid_slot[row["raceId"]] + 1,
            "qualifying_position": int(row["qualifying_position"]),
            "constructor": row["constructor_name"],
            "circuit": row["circuit_name"],
            "year": year,
            "round": int(row["round"]),
            "driver_age": (race_day - birthday).days / 365.25,
            "home_race": int(home),
            "constructor_standing": standing,
            "podium": "yes" if row["position"] != F1_MISSING and int(row["position"]) <= 3 else "no",
        })
    return instances

def bin_position(position, scheme="default"):
    """Discretizes a grid or qualifying position.

    Args:
        position(int): The position (1 = first)
        scheme(str): "default" (1, 2, 3, 4-6, 7-10, 11+), "coarse" (1-3, 4+),
            or "none" (every position is its own value, zero padded so it sorts)

    Returns:
        str: The position's bin
    """
    if scheme == "none":
        return f"{position:02d}"
    if scheme == "coarse":
        return "1-3" if position <= 3 else "4+"
    if position <= 3:
        return str(position)
    if position <= 6:
        return "4-6"
    if position <= 10:
        return "7-10"
    return "11+"

def bin_constructor_standing(standing):
    """Discretizes a constructor championship position into 1, 2, 3, 4-5, or 6+."""
    if standing <= 3:
        return str(standing)
    if standing <= 5:
        return "4-5"
    return "6+"

def bin_driver_age(age):
    """Discretizes a driver's age in years into <25, 25-29, 30-34, or 35+."""
    if age < 25:
        return "<25"
    if age < 30:
        return "25-29"
    if age < 35:
        return "30-34"
    return "35+"

def bin_year(year):
    """Discretizes a season into its F1 regulation era (2003-2008, 2009-2013, 2014-2021, 2022-2024)."""
    if year <= 2008:
        return "2003-2008"
    if year <= 2013:
        return "2009-2013"
    if year <= 2021:
        return "2014-2021"
    return "2022-2024"

def bin_round(race_round):
    """Discretizes a round of the season into 1-6, 7-12, 13-18, or 19+."""
    if race_round <= 6:
        return "1-6"
    if race_round <= 12:
        return "7-12"
    if race_round <= 18:
        return "13-18"
    return "19+"

def discretize_f1_value(instance, attribute, position_scheme="default"):
    """Returns the categorical value of one attribute of an F1 instance.

    Args:
        instance(dict): One instance from load_f1_instances()
        attribute(str): One of F1_ATTRIBUTES
        position_scheme(str): The bin_position() scheme for grid and qualifying_position

    Returns:
        str: The discretized value
    """
    value = instance[attribute]
    if attribute in ("grid", "qualifying_position"):
        return bin_position(value, position_scheme)
    if attribute == "constructor_standing":
        return bin_constructor_standing(value)
    if attribute == "driver_age":
        return bin_driver_age(value)
    if attribute == "year":
        return bin_year(value)
    if attribute == "round":
        return bin_round(value)
    if attribute == "home_race":
        return "yes" if value else "no"
    return value # constructor and circuit are already categorical

def build_f1_dataset(instances, attributes, discretize=True, position_scheme="default"):
    """Builds the X and y lists for a classifier from F1 instances.

    Args:
        instances(list of dict): From load_f1_instances()
        attributes(list of str): The attributes (columns) to include, in order
        discretize(bool): True for categorical values (decision tree, random forest,
            Naive Bayes); False for the raw numeric values (kNN, numeric attributes only)
        position_scheme(str): The bin_position() scheme for grid and qualifying_position

    Returns:
        X(list of list of obj): One row per instance
        y(list of str): The podium labels ("yes"/"no"), parallel to X
    """
    if discretize:
        X = [[discretize_f1_value(inst, att, position_scheme) for att in attributes]
             for inst in instances]
    else:
        X = [[inst[att] for att in attributes] for inst in instances]
    y = [inst["podium"] for inst in instances]
    return X, y
