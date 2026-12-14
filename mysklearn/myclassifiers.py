"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Classifiers for the mysklearn package: MyDecisionTreeClassifier (TDIDT
    with entropy-based attribute selection, optionally choosing from F random attributes
    at each node), MyRandomForestClassifier, MyKNeighborsClassifier, MyDummyClassifier,
    and MyNaiveBayesClassifier. The decision tree, kNN, Dummy, and Naive Bayes classifiers
    were first written for PA6 and PA7.
"""

import numpy as np

from mysklearn import myutils
from mysklearn import myevaluation


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.
        max_features(int or None): F, the number of randomly chosen remaining attributes
            considered at each node (None to consider all of them, a normal decision tree)
        random_state(int or None): Seed for choosing the random attribute subsets

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self, max_features=None, random_state=None):
        """Initializer for MyDecisionTreeClassifier.

        Args:
            max_features(int or None): F, the number of randomly chosen remaining attributes
                to consider at each node (None to consider all of them)
            random_state(int or None): Seed for choosing the random attribute subsets
        """
        self.X_train = None
        self.y_train = None
        self.tree = None
        self.header = None
        self.attribute_domains = None
        self.max_features = max_features
        self.random_state = random_state
        self.rng = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train
        self.header = [f"att{i}" for i in range(len(X_train[0]))]
        self.attribute_domains = myutils.get_attribute_domains(X_train, self.header)
        self.rng = np.random.default_rng(self.random_state)
        train = [X_train[i] + [y_train[i]] for i in range(len(X_train))]
        available_attributes = self.header.copy()
        self.tree = self.tdidt(train, available_attributes, len(train))
    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        for instance in X_test:
            y_predicted.append(self.tdidt_predict(self.tree, instance))
        return y_predicted
    def tdidt_predict(self, tree, instance):
        """Recursively traverses the tree to classify one instance.

        Args:
            tree(nested list): The current subtree
            instance(list of obj): One test instance

        Returns:
            obj: The predicted class label

        Notes:
            If the instance has a value the tree never saw for the split attribute, the
                prediction is the majority class of the training instances under this node.
        """
        if tree[0] == "Leaf":
            return tree[1]
        att_index = self.header.index(tree[1])
        for value_list in tree[2:]:
            if value_list[1] == instance[att_index]:
                return self.tdidt_predict(value_list[2], instance)
        return myutils.most_common_label(myutils.count_leaf_labels(tree))
    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        self.print_rules_helper(self.tree, [], attribute_names, class_name)

    def print_rules_helper(self, tree, conditions, attribute_names, class_name):
        """Recursively prints one rule for each path from this subtree down to a leaf.

        Args:
            tree(nested list): The current subtree
            conditions(list of str): The "att == val" conditions on the path so far
            attribute_names(list of str or None): Names to use instead of "att0", "att1", ...
            class_name(str): The name to use for the class in the rules
        """
        if tree[0] == "Leaf":
            print("IF " + " AND ".join(conditions) + " THEN " + class_name + " = " + str(tree[1]))
            return
        att = tree[1]
        if attribute_names is None:
            name = att
        else:
            name = attribute_names[self.header.index(att)]
        for value_list in tree[2:]:
            condition = name + " == " + str(value_list[1])
            self.print_rules_helper(value_list[2], conditions + [condition], attribute_names, class_name)
            
    # BONUS method
    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
        """BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
        its DOT graph language (produces .dot and .pdf files).

        Args:
            dot_fname(str): The name of the .dot output file.
            pdf_fname(str): The name of the .pdf output file generated from the .dot file.
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).

        Notes:
            Graphviz: https://graphviz.org/
            DOT language: https://graphviz.org/doc/info/lang.html
            You will need to install graphviz in the Docker container as shown in class to complete this method.
        """
        pass # TODO: (BONUS) fix this

    def tdidt(self, current_instances, available_attributes, parent_size):
        """Recursively builds a decision tree using the TDIDT algorithm.

        Args:
            current_instances(list of list of obj): The instances in this partition
                (each row has its class label as the last item)
            available_attributes(list of str): Attribute names not yet used on this branch
            parent_size(int): Number of instances in the parent partition (used if this
                node gets replaced by a leaf because of an empty partition)

        Returns:
            list: The subtree (nested list) for current_instances
        """
        if self.max_features is None:
            candidates = available_attributes
        else:
            candidates = myutils.select_random_attributes(available_attributes, self.max_features, self.rng)
        split_attribute = myutils.select_attribute(current_instances, candidates, self.header, self.attribute_domains)
        available_attributes.remove(split_attribute)
        tree = ["Attribute", split_attribute]
        att_index = self.header.index(split_attribute)
        partitions = myutils.partition_instances(current_instances, att_index, self.attribute_domains[split_attribute])

        for att_value, att_partition in partitions.items():
            value_subtree = ["Value", att_value]
            if len(att_partition) == 0:
                # case 3: empty partition, replace this whole node with a majority vote leaf
                return ["Leaf", myutils.majority_vote(current_instances), len(current_instances), parent_size]
            if myutils.all_same_class(att_partition):
                # case 1: all the same class
                value_subtree.append(["Leaf", att_partition[0][-1], len(att_partition), len(current_instances)])
            elif len(available_attributes) == 0:
                # case 2: clash with no attributes left, majority vote
                value_subtree.append(["Leaf", myutils.majority_vote(att_partition), len(att_partition), len(current_instances)])
            else:
                # recurse on this partition
                subtree = self.tdidt(att_partition, available_attributes.copy(), len(current_instances))
                value_subtree.append(subtree)
            tree.append(value_subtree)
        return tree

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """
        # numpy computes the distances to every training instance at once (much faster
        # than a Python loop on thousands of instances); a stable sort breaks distance
        # ties by the lower training index, the same as sorting (distance, index) pairs
        train = np.asarray(self.X_train, dtype=float)
        dist = []
        neighbor_indices = []
        for test_row in X_test:
            row_dists = np.sqrt(((train - np.asarray(test_row, dtype=float)) ** 2).sum(axis=1))
            top_k = np.argsort(row_dists, kind="stable")[:self.n_neighbors]
            dist.append([float(row_dists[i]) for i in top_k])
            neighbor_indices.append([int(i) for i in top_k])
        return dist, neighbor_indices
    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        scorings = []
        _, neighbors_indices = self.kneighbors(X_test)
        for indices in neighbors_indices:
            temp_labels = [self.y_train[i] for i in indices]
            mf_val= myutils.most_freq(temp_labels)
            scorings.append(mf_val)
        return scorings

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        # X_train is required by the fit() interface but Zero-R never uses it
        # pylint: disable=unused-argument
        self.most_common_label = myutils.most_freq(y_train)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        return [self.most_common_label for _ in X_test]

class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        self.priors = {}
        self.conditionals = {}
        labels = list(dict.fromkeys(y_train))
        for label in labels:
            label_rows = [row for row, y in zip(X_train, y_train) if y == label]
            self.priors[label] = len(label_rows) / len(y_train)
            self.conditionals[label] = []
            for col_index in range(len(X_train[0])):
                col_values = list(dict.fromkeys(row[col_index] for row in X_train))
                col_probs = {}
                for value in col_values:
                    count = sum(1 for row in label_rows if row[col_index] == value)
                    col_probs[value] = count / len(label_rows)
                self.conditionals[label].append(col_probs)
    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        for instance in X_test:
            best_label = None
            best_prob = -1
            for label, prior in self.priors.items():
                prob = prior
                for col_index, value in enumerate(instance):
                    prob *= self.conditionals[label][col_index].get(value,0)
                if prob > best_prob:
                    best_label = label
                    best_prob = prob
            y_predicted.append(best_label)
        return y_predicted

class MyRandomForestClassifier:
    """Represents a random forest classifier built from MyDecisionTreeClassifier trees.

    Attributes:
        N(int): The number of random decision trees to generate
        M(int): The number of most accurate trees to keep as the forest (M <= N)
        F(int): The number of randomly chosen remaining attributes each tree considers at each node
        random_state(int or None): Seed for the bootstrap samples and the attribute subsets
        candidate_trees(list of MyDecisionTreeClassifier): All N generated trees (in build order)
        candidate_accuracies(list of float): Each generated tree's accuracy on its validation set
            (parallel to candidate_trees)
        trees(list of MyDecisionTreeClassifier): The M trees in the forest, most accurate first
        tree_accuracies(list of float): The validation accuracies of the M trees (parallel to trees)

    Notes:
        fit(): each of the N trees is trained on a bootstrap sample of the training (remainder)
            set and validated on the instances left out of that sample ("out of bag").
            At each node a tree picks the best (lowest entropy) of F randomly chosen attributes.
            The M trees with the highest validation accuracy form the forest.
        predict(): simple majority vote of the M trees (ties go to the alphabetically first label).
        Loosely based on sklearn's RandomForestClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    """
    # N, M, and F are the names used in the random forest algorithm description
    # pylint: disable=invalid-name
    def __init__(self, N=20, M=7, F=2, random_state=None):
        """Initializer for MyRandomForestClassifier.

        Args:
            N(int): The number of random decision trees to generate
            M(int): The number of most accurate trees to keep (M <= N)
            F(int): The number of random attributes to consider at each node
            random_state(int or None): Seed for reproducible forests
        """
        self.N = N
        self.M = M
        self.F = F
        self.random_state = random_state
        self.candidate_trees = None
        self.candidate_accuracies = None
        self.trees = None
        self.tree_accuracies = None

    def fit(self, X_train, y_train):
        """Generates N random decision trees and keeps the M most accurate as the forest.

        Args:
            X_train(list of list of obj): The list of training (remainder set) instances
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples
        """
        rng = np.random.default_rng(self.random_state)
        self.candidate_trees = []
        self.candidate_accuracies = []
        for _ in range(self.N):
            bootstrap_seed, tree_seed = (int(seed) for seed in rng.integers(0, 2**31 - 1, size=2))
            X_sample, X_validation, y_sample, y_validation = myevaluation.bootstrap_sample(
                X_train, y_train, random_state=bootstrap_seed)
            tree_clf = MyDecisionTreeClassifier(max_features=self.F, random_state=tree_seed)
            tree_clf.fit(X_sample, y_sample)
            accuracy = myutils.compute_accuracy(y_validation, tree_clf.predict(X_validation))
            self.candidate_trees.append(tree_clf)
            self.candidate_accuracies.append(accuracy)
        self.select_best_trees(self.M)

    def select_best_trees(self, M):
        """Keeps the M generated trees with the highest validation accuracy as the forest.

        Args:
            M(int): The number of trees to keep (ties keep the earlier generated tree)

        Notes:
            fit() calls this with self.M. Calling it again with a different M re-selects
                from the same N generated trees without rebuilding them (used for tuning M).
        """
        self.M = M
        order = sorted(range(len(self.candidate_trees)),
                       key=lambda i: -self.candidate_accuracies[i]) # stable: ties keep build order
        best = order[:M]
        self.trees = [self.candidate_trees[i] for i in best]
        self.tree_accuracies = [self.candidate_accuracies[i] for i in best]

    def predict(self, X_test):
        """Makes predictions for test instances in X_test by majority vote of the M trees.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        tree_predictions = [tree_clf.predict(X_test) for tree_clf in self.trees]
        y_predicted = []
        for i in range(len(X_test)):
            votes = {}
            for predictions in tree_predictions:
                votes[predictions[i]] = votes.get(predictions[i], 0) + 1
            y_predicted.append(myutils.most_common_label(votes))
        return y_predicted
