import numpy as np
from math import log2
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, children=None, split_value=None):
        self.feature = feature          # Index of the feature to split on
        self.threshold = threshold      # Threshold value for the split
        self.left = left                # Left child node
        self.right = right              # Right child node
        self.value = value              # Class label if leaf node
        self.split_value = split_value
        self.children = children if children is not None else []

class DecisionTree:
    def __init__(self, max_depth=5, entropy_criterion='entropy'):
        self.root = None
        self.max_depth = max_depth
        self.entropy_criterion = entropy_criterion  # 'entropy' for Entropy, 'gini' for Gini

    def Entropy(self, Y):
        m = len(Y)
        if m == 0:
            return 0
        p1 = len(Y[Y == 1]) / m
        p0 = len(Y[Y == 0]) / m
        entropy = 0
        if self.entropy_criterion == 'entropy':
            if p1 > 0:
                entropy -= p1 * log2(p1)
            if p0 > 0:
                entropy -= p0 * log2(p0)
        else:
            entropy = 1 - (p1 ** 2 + p0 ** 2)
        return entropy
    
    def MutualInformation(self, parent, children):
        m = len(parent)
        if m == 0:
            return 0
        entropy_parent = self.Entropy(parent)
        conditional_entropy = 0
        for child in children:
            p_child = len(child) / m
            entropy_child = self.Entropy(child)
            conditional_entropy += p_child * entropy_child
        mutual_info = entropy_parent - conditional_entropy
        return mutual_info

    def FindBestSplit(self, X, Y):
        best_mutual_info = float('-inf')
        best_feature = None
        best_threshold = None
        for feature in range(X.shape[1]):
            # print(f"Evaluating feature {feature}")
            # if type is object or categorical then do categorical split check for this in code
            if not isinstance(X[0, feature], str):
                # print("Categorical Feature Detected")
                sorted = list((X[:, feature]))
                sorted.sort()
                threshold = sorted[(len(sorted) - 1) // 2]
                left_indices = X[:, feature] <= threshold
                right_indices = X[:, feature] > threshold
                information = self.MutualInformation(Y, [Y[left_indices], Y[right_indices]])
                if information > best_mutual_info:
                    best_mutual_info = information
                    best_feature = feature
                    best_threshold = threshold
            else:
                unique_values = set(X[:, feature])
                children = []
                for value in unique_values:
                    indices = X[:, feature] == value
                    children.append(Y[indices])
                information = self.MutualInformation(Y, children)
                if information > best_mutual_info:
                    best_mutual_info = information
                    best_feature = feature
                    best_threshold = -1

        return best_feature, best_threshold

    def GrowTree(self, X, Y, depth):
        # print(f"Growing tree at depth {depth} with {len(Y)} samples")
        m = len(X)
        if len(Y[Y == 1]) == m:
            return Node(value=1)
        if len(Y[Y == 0]) == m:
            return Node(value=0)
        if depth >= self.max_depth:
            majority_class = 1 if len(Y[Y == 1]) >= len(Y[Y == 0]) else 0
            return Node(value=majority_class)
        best_feature, best_threshold = self.FindBestSplit(X, Y)
        # print(f"Best feature to split on: {best_feature} with threshold {best_threshold}")
        if best_feature is None:
            majority_class = 1 if len(Y[Y == 1]) >= len(Y[Y == 0]) else 0
            return Node(value=majority_class)
        children = []
        children_nodes = []
        if (best_threshold != -1):
            children.append((X[X[:, best_feature] <= best_threshold], Y[X[:, best_feature] <= best_threshold], best_threshold))
            children.append((X[X[:, best_feature] > best_threshold], Y[X[:, best_feature] > best_threshold], best_threshold))
        else:
            unique_values = set(X[:, best_feature])
            for value in unique_values:
                indices = X[:, best_feature] == value
                children.append((X[indices], Y[indices], value))

        # print(children)
        for i in range(len(children)):
            child_X, child_Y, child_split_value = children[i]
            children_nodes.append(self.GrowTree(child_X, child_Y, depth + 1))
            children_nodes[-1].split_value = child_split_value if best_threshold == -1 else best_threshold
        majority_class = 1 if len(Y[Y == 1]) >= len(Y[Y == 0]) else 0
        return Node(feature=best_feature, threshold=best_threshold, children=children_nodes, split_value=best_threshold, value=majority_class)

    def fit(self, X, Y):
        self.root = self.GrowTree(X, Y, 0)
    
    def predict_sample(self, node, sample):
        if not node.children: # if leaf, return prediction
            # print("here")
            return node.value
        feature_value = sample[node.feature]
        if node.threshold != -1:
            if feature_value <= node.threshold:
                return self.predict_sample(node.children[0], sample)
            else:
                return self.predict_sample(node.children[1], sample)
        else:
            for i, child in enumerate(node.children):
                if feature_value == child.split_value:
                    return self.predict_sample(child, sample)
        return node.value  # Fallback to majority class if no match found

    def predict(self, X):
        predictions = []
        for i in range(len(X)):
            pred = self.predict_sample(self.root, X[i])
            predictions.append(pred)
        return np.array(predictions)

def load_data(train_path='train.csv', val_path='validation.csv', test_path='test.csv'):
    X_train = pd.read_csv(train_path)
    y_train = X_train['result'].to_numpy()
    X_train = X_train.drop(columns=['result']).to_numpy()
    X_val = pd.read_csv(val_path)
    y_val = X_val['result'].to_numpy()
    X_val = X_val.drop(columns=['result']).to_numpy()
    X_test = pd.read_csv(test_path)
    y_test = X_test['result'].to_numpy()
    X_test = X_test.drop(columns=['result']).to_numpy()
    return X_train, y_train, X_val, y_val, X_test, y_test

def one_hot_encode(X_train, X_val, X_test):
   # perform one hot encoding on categorical features and retrain the model
    categorical_features = []
    for i in range(X_train.shape[1]):
        if isinstance(X_train[0, i], str):
            categorical_features.append(i)

    # One hot encode the categorical features
    X_train_encoded = pd.get_dummies(pd.DataFrame(X_train), columns=categorical_features)
    X_test_encoded = pd.get_dummies(pd.DataFrame(X_test), columns=categorical_features)
    X_val_encoded = pd.get_dummies(pd.DataFrame(X_val), columns=categorical_features)   

    # Align the train and test sets
    X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0)
    X_train_encoded, X_val_encoded = X_train_encoded.align(X_val_encoded, join='left', axis=1, fill_value=0)
    X_train_encoded = X_train_encoded.to_numpy()
    X_test_encoded = X_test_encoded.to_numpy()
    X_val_encoded = X_val_encoded.to_numpy()
    return X_train_encoded, X_val_encoded, X_test_encoded


def prune_tree(node, model, X_val, y_val):
    if not node.children:
        return -1, None  # No improvement possible
    best_improvement = -float('inf')
    best_node = None
    for i, child in enumerate(node.children):
        if node.threshold != -1:
            if i == 0:
                child_indices = X_val[:, node.feature] <= node.threshold
            else:
                child_indices = X_val[:, node.feature] > node.threshold
        else:
            child_indices = X_val[:, node.feature] == child.split_value
        child_improvement, best_child = prune_tree(child, model, X_val[child_indices], y_val[child_indices])
        if child_improvement > best_improvement:
            best_improvement = child_improvement
            best_node = best_child

    # Evaluate accuracy before pruning
    predictions = []
    for i in range(len(X_val)):
        pred = model.predict_sample(node, X_val[i])
        predictions.append(pred)
    predictions = np.array(predictions)
    improvement = np.sum(y_val == node.value)
    improvement -= np.sum(predictions == y_val)
    if improvement > best_improvement:
        best_improvement = improvement
        best_node = node
    return best_improvement, best_node

def nodes_count(node):
    if node is None:
        return 0
    if not node.children:
        return 1
    count = 1  # Count this node
    for child in node.children:
        count += nodes_count(child)
    return count
