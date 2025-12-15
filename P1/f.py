import pandas as pd
import numpy as np
from decision_tree import DecisionTree, load_data, one_hot_encode, prune_tree
from matplotlib import pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from time import time

import sys
train_data_path = sys.argv[1]
val_data_path = sys.argv[2]
test_data_path = sys.argv[3]
output_file_path = sys.argv[4]

X_train, y_train, X_val, y_val, X_test, y_test = load_data(train_data_path, val_data_path, test_data_path)

X_train_encoded, X_val_encoded, X_test_encoded = one_hot_encode(X_train, X_val, X_test)


n_estimators = [50, 150, 250, 350]
max_features = [0.1, 0.3, 0.5, 0.7, 0.9]
min_samples_split = [2, 4, 6, 8, 10]
best_estimator = None
best_forest_val_acc = 0 
start = time()
for n in n_estimators:
    for mf in max_features:
        for mss in min_samples_split:
            print(f"Random Forest with n_estimators={n}, max_features={mf}, min_samples_split={mss}")
            rf = RandomForestClassifier(n_estimators=n, max_features=mf, min_samples_split=mss, oob_score=True, criterion='entropy', random_state=42)
            rf.fit(X_train_encoded, y_train)
            y_pred = rf.predict(X_val_encoded)
            accuracy = np.sum(y_pred == y_val) / len(y_val)
            print(f"Validation Accuracy: {accuracy * 100:.2f}%")
            if accuracy > best_forest_val_acc:
                best_forest_val_acc = accuracy
                best_estimator = rf
            oob_score = rf.oob_score_
            print(f"OOB Score: {oob_score * 100:.2f}%")

end = time()
print(f"Time taken for Random Forest hyperparameter tuning: {end - start:.2f} seconds")

# print n_estimators, max_features, min_samples_split of best estimator
print("Best Random Forest Hyperparameters:")
print('n_estimators:', best_estimator.n_estimators)
print('max_features:', best_estimator.max_features)
print('min_samples_split:', best_estimator.min_samples_split)

print('Best Random Forest Validation Accuracy:', best_forest_val_acc)
y_pred = best_estimator.predict(X_test_encoded)
with open(output_file_path, 'w') as f:
    # write y_pred to file, it should have 1 column named "result", also perserve sequence of examples
    f.write("result\n")
    for pred in y_pred:
        f.write(f"{pred}\n")
test_accuracy = np.sum(y_pred == y_test) / len(y_test)
print(f"Test Accuracy of Best Random Forest: {test_accuracy * 100:.2f}%")
y_pred = best_estimator.predict(X_train_encoded)
train_accuracy = np.sum(y_pred == y_train) / len(y_train)
print(f"Train Accuracy of Best Random Forest: {train_accuracy * 100:.2f}%")
print('Best Random Forest OOB score:', best_estimator.oob_score_)