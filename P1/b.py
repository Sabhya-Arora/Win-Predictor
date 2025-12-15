import pandas as pd
import numpy as np
from decision_tree import DecisionTree, load_data, one_hot_encode, nodes_count
from matplotlib import pyplot as plt
import sys
train_data_path = sys.argv[1]
val_data_path = sys.argv[2]
test_data_path = sys.argv[3]
output_file_path = sys.argv[4]

X_train, y_train, X_val, y_val, X_test, y_test = load_data(train_data_path, val_data_path, test_data_path)
X_train, X_val, X_test = one_hot_encode(X_train, X_val, X_test)
models_one_hot = []
train_acc = []
test_acc = []
best_model = None
best_val_acc = 0
for depth in [15, 25, 35, 45]:
    print(f"Results after One Hot Encoding for depth {depth}:")
    model = DecisionTree(max_depth=depth)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_train)
    accuracy = np.sum(y_pred == y_train) / len(y_train)
    train_acc.append(accuracy)
    print(f"Train Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    y_pred = model.predict(X_test)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    test_acc.append(accuracy)
    print(f"Test Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    y_pred = model.predict(X_val)
    accuracy = np.sum(y_pred == y_val) / len(y_val)
    if accuracy > best_val_acc:
        best_val_acc = accuracy
        best_model = model
    print(f"Validation Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    models_one_hot.append(model)
    print('Number of nodes in the tree:', nodes_count(model.root))


plt.plot([15, 25, 35, 45], train_acc, label='Train Accuracy after One Hot Encoding')
plt.plot([15, 25, 35, 45], test_acc, label='Test Accuracy after One Hot Encoding')
plt.xlabel('Tree Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('depth_vs_accuracy_ohe.png')

# write best_model results to output_file_path
with open(output_file_path, 'w') as f:
    y_pred = best_model.predict(X_test)
    # write y_pred to file, it should have 1 column named "result", also perserve sequence of examples
    f.write("result\n")
    for pred in y_pred:
        f.write(f"{pred}\n")