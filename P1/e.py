import pandas as pd
import numpy as np
from decision_tree import DecisionTree, load_data, one_hot_encode, prune_tree
from matplotlib import pyplot as plt
from sklearn.tree import DecisionTreeClassifier

import sys
train_data_path = sys.argv[1]
val_data_path = sys.argv[2]
test_data_path = sys.argv[3]
output_file_path = sys.argv[4]

X_train, y_train, X_val, y_val, X_test, y_test = load_data(train_data_path, val_data_path, test_data_path)
X_train_encoded, X_val_encoded, X_test_encoded = one_hot_encode(X_train, X_val, X_test)

sk_train_acc = []
sk_test_acc = []
sk_val_acc = []
skdts = []
best_depth = 0
best_model_depth = None
best_val_acc = 0
for depth in [15, 25, 35, 45]:
    print(f"Sklearn Decision Tree Results after One Hot Encoding for depth {depth}:")
    skdt = DecisionTreeClassifier(max_depth=depth, criterion='entropy')
    skdt.fit(X_train_encoded, y_train)
    skdts.append(skdt)
    y_pred = skdt.predict(X_train_encoded)
    accuracy = np.sum(y_pred == y_train) / len(y_train)
    print(f"Sklearn Decision Tree Train Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    sk_train_acc.append(accuracy)
    y_pred = skdt.predict(X_test_encoded)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    print(f"Sklearn Decision Tree Test Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    sk_test_acc.append(accuracy)
    y_pred = skdt.predict(X_val_encoded)
    accuracy = np.sum(y_pred == y_val) / len(y_val)
    print(f"Sklearn Decision Tree Validation Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    sk_val_acc.append(accuracy)
    if accuracy > best_val_acc:
        best_val_acc = accuracy
        best_depth = depth
        best_model_depth = skdt

plt.title('Sklearn Decision Tree Accuracies vs Depth')
plt.plot([15, 25, 35, 45], sk_train_acc, label='Train Accuracy')
plt.plot([15, 25, 35, 45], sk_test_acc, label='Test Accuracy')
plt.xlabel('Tree Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('skl_depth.png')

print('Best depth for Sklearn Decision Tree:', best_depth)
print('Best validation accuracy for Sklearn Decision Tree:', best_val_acc)
ccp_test_acc = []
ccp_train_acc = []
ccp_val_acc = []
best_ccp_val = 0
best_model_ccp = None
for ccp_alpha in [0, 0.0001, 0.0003, 0.0005]:
    print(f"Sklearn Decision Tree Results after One Hot Encoding for ccp_alpha {ccp_alpha}:")
    skdt = DecisionTreeClassifier(criterion='entropy', ccp_alpha=ccp_alpha)
    skdt.fit(X_train_encoded, y_train)
    y_pred = skdt.predict(X_train_encoded)
    accuracy = np.sum(y_pred == y_train) / len(y_train)
    print(f"Sklearn Decision Tree Train Accuracy at ccp_alpha {ccp_alpha}: {accuracy * 100:.2f}%")
    ccp_train_acc.append(accuracy)
    y_pred = skdt.predict(X_test_encoded)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    print(f"Sklearn Decision Tree Test Accuracy at ccp_alpha {ccp_alpha}: {accuracy * 100:.2f}%")
    ccp_test_acc.append(accuracy)
    y_pred = skdt.predict(X_val_encoded)
    accuracy = np.sum(y_pred == y_val) / len(y_val)
    print(f"Sklearn Decision Tree Validation Accuracy at ccp_alpha {ccp_alpha}: {accuracy * 100:.2f}%")
    ccp_val_acc.append(accuracy)
    if accuracy > best_ccp_val:
        best_ccp_val = accuracy
        best_model_ccp = skdt

final_model = best_model_ccp if best_ccp_val > best_val_acc else best_model_depth

plt.title('Sklearn Decision Tree Accuracies vs CCP Alpha')
plt.plot([0, 0.0001, 0.0003, 0.0005], ccp_train_acc, label='Train Accuracy')
plt.plot([0, 0.0001, 0.0003, 0.0005], ccp_test_acc, label='Test Accuracy')
plt.xlabel('CCP Alpha')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('skl_ccp_alpha.png')

print('Best ccp_alpha for Sklearn Decision Tree:', best_model_ccp.ccp_alpha)
print('Best validation accuracy for Sklearn Decision Tree with CCP:', best_ccp_val)


# write best_model results to output_file_path
with open(output_file_path, 'w') as f:
    y_pred = final_model.predict(X_test_encoded)
    # write y_pred to file, it should have 1 column named "result", also perserve sequence of examples
    f.write("result\n")
    for pred in y_pred:
        f.write(f"{pred}\n")