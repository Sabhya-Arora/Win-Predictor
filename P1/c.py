import pandas as pd
import numpy as np
from decision_tree import DecisionTree, load_data, one_hot_encode, prune_tree, nodes_count
from matplotlib import pyplot as plt
from time import time
import sys
train_data_path = sys.argv[1]
val_data_path = sys.argv[2]
test_data_path = sys.argv[3]
output_file_path = sys.argv[4]

X_train, y_train, X_val, y_val, X_test, y_test = load_data(train_data_path, val_data_path, test_data_path)
X_train_encoded, X_val_encoded, X_test_encoded = one_hot_encode(X_train, X_val, X_test)

models_one_hot = []
for depth in [15, 25, 35, 45]:
    print(f"Results after One Hot Encoding for depth {depth}:")
    model = DecisionTree(max_depth=depth)
    start_time = time()
    model.fit(X_train_encoded, y_train)
    end_time = time()
    print(f"Training time for depth {depth}: {end_time - start_time:.2f} seconds")
    y_pred = model.predict(X_train_encoded)
    accuracy = np.sum(y_pred == y_train) / len(y_train)
    print(f"Train Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    y_pred = model.predict(X_test_encoded)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    print(f"Test Accuracy at depth {depth}: {accuracy * 100:.2f}%")
    models_one_hot.append(model)

entropy_acc = []
nodes_prune = []
final_model = None
for depth, model in zip([15, 25, 35, 45], models_one_hot):
    pred = model.predict(X_val_encoded)
    accuracy_before = len(pred[pred == y_val]) / len(X_val_encoded)
    print(f"Validation accuracy before pruning at depth {depth}: {accuracy_before * 100:.2f}%")
    print(f"Post-pruning results for depth {depth}:")
    nodes_initial = nodes_count(model.root)
    improvement = None
    nodes_pruned = 0
    train_acc = []
    test_acc = []
    val_acc = []
    nodes = []
    while (improvement is None or improvement >= 0):
        improvement, node_to_prune = prune_tree(model.root, model, X_val_encoded, y_val)
        improvement /= len(y_val)
        if improvement >= 0:
            # calculate nodes pruned from the subtree
            nodes_pruned += nodes_count(node_to_prune) - 1
            nodes.append(nodes_initial - nodes_pruned)
            node_to_prune.children = []  # Prune the best node
            # print(f"Pruned tree at depth {depth} with improvement {improvement:.4f}")
            y_pred = model.predict(X_test_encoded)
            accuracy = np.sum(y_pred == y_test) / len(y_test)
            # print(f"Test Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")
            test_acc.append(accuracy)
            y_pred = model.predict(X_train_encoded)
            accuracy = np.sum(y_pred == y_train) / len(y_train)
            # print(f"Train Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")
            train_acc.append(accuracy)
            y_pred = model.predict(X_val_encoded)
            accuracy = np.sum(y_pred == y_val) / len(y_val)
            # print(f"Validation Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")
            val_acc.append(accuracy)
        else:
            print(f"No pruning improvement found for depth {depth}")
    entropy_acc.append((train_acc, test_acc, val_acc))
    print(f'Final nodes number:', nodes_count(model.root))
    nodes_prune.append(nodes)
    if depth == 35:
        final_model = model
    # final train, test, validation after pruning
    y_pred = model.predict(X_test_encoded)
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    print(f"Final Test Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")
    y_pred = model.predict(X_train_encoded)
    accuracy = np.sum(y_pred == y_train) / len(y_train)
    print(f"Final Train Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")
    y_pred = model.predict(X_val_encoded)
    accuracy = np.sum(y_pred == y_val) / len(y_val)
    print(f"Final Validation Accuracy after pruning at depth {depth}: {accuracy * 100:.2f}%")

# a subplot for every depth
plt.figure(figsize=(10, 4))

for i, depth in enumerate([15, 25]):

    plt.subplot(1, 2, i + 1)
    train_acc, test_acc, val_acc = entropy_acc[i]
    #scatter plot with lines also
    plt.scatter(nodes_prune[i], train_acc, label='Train Accuracy after Pruning')
    plt.scatter(nodes_prune[i], test_acc, label='Test Accuracy after Pruning')
    plt.scatter(nodes_prune[i], val_acc, label='Validation Accuracy after Pruning')
    plt.plot(nodes_prune[i], train_acc, label='Train Accuracy after Pruning')
    plt.plot(nodes_prune[i], test_acc, label='Test Accuracy after Pruning')
    plt.plot(nodes_prune[i], val_acc, label='Validation Accuracy after Pruning')
    plt.gca().invert_xaxis()
    plt.xlabel('Number of Nodes')
    plt.ylabel('Accuracy')
    # plt.title(f'Decision Tree Accuracy after Pruning (Depth {depth})')
    # plt.legend()



plt.tight_layout()
plt.savefig('ohe_prune_2.png')
plt.close()

plt.figure(figsize=(10, 4))
for i, depth in enumerate([35, 45]):

    plt.subplot(1, 2, i + 1)
    train_acc, test_acc, val_acc = entropy_acc[i + 2]
    plt.scatter(nodes_prune[i + 2], train_acc, label='Train Accuracy after Pruning')
    plt.scatter(nodes_prune[i + 2], test_acc, label='Test Accuracy after Pruning')
    plt.scatter(nodes_prune[i + 2], val_acc, label='Validation Accuracy after Pruning')
    plt.plot(nodes_prune[i + 2], train_acc, label='Train Accuracy after Pruning')
    plt.plot(nodes_prune[i + 2], test_acc, label='Test Accuracy after Pruning')
    plt.plot(nodes_prune[i + 2], val_acc, label='Validation Accuracy after Pruning')
    plt.gca().invert_xaxis()
    plt.xlabel('Number of Nodes Pruned')
    plt.ylabel('Accuracy')
    # plt.title(f'Decision Tree Accuracy after Pruning (Depth {depth})')
    # plt.legend()



plt.tight_layout()
plt.savefig('ohe_prune_4.png')

# write best_model results to output_file_path
with open(output_file_path, 'w') as f:
    y_pred = final_model.predict(X_test_encoded)
    # write y_pred to file, it should have 1 column named "result", also perserve sequence of examples
    f.write("result\n")
    for pred in y_pred:
        f.write(f"{pred}\n")