import pandas as pd
import pickle
from imblearn.over_sampling import RandomOverSampler
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
import warnings
from sklearn.exceptions import ConvergenceWarning

PICKLE_DIR = "pickle files"

def plot_class_balance():
    # Load original training labels before oversampling
    with open(f"{PICKLE_DIR}/Y_train_original.pkl", "rb") as f:
        Y_train_original = pickle.load(f)

    with open(f"{PICKLE_DIR}/X_train.pkl", "rb") as f:
        X_train = pickle.load(f)

    with open(f"{PICKLE_DIR}/Y_train.pkl", "rb") as f:
        Y_train_resampled = pickle.load(f)

    # Original class counts
    before_counts = pd.Series(Y_train_original).value_counts().sort_index()

    # After oversampling counts
    after_counts = pd.Series(Y_train_resampled).value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(before_counts.index.astype(str), before_counts.values, color=["red", "green", "blue"])
    axes[0].set_title("Before Oversampling")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(["Rock (0)", "Paper (1)", "Scissors (2)"])

    axes[1].bar(after_counts.index.astype(str), after_counts.values, color=["red", "green", "blue"])
    axes[1].set_title("After Oversampling")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Count")
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["Rock (0)", "Paper (1)", "Scissors (2)"])

    plt.suptitle("Class Balance Before and After Oversampling", fontsize=14)
    plt.tight_layout()
    plt.show()

def plot_model_performance_from_test():
    model_names = ["knn", "naive_bayes", "decision_tree", "svm", "neural_net"]

    # Load test data
    with open(f"{PICKLE_DIR}/X_test.pkl", "rb") as f:
        X_test = pickle.load(f)

    with open(f"{PICKLE_DIR}/Y_test.pkl", "rb") as f:
        Y_test = pickle.load(f)

    # Load models
    models = {}
    for name in model_names:
        with open(f"{PICKLE_DIR}/{name}_model.pkl", "rb") as f:
            models[name] = pickle.load(f)

    # Calculate scores
    scores = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        scores[name] = {
            "F1": f1_score(Y_test, y_pred, average="macro"),
            "Accuracy": accuracy_score(Y_test, y_pred)
        }

    # Create DataFrame and plot
    df_scores = pd.DataFrame(scores).T
    df_scores.plot(kind="bar", figsize=(8, 5), color=['red', 'blue'])
    plt.title("Model Performance Comparison (on test set)")
    plt.ylabel("Score")
    plt.ylim(0.6, 1.0)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_best():
    # Load best model
    with open(f"{PICKLE_DIR}/best_model.pkl", "rb") as f:
        best_model = pickle.load(f)

    # Load test data
    with open(f"{PICKLE_DIR}/X_test.pkl", "rb") as f: X_test = pickle.load(f)
    with open(f"{PICKLE_DIR}/Y_test.pkl", "rb") as f: Y_test = pickle.load(f)

    # Predict and compute confusion matrix
    Y_pred = best_model.predict(X_test)
    cm = confusion_matrix(Y_test, Y_pred)

    # Plot
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['rock (0)', 'paper (1)', 'scissors (2)'],
                yticklabels=['rock (0)', 'paper (1)', 'scissors (2)'])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix of Best Model")
    plt.tight_layout()
    plt.show()

def plot_knn_metrics():
    # Load metrics
    with open(f"{PICKLE_DIR}/knn_metrics.pkl", "rb") as f:
        metrics = pickle.load(f)

    # Load the best KNN model (selected based on validation performance) to retrieve its chosen K and p values
    with open(f"{PICKLE_DIR}/knn_model.pkl", "rb") as f:

        best_knn = pickle.load(f)
    best_k = best_knn.n_neighbors
    best_p = best_knn.p

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    # Plot metrics for each p value (1=Manhattan, 2=Euclidean)
    for idx, p_val in enumerate(sorted(set(p for _, p in metrics.keys()))):
        ax = axes[idx]
        ks = sorted([k for k, p in metrics.keys() if p == p_val])
        accs = [metrics[(k, p_val)]["Accuracy"] for k in ks]
        f1s = [metrics[(k, p_val)]["F1"] for k in ks]

        ax.plot(ks, accs, marker='o', label="Accuracy")
        ax.plot(ks, f1s, marker='s', label="F1 Score")
        ax.set_title(f"KNN Metrics (p={p_val})")
        ax.set_xlabel("K")
        ax.set_ylabel("Score")
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Highlight the K chosen based on validation performance
        if p_val == best_p:
            best_idx = ks.index(best_k)
            ax.axvline(x=best_k, color='red', linestyle='--', label=f"Chosen K={best_k}")
            ax.scatter(best_k, accs[best_idx], color='red', s=100, edgecolor='k')
            ax.scatter(best_k, f1s[best_idx], color='red', s=100, edgecolor='k')

    plt.tight_layout()
    plt.show()

#Visualizations

plot_class_balance()
plot_model_performance_from_test()
plot_confusion_matrix_best()
plot_knn_metrics()