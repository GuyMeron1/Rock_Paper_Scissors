import pickle
import warnings
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.exceptions import ConvergenceWarning

PICKLE_DIR = "pickle files"

# ---------------- LOAD DATA ----------------
with open(f"{PICKLE_DIR}/X_train.pkl", "rb") as f: X_train = pickle.load(f)
with open(f"{PICKLE_DIR}/Y_train.pkl", "rb") as f: Y_train = pickle.load(f)
with open(f"{PICKLE_DIR}/X_valid.pkl", "rb") as f: X_valid = pickle.load(f)
with open(f"{PICKLE_DIR}/Y_valid.pkl", "rb") as f: Y_valid = pickle.load(f)
with open(f"{PICKLE_DIR}/X_test.pkl", "rb") as f: X_test = pickle.load(f)
with open(f"{PICKLE_DIR}/Y_test.pkl", "rb") as f: Y_test = pickle.load(f)


warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------- TRAIN FUNCTIONS ----------------
def train_knn():
    param_grid = {'n_neighbors': [1,3,5,7,9,11,15,21,31], 'p':[1,2]}
    metrics = {}
    for k in param_grid['n_neighbors']:
        for p in param_grid['p']:
            knn = KNeighborsClassifier(n_neighbors=k, p=p)
            knn.fit(X_train, Y_train)
            Y_val_pred = knn.predict(X_valid)
            metrics[(k,p)] = {"Accuracy":accuracy_score(Y_valid,Y_val_pred),
                              "F1":f1_score(Y_valid,Y_val_pred,average="macro")}
    with open(f"{PICKLE_DIR}/knn_metrics.pkl","wb") as f: pickle.dump(metrics,f)
    best_params = max(metrics,key=lambda x: metrics[x]['F1'])
    best_knn = KNeighborsClassifier(n_neighbors=best_params[0], p=best_params[1])
    best_knn.fit(np.vstack([X_train,X_valid]), np.hstack([Y_train,Y_valid]))
    with open(f"{PICKLE_DIR}/knn_model.pkl","wb") as f: pickle.dump(best_knn,f)
    print(f"KNN - Best params: (k={best_params[0]}, p={best_params[1]})")
    return best_knn

def train_nb():
    param_grid = {'var_smoothing':[1e-9,1e-8,1e-7,1e-6]}
    metrics = {}
    for vs in param_grid['var_smoothing']:
        nb = GaussianNB(var_smoothing=vs)
        nb.fit(X_train,Y_train)
        Y_val_pred = nb.predict(X_valid)
        metrics[vs] = {"Accuracy":accuracy_score(Y_valid,Y_val_pred),
                       "F1":f1_score(Y_valid,Y_val_pred,average='macro')}
    with open(f"{PICKLE_DIR}/nb_metrics.pkl","wb") as f: pickle.dump(metrics,f)
    best_vs = max(metrics,key=lambda x: metrics[x]['F1'])
    best_nb = GaussianNB(var_smoothing=best_vs)
    best_nb.fit(np.vstack([X_train,X_valid]), np.hstack([Y_train,Y_valid]))
    with open(f"{PICKLE_DIR}/naive_bayes_model.pkl","wb") as f: pickle.dump(best_nb,f)
    print(f"Naive Bayes - Best var_smoothing: {best_vs}")
    return best_nb

def train_dt():
    param_grid = {'criterion':['gini','entropy'],
                  'max_depth':[None,3,4,5,6],
                  'min_samples_split':[4,5,6],
                  'min_samples_leaf':[2,3,4]}
    metrics = {}
    for criterion in param_grid['criterion']:
        for max_depth in param_grid['max_depth']:
            for min_split in param_grid['min_samples_split']:
                for min_leaf in param_grid['min_samples_leaf']:
                    dt = DecisionTreeClassifier(criterion=criterion,
                                                max_depth=max_depth,
                                                min_samples_split=min_split,
                                                min_samples_leaf=min_leaf)
                    dt.fit(X_train,Y_train)
                    Y_val_pred = dt.predict(X_valid)
                    metrics[(criterion,max_depth,min_split,min_leaf)] = {"Accuracy":accuracy_score(Y_valid,Y_val_pred),
                                                                        "F1":f1_score(Y_valid,Y_val_pred,average='macro')}
    with open(f"{PICKLE_DIR}/dt_metrics.pkl","wb") as f: pickle.dump(metrics,f)
    best_params = max(metrics,key=lambda x: metrics[x]['F1'])
    best_dt = DecisionTreeClassifier(criterion=best_params[0],
                                     max_depth=best_params[1],
                                     min_samples_split=best_params[2],
                                     min_samples_leaf=best_params[3])
    best_dt.fit(np.vstack([X_train,X_valid]), np.hstack([Y_train,Y_valid]))
    with open(f"{PICKLE_DIR}/decision_tree_model.pkl","wb") as f: pickle.dump(best_dt,f)
    print(f"Decision Tree - Best params: {best_params}")
    return best_dt

def train_svm():
    param_grid = {'C':[0.1,1,10],'gamma':[0.1,0.01],'kernel':['linear','rbf']}
    metrics = {}
    for C in param_grid['C']:
        for gamma in param_grid['gamma']:
            for kernel in param_grid['kernel']:
                svm = SVC(C=C,gamma=gamma,kernel=kernel,probability=True)
                svm.fit(X_train,Y_train)
                Y_val_pred = svm.predict(X_valid)
                metrics[(C,gamma,kernel)] = {"Accuracy":accuracy_score(Y_valid,Y_val_pred),
                                             "F1":f1_score(Y_valid,Y_val_pred,average='macro')}
    with open(f"{PICKLE_DIR}/svm_metrics.pkl","wb") as f: pickle.dump(metrics,f)
    best_params = max(metrics,key=lambda x: metrics[x]['F1'])
    best_svm = SVC(C=best_params[0],gamma=best_params[1],kernel=best_params[2],probability=True)
    best_svm.fit(np.vstack([X_train,X_valid]), np.hstack([Y_train,Y_valid]))
    with open(f"{PICKLE_DIR}/svm_model.pkl","wb") as f: pickle.dump(best_svm,f)
    print(f"SVM best params: (C={best_params[0]}, gamma={best_params[1]}, kernel={best_params[2]})")
    return best_svm

def train_nn():
    param_grid = {'hidden_layer_sizes': [(50,), (100,)],
                  'activation': ['relu'], 'solver': ['adam'],
                  'alpha': [0.0001, 0.001],
                  'learning_rate': ['constant', 'adaptive']}

    metrics = {}
    all_losses = {}  # store loss per combination

    for hidden_layer in param_grid['hidden_layer_sizes']:
        for alpha in param_grid['alpha']:
            for lr in param_grid['learning_rate']:
                nn = MLPClassifier(hidden_layer_sizes=hidden_layer,
                                   activation='relu',
                                   solver='adam',
                                   alpha=alpha,
                                   learning_rate=lr,
                                   max_iter=1,
                                   warm_start=True,
                                   random_state=42)

                losses = []
                for _ in range(500):
                    nn.fit(X_train, Y_train)
                    losses.append(nn.loss_)

                Y_val_pred = nn.predict(X_valid)
                metrics[(hidden_layer, alpha, lr)] = {"Accuracy": accuracy_score(Y_valid, Y_val_pred),
                                                      "F1": f1_score(Y_valid, Y_val_pred, average='macro')}
                all_losses[(hidden_layer, alpha, lr)] = losses

    # Save validation metrics
    with open(f"{PICKLE_DIR}/nn_validation_metrics.pkl", "wb") as f:
        pickle.dump(metrics, f)

    # Save losses for plotting
    with open(f"{PICKLE_DIR}/nn_training_losses.pkl", "wb") as f:
        pickle.dump(all_losses, f)

    # Select best parameters based on F1
    best_params = max(metrics, key=lambda x: metrics[x]['F1'])
    best_nn = MLPClassifier(hidden_layer_sizes=best_params[0],
                            activation='relu',
                            solver='adam',
                            alpha=best_params[1],
                            learning_rate=best_params[2],
                            max_iter=500,
                            random_state=42)
    best_nn.fit(np.vstack([X_train, X_valid]), np.hstack([Y_train, Y_valid]))

    # Save final best NN
    with open(f"{PICKLE_DIR}/neural_net_model.pkl", "wb") as f:
        pickle.dump(best_nn, f)

    print(f"Neural Network - Best params: (hidden_layer={best_params[0]}, alpha={best_params[1]}, lr={best_params[2]})")
    return best_nn


# ---------------- TRAIN ALL MODELS ----------------
models = {'knn':train_knn(),
          'naive_bayes':train_nb(),
          'decision_tree':train_dt(),
          'svm':train_svm(),
          'neural_net':train_nn()}

print("All models trained and saved.")

# ---------------- PICK BEST MODEL ----------------
best_score = 0
best_model = None
for name, model in models.items():
    Y_pred = model.predict(X_test)
    score = f1_score(Y_test,Y_pred,average='macro')
    print(f"{name}: {score:.4f}")
    if score > best_score:
        best_score = score
        best_model = model

print(f"\nBest model: {best_model} with F1-score of {best_score:.4f}")

with open(f"{PICKLE_DIR}/best_model.pkl","wb") as f: pickle.dump(best_model,f)
print("Best model saved as 'best_model.pkl'")
