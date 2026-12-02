import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score



def plot_3d_results(X_train, y_train, y_train_pred, X_test, y_test, y_test_pred, model_name):
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Rezultate detecție anomalii - {model_name}")

    datasets = [
        (X_train, y_train, "Train - Ground Truth "),
        (X_train, y_train_pred, "Train - Predicted"),
        (X_test, y_test, "Test - Ground Truth "),
        (X_test, y_test_pred, "Test - Predicted "),
    ]

    for idx, (X, labels, title) in enumerate(datasets, 1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        
      
        inliers = X[labels == 0]
        outliers = X[labels == 1]

        ax.scatter(inliers[:, 0], inliers[:, 1], inliers[:, 2], c="blue", label="Inliers (0)")
        ax.scatter(outliers[:, 0], outliers[:, 1], outliers[:, 2], c="red", marker="^", label="Outliers (1)")

        ax.set_title(title)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_zlabel("X3")
        ax.legend()

    plt.tight_layout()
    plt.show()



 
X_train, X_test, y_train, y_test = generate_data(
    n_train=300,
    n_test=200,
    n_features=3,
    contamination=0.15,
    random_state=42
)


ocsvm_linear = OCSVM(kernel="linear", contamination=0.15)
ocsvm_linear.fit(X_train)


y_train_pred_lin = ocsvm_linear.labels_
y_test_pred_lin = ocsvm_linear.predict(X_test)
y_test_scores_lin = ocsvm_linear.decision_function(X_test)

ba_lin = balanced_accuracy_score(y_test, y_test_pred_lin)
auc_lin = roc_auc_score(y_test, y_test_scores_lin)
print(f"[OCSVM - Linear] Balanced Accuracy: {ba_lin:.4f} | ROC AUC: {auc_lin:.4f}")

plot_3d_results(X_train, y_train, y_train_pred_lin, X_test, y_test, y_test_pred_lin, "OCSVM (Linear Kernel)")


ocsvm_rbf = OCSVM(kernel="rbf", contamination=0.15)
ocsvm_rbf.fit(X_train)

y_train_pred_rbf = ocsvm_rbf.labels_
y_test_pred_rbf = ocsvm_rbf.predict(X_test)
y_test_scores_rbf = ocsvm_rbf.decision_function(X_test)

ba_rbf = balanced_accuracy_score(y_test, y_test_pred_rbf)
auc_rbf = roc_auc_score(y_test, y_test_scores_rbf)
print(f"[OCSVM - RBF]    Balanced Accuracy: {ba_rbf:.4f} | ROC AUC: {auc_rbf:.4f}")

plot_3d_results(X_train, y_train, y_train_pred_rbf, X_test, y_test, y_test_pred_rbf, "OCSVM (RBF Kernel)")


deep_svdd = DeepSVDD(n_features=3, contamination=0.15)
deep_svdd.fit(X_train)

y_train_pred_dsvdd = deep_svdd.labels_
y_test_pred_dsvdd = deep_svdd.predict(X_test)
y_test_scores_dsvdd = deep_svdd.decision_function(X_test)

ba_dsvdd = balanced_accuracy_score(y_test, y_test_pred_dsvdd)
auc_dsvdd = roc_auc_score(y_test, y_test_scores_dsvdd)
print(f"[DeepSVDD]       Balanced Accuracy: {ba_dsvdd:.4f} | ROC AUC: {auc_dsvdd:.4f}")

plot_3d_results(X_train, y_train, y_train_pred_dsvdd, X_test, y_test, y_test_pred_dsvdd, "DeepSVDD")