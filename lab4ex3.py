import numpy as np
import scipy.io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD


mat = scipy.io.loadmat("shuttle.mat")
X = mat["X"]
y = mat["y"].ravel()  

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5
)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

contamination = float(np.mean(y_train))
n_features = X_train_norm.shape[1]

print(f"Dimensiune X_train: {X_train_norm.shape}, X_test: {X_test_norm.shape}")
print(f"Rata de contaminare (procent outliers): {contamination:.4f}\n")


def evaluate_model(model, X_tr, X_te, y_te, name):
    model.fit(X_tr)
    y_pred = model.predict(X_te)
    y_scores = model.decision_function(X_te)

    ba = balanced_accuracy_score(y_te, y_pred)
    auc = roc_auc_score(y_te, y_scores)
    print(f"{name:<40} | BA: {ba:.4f} | ROC AUC: {auc:.4f}")
    return ba, auc


print("--- Pasul 2: OCSVM vs DeepSVDD (Default) ---")

ocsvm = OCSVM(kernel="rbf", contamination=contamination)
evaluate_model(ocsvm, X_train_norm, X_test_norm, y_test, "OCSVM (RBF)")


deep_svdd_default = DeepSVDD(
    n_features=n_features,
    contamination=contamination,
)
evaluate_model(deep_svdd_default, X_train_norm, X_test_norm, y_test, "DeepSVDD (Default [64, 32])")


print("\n--- Pasul 3: Diferite arhitecturi DeepSVDD ---")

architectures = [
    [16, 8],              
    [32, 16, 8],          
    [64, 32, 16],         
    [128, 64, 32],        
    [64, 64, 32, 16]      
]

for arch in architectures:
    model = DeepSVDD(
        n_features=n_features,
        hidden_neurons=arch,
        contamination=contamination
    )
    evaluate_model(model, X_train_norm, X_test_norm, y_test, f"DeepSVDD {arch}")