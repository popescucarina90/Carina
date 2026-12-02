import numpy as np
import scipy.io
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

mat_cardio = scipy.io.loadmat("cardio.mat")
X = mat_cardio["X"]
y_pyod = mat_cardio["y"].ravel()  

X_train, X_test, y_train_pyod, y_test_pyod = train_test_split(
    X, y_pyod, train_size=0.4
)
y_train_sklearn = 1 - 2 * y_train_pyod
y_test_sklearn = 1 - 2 * y_test_pyod

train_contamination = float(np.mean(y_train_pyod))
print(f"Rata de contaminare în train (Cardio): {train_contamination:.4f}")


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("ocsvm", OneClassSVM())
])

nu_values = [0.01, 0.05, train_contamination, 0.15, 0.2, 0.3]
gamma_values = ["scale", "auto", 0.001, 0.01, 0.1, 1.0]

param_grid = [
    {
        "ocsvm__kernel": ["rbf", "sigmoid", "poly"],
        "ocsvm__gamma": gamma_values,
        "ocsvm__nu": nu_values,
    },
    {
        "ocsvm__kernel": ["linear"],
        "ocsvm__nu": nu_values,
    }
]


grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
)


grid_search.fit(X_train, y_train_sklearn)

best_model = grid_search.best_estimator_
y_test_pred = best_model.predict(X_test)
test_ba = balanced_accuracy_score(y_test_sklearn, y_test_pred)

print(f"\nCei mai buni parametri găsiți: {grid_search.best_params_}")
print(f"Balanced Accuracy (CV pe train): {grid_search.best_score_:.4f}")
print(f"Balanced Accuracy pe setul de test: {test_ba:.4f}")