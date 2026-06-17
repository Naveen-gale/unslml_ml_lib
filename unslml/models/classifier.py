from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, r2_score

CLASSIFICATION_MODELS = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "knn": KNeighborsClassifier
}

REGRESSION_MODELS = {
    "linear_regression": LinearRegression,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "knn": KNeighborsRegressor
}

CLASSIFICATION_PARAMS = {
    "logistic_regression": {"C": [0.1, 1.0, 10.0], "max_iter": [1000]},
    "decision_tree": {"max_depth": [3, 5, None]},
    "random_forest": {"n_estimators": [10, 50]},
    "knn": {"n_neighbors": [3, 5]}
}

REGRESSION_PARAMS = {
    "linear_regression": {},
    "decision_tree": {"max_depth": [3, 5, None]},
    "random_forest": {"n_estimators": [10, 50]},
    "knn": {"n_neighbors": [3, 5]}
}

def train_models(X_train, X_test, y_train, y_test, task_type="classification"):
    results = {}
    best_models = {}

    if task_type == "regression":
        models_dict = REGRESSION_MODELS
        params_dict = REGRESSION_PARAMS
        scoring = "r2"
        metric_fn = r2_score
    else:
        models_dict = CLASSIFICATION_MODELS
        params_dict = CLASSIFICATION_PARAMS
        scoring = "accuracy"
        metric_fn = accuracy_score

    for name, model_class in models_dict.items():
        params = params_dict.get(name, {})
        grid_search = GridSearchCV(
            estimator=model_class(),
            param_grid=params,
            cv=3,
            scoring=scoring,
            n_jobs=-1
        )

        grid_search.fit(X_train, y_train)
        y_pred = grid_search.predict(X_test)
        results[name] = metric_fn(y_test, y_pred)
        best_models[name] = grid_search.best_estimator_

    return results, best_models