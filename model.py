"""Same pipeline and GridSearchCV setup as the notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "mpg.csv"


def train():
    df = pd.read_csv(DATA_PATH).dropna(subset=["horsepower"])
    X_train, X_test, y_train, y_test = train_test_split(
        df[["horsepower"]], df["mpg"], test_size=0.2, random_state=42
    )
    pipeline = Pipeline([
        ("poly", PolynomialFeatures(include_bias=False)),
        ("scaler", StandardScaler()),
        ("linreg", LinearRegression()),
    ])
    grid = GridSearchCV(
        pipeline,
        {"poly__degree": list(range(1, 11))},
        cv=5,
        scoring="neg_root_mean_squared_error",
    )
    grid.fit(X_train, y_train)
    pred = grid.predict(X_test)
    return {
        "model": grid.best_estimator_,
        "degree": grid.best_params_["poly__degree"],
        "r2": r2_score(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "cv": pd.DataFrame({
            "Degree": range(1, 11),
            "CV RMSE": -grid.cv_results_["mean_test_score"],
        }),
        "data": df,
    }
