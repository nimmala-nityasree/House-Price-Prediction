"""Clean the data, train the pipeline, save the model and metrics. Run: python train.py"""
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from features import CATEGORICAL, ENGINEERED, FEATURES, NUMERIC, add_features, clean


def build_model():
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC + ENGINEERED),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    pipe = Pipeline([("features", FunctionTransformer(add_features)), ("prep", prep),
                     ("model", LinearRegression())])
    # Prices are right-skewed, so fit on log(price) and convert back to dollars.
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1)


def main():
    df = clean(pd.read_csv("data/housing.csv"))
    df.to_csv("data/cleaned_housing.csv", index=False)
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df["price"], test_size=0.2, random_state=42)
    cv = cross_val_score(build_model(), X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    model = build_model().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mse = mean_squared_error(y_te, pred)
    metrics = {
        "mae": mean_absolute_error(y_te, pred), "mse": mse, "rmse": mse ** 0.5,
        "r2": r2_score(y_te, pred), "cv_r2": cv.mean(), "train_rows": len(X_tr), "test_rows": len(X_te),
        "baseline_mae": mean_absolute_error(y_te, np.full(len(y_te), y_tr.median())),
    }
    joblib.dump({"model": model, "metrics": metrics, "sklearn_version": sklearn.__version__,
                 "test": pd.DataFrame({"actual": y_te, "predicted": pred})},
                "models/house_price_model.joblib", compress=3)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
