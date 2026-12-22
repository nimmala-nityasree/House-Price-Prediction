"""Shared by training, notebook and app so the saved pipeline loads anywhere."""
import pandas as pd

COLUMNS = {
    "Gr Liv Area": "living_area", "Lot Area": "lot_area", "Total Bsmt SF": "basement_area",
    "Bedroom AbvGr": "bedrooms", "Full Bath": "full_baths", "Half Bath": "half_baths",
    "Garage Cars": "garage_cars", "Fireplaces": "fireplaces", "Year Built": "year_built",
    "Overall Qual": "quality", "Overall Cond": "condition", "Neighborhood": "neighborhood",
    "Bldg Type": "building_type", "Kitchen Qual": "kitchen_quality",
    "Central Air": "central_air", "SalePrice": "price",
}
FEATURES = [c for c in COLUMNS.values() if c != "price"]
CATEGORICAL = ["neighborhood", "building_type", "kitchen_quality", "central_air"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
ENGINEERED = ["total_area", "total_baths", "age"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fixed rules only. Anything learned from data (imputing, scaling) is in the pipeline."""
    df = raw[list(COLUMNS)].rename(columns=COLUMNS).drop_duplicates()
    # The dataset author advises removing the few homes above 4,000 sq ft.
    return df[df["living_area"] <= 4000].reset_index(drop=True)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["total_area"] = X["living_area"] + X["basement_area"]
    X["total_baths"] = X["full_baths"] + 0.5 * X["half_baths"]
    X["age"] = 2010 - X["year_built"]  # 2010 is the last sale year in the data
    return X
