# cleaning_pipeline.py
# Amaç: Eksik değerleri sızıntısız doldurmak ve veri setini train/test olarak ayırmak.
# - Numeric: median
# - Categorical: most_frequent
# - One-hot encoder: (opsiyonel) Modül 3'te devreye alınacak
# Not: Burada sadece temizleme örüntüsü ve güvenli akış veriliyor.

from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_preprocessor(num_cols, cat_cols, scale_numeric=False, drop_first=True):
    num_steps = []
    num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore"))
    ])

    pre = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    return pre

def split_and_clean(df: pd.DataFrame, y_col: str, num_cols: list[str], cat_cols: list[str],
                    test_size: float = 0.2, random_state: int = 42, scale_numeric: bool = False):
    X = df[num_cols + cat_cols].copy()
    y = df[y_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pre = make_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)
    pre.fit(X_train)            # fit sadece train'de
    X_train_clean = pre.transform(X_train)
    X_test_clean  = pre.transform(X_test)

    # Özellik isimleri (OHE sonrası)
    feature_names = []
    try:
        feature_names = pre.get_feature_names_out().tolist()
    except Exception:
        pass

    return {
        "preprocessor": pre,
        "X_train": X_train_clean,
        "X_test": X_test_clean,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names
    }

if __name__ == "__main__":
    # Örnek kullanım
    data = {
        "fiyat": [2100000, 1650000, None, 980000, 3600000],
        "metrekare": [85, 70, 120, 55, None],
        "oda_sayisi": [3, 2, 4, 2, 5],
        "bina_yasi": [8, 15, 5, 25, 2],
        "semt": ["B", "A", "C", "A", "C"],
        "isitma": ["doğalgaz", "kömür", "doğalgaz", None, "doğalgaz"],
    }
    df = pd.DataFrame(data)
    num_cols = ["metrekare", "oda_sayisi", "bina_yasi"]
    cat_cols = ["semt", "isitma"]
    out = split_and_clean(df, "fiyat", num_cols, cat_cols, scale_numeric=False)
    print("X_train shape:", out["X_train"].shape, "X_test shape:", out["X_test"].shape)
    print("Feature names (truncated):", out["feature_names"][:8])
