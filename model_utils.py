"""Model loading, feature building and prediction for the Titanic dashboard (app.py)."""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "titanic_best_model.joblib"

# Same columns, in the same order, as the model was trained on in the notebook (section 19).
FEATURES = ["pclass", "sex_male", "age", "fare", "family_size", "is_alone", "has_cabin", "embarked_Q", "embarked_S"]

# Fill values learned from data/train.csv only (notebook sections 8 and 25), never from uploaded data.
TRAIN_AGE_MEDIANS = {
    (1, "female"): 35.0, (1, "male"): 40.0,
    (2, "female"): 28.0, (2, "male"): 30.0,
    (3, "female"): 21.5, (3, "male"): 25.0,
}
TRAIN_FARE_MEDIANS = {1: 60.2875, 2: 14.25, 3: 8.05}
MOST_COMMON_PORT = "S"

# Raw Kaggle-style columns an uploaded CSV must contain (any capitalisation). Values may be missing
# in age, fare, cabin and embarked; they are filled the same way as in the notebook.
REQUIRED_COLUMNS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "cabin", "embarked"]


def load_model(path=MODEL_PATH):
    """Load the saved tuned random forest."""
    return joblib.load(path)


def to_model_features(passengers):
    """Turn readable passenger columns into the 9 encoded columns the model expects.

    `passengers` needs: pclass, sex ('male'/'female'), age, fare, family_size, has_cabin (0/1)
    and embarked ('C'/'Q'/'S'). The encoding is written out by hand rather than with
    pd.get_dummies, because get_dummies only creates columns for values that appear in the data:
    a single Southampton passenger would get no embarked_Q column at all.
    """
    return pd.DataFrame({
        "pclass": passengers["pclass"].astype(int),
        "sex_male": (passengers["sex"] == "male").astype(int),
        "age": passengers["age"].astype(float),
        "fare": passengers["fare"].astype(float),
        "family_size": passengers["family_size"].astype(int),
        "is_alone": (passengers["family_size"] == 1).astype(int),
        "has_cabin": passengers["has_cabin"].astype(int),
        "embarked_Q": (passengers["embarked"] == "Q").astype(int),
        "embarked_S": (passengers["embarked"] == "S").astype(int),
    }, index=passengers.index)[FEATURES]


def passenger_features(pclass, sex, age, fare, family_size, has_cabin, embarked):
    """One-row feature table for a single hypothetical passenger entered in the app."""
    passenger = pd.DataFrame([{
        "pclass": pclass, "sex": sex, "age": age, "fare": fare,
        "family_size": family_size, "has_cabin": int(has_cabin), "embarked": embarked,
    }])
    return to_model_features(passenger)


def predict_survival(model, features):
    """Return (predicted labels, probability of surviving) for each row of `features`."""
    survived_col = list(model.classes_).index(1)
    return model.predict(features), model.predict_proba(features)[:, survived_col]


def prepare_uploaded(raw):
    """Validate and clean an uploaded raw passenger CSV.

    Returns (features, filled) where `filled` counts the values filled in per column.
    Raises ValueError with a readable message if the file cannot be used.
    """
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"The file is missing these columns: {', '.join(missing_cols)}")
    if df.empty:
        raise ValueError("The file has no passenger rows.")

    df["sex"] = df["sex"].astype(str).str.strip().str.lower()
    df["embarked"] = df["embarked"].str.strip().str.upper()
    for col in ["pclass", "age", "sibsp", "parch", "fare"]:
        df[col] = pd.to_numeric(df[col], errors="raise")  # text in a numeric column is an error, not a silent NaN

    bad_rows = (
        ~df["pclass"].isin([1, 2, 3])
        | ~df["sex"].isin(["male", "female"])
        | df[["sibsp", "parch"]].isna().any(axis=1)
        | (df["embarked"].notna() & ~df["embarked"].isin(["C", "Q", "S"]))
    )
    if bad_rows.any():
        first = bad_rows.idxmax() + 2  # +1 for the header line, +1 because file lines count from 1
        raise ValueError(
            f"{bad_rows.sum()} row(s) have invalid values (first one on line {first}). "
            "pclass must be 1, 2 or 3; sex must be male or female; sibsp and parch must be filled in; "
            "embarked must be C, Q, S or empty."
        )

    df["pclass"] = df["pclass"].astype(int)
    filled = {col: int(df[col].isna().sum()) for col in ["age", "fare", "embarked"]}

    group_age = pd.Series([TRAIN_AGE_MEDIANS[key] for key in zip(df["pclass"], df["sex"])], index=df.index)
    df["age"] = df["age"].fillna(group_age)
    df["fare"] = df["fare"].fillna(df["pclass"].map(TRAIN_FARE_MEDIANS))
    df["embarked"] = df["embarked"].fillna(MOST_COMMON_PORT)
    df["has_cabin"] = df["cabin"].notna().astype(int)
    df["family_size"] = df["sibsp"] + df["parch"] + 1

    return to_model_features(df), filled
