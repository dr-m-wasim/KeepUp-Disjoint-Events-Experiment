"""Models, with preprocessing that is fitted on training data only.

To add a model, add one line to MODELS. Anything with scikit-learn's
fit/predict methods works, including a wrapped PyTorch model.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import TEXT

MODELS = {
    "majority": lambda seed: DummyClassifier(strategy="most_frequent"),
    "logistic": lambda seed: LogisticRegression(max_iter=2000, random_state=seed),
    "random_forest": lambda seed: RandomForestClassifier(n_estimators=200, random_state=seed),
}


def numeric_steps() -> Pipeline:
    """Fill gaps with the training median, tell the model which values were missing, and scale."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


def build_model(name: str, features: pd.DataFrame, seed: int) -> Pipeline:
    steps = []
    numeric = [c for c in features.columns if c != TEXT]
    if numeric:
        steps.append(("numeric", numeric_steps(), numeric))
    if TEXT in features.columns:
        steps.append(("text", TfidfVectorizer(max_features=5000), TEXT))
    return Pipeline([("prepare", ColumnTransformer(steps)), ("model", MODELS[name](seed))])
