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


def build_model(name: str, features: pd.DataFrame, seed: int) -> Pipeline:
    steps = []
    numeric = [c for c in features.columns if c != TEXT]
    if numeric:
        steps.append(("numeric", make_pipeline(SimpleImputer(), StandardScaler()), numeric))
    if TEXT in features.columns:
        steps.append(("text", TfidfVectorizer(max_features=5000), TEXT))
    return Pipeline([("prepare", ColumnTransformer(steps)), ("model", MODELS[name](seed))])
