"""Feature selection / encoding following report ch.4 (9 features kept).

Kept: age, sex, cp, restecg, thalach, oldpeak, slope, ca, thal.
Dropped (MRMR/ReliefF): trestbps, chol, fbs, exang.
Multi-level categoricals are one-hot encoded with a *fixed* category list so the
encoded layout is identical in Python and JS; sex stays binary; age/thalach/oldpeak
are z-scored with statistics from the training part only.
"""
import numpy as np
import pandas as pd

CONTINUOUS = ["age", "thalach", "oldpeak"]
BINARY = ["sex"]
CATEGORICAL = {"cp": [0, 1, 2, 3], "restecg": [0, 1, 2], "slope": [0, 1, 2],
               "ca": [0, 1, 2, 3, 4], "thal": [0, 1, 2, 3]}
FEATURES = ["age", "sex", "cp", "restecg", "thalach", "oldpeak", "slope", "ca", "thal"]


class Preprocessor:
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.mean = {c: float(df[c].mean()) for c in CONTINUOUS}
        # population std (ddof=0) -> trivial to replicate in JS
        self.std = {c: float(df[c].std(ddof=0)) for c in CONTINUOUS}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = [((df[c] - self.mean[c]) / self.std[c]).to_numpy(float) for c in CONTINUOUS]
        cols += [df[c].to_numpy(float) for c in BINARY]
        for c, levels in CATEGORICAL.items():
            cols += [(df[c] == v).to_numpy(float) for v in levels]
        return np.column_stack(cols)

    @staticmethod
    def feature_names() -> list[str]:
        names = list(CONTINUOUS) + list(BINARY)
        for c, levels in CATEGORICAL.items():
            names += [f"{c}={v}" for v in levels]
        return names

    def spec(self) -> dict:
        return {
            "continuous": CONTINUOUS, "mean": self.mean, "std": self.std,
            "binary": BINARY, "categorical": CATEGORICAL,
            "feature_names": self.feature_names(),
        }
