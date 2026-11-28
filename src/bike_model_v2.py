# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
FEATURE TOOLS FOR THE IMPROVED MODELS (used by Bicycle_Theft_Model_Improvement_v2.py and,
if a model built with them is approved, by the Flask API - pickle needs them importable).

Everything that LEARNS from data (target encoding, neighbourhood counts, medians, scaling)
is fitted inside the pipeline, so in cross-validation it only ever sees the training fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

DELAY_BANDS = ["same day", "1 day", "2-7 days", "8-30 days", "over 30 days"]


def add_derived(X):
    """Report-delay features that need no fitting: a delay band (category) and a same-day flag."""
    X = X.copy()
    days = np.expm1(X["LOG_REPORT_DELAY"]).round()
    X["DELAY_BAND"] = pd.cut(days, [-0.5, 0.5, 1.5, 7.5, 30.5, np.inf], labels=DELAY_BANDS).astype(object)
    X["DELAY_BAND"] = X["DELAY_BAND"].where(X["DELAY_BAND"].notna(), np.nan)
    X["SAME_DAY"] = (days == 0).astype(float).where(days.notna(), np.nan)
    return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace a category by log(1 + how often it occurs in the TRAINING data) - e.g. how many
    thefts a neighbourhood has. Unseen or missing values get 0. Fitted on the training fold only."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.counts_ = [X.iloc[:, j].value_counts() for j in range(X.shape[1])]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        cols = [np.log1p(X.iloc[:, j].map(c).fillna(0).astype(float)) for j, c in enumerate(self.counts_)]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{f}_count" for f in (input_features if input_features is not None else [])], dtype=object)


def build_preprocessor_v2(onehot, numeric, target_enc=(), frequency=(), min_frequency=30):
    """One-hot for small categories, smoothed TARGET ENCODING for many-valued ones (brand),
    FREQUENCY counts (neighbourhood theft density), and median-filled, standardised numbers."""
    parts = []
    if onehot:
        parts.append(("onehot", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                     sparse_output=False))]), list(onehot)))
    if target_enc:
        parts.append(("target", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("encode", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=42))]), list(target_enc)))
    if frequency:
        parts.append(("freq", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("count", FrequencyEncoder()), ("scale", StandardScaler())]), list(frequency)))
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                      list(numeric)))
    return ColumnTransformer(parts)
