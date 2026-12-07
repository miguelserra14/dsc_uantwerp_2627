"""Preprocessor, metrics, decision rules and model wrappers used by preprocessing.ipynb.

Generic code only: the column lists come from col_config.py through the notebook.
  1. Preprocessor (README "Preprocessor"): small custom pieces + sklearn components inside a ColumnTransformer,
     assembled by one class whose settings are plain constructor arguments. It runs inside Pipeline /
     cross_validate (refitted in every fold), and every ablation is one set_params call,
     e.g. pipe.set_params(pre__scaling=None).
  2. Metrics on ranks 0..7 (official: 1-notch accuracy) and decision rules (window / argmax).
  3. Model wrappers: regression on the rank used as a classifier; the expected rank as a regressor (XAI).
After changing this file, restart the notebook kernel so the new version is imported.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from dsc_utils import N_CLASSES, level_text


# =========================================================================================================
# 1. Preprocessor
# =========================================================================================================
def date_parts(X, cols):
    """Dates -> year, month, weekday, is_weekend (stateless). Returns (X without the raw date
    columns, {derived column: raw date column})."""
    X = X.copy()
    origin = {}
    for c in cols:
        d = pd.to_datetime(X[c], errors="coerce")
        X[f"{c}__year"] = d.dt.year
        X[f"{c}__month"] = d.dt.month
        X[f"{c}__weekday"] = d.dt.dayofweek
        X[f"{c}__is_weekend"] = (d.dt.dayofweek >= 5).astype(float).where(d.notna())
        origin.update({f"{c}__{p}": c for p in ["year", "month", "weekday", "is_weekend"]})
    return X.drop(columns=list(cols)), origin


def ohe_feature_name(feature, category):
    return f"{feature}__{category}"


class Clipper(BaseEstimator, TransformerMixin):
    """Converts to numbers (text that is not a number -> NaN) and clips at quantiles learned on
    train. quantiles=None: conversion only."""
    def __init__(self, quantiles=(0.01, 0.99)):
        self.quantiles = quantiles

    @staticmethod
    def _numeric(X):
        return X.apply(pd.to_numeric, errors="coerce").astype(float)

    def fit(self, X, y=None):
        Xn = self._numeric(X)
        self.columns_ = list(Xn.columns)
        if self.quantiles is not None:
            self.lo_, self.hi_ = Xn.quantile(self.quantiles[0]), Xn.quantile(self.quantiles[1])
        return self

    def transform(self, X):
        Xn = self._numeric(X[self.columns_])
        if self.quantiles is not None:
            Xn = Xn.clip(self.lo_, self.hi_, axis=1)
        return Xn

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class CategoryCleaner(BaseEstimator, TransformerMixin):
    """Missing -> missing_label; levels under rare_min_frac (train) and unseen levels -> rare_label.
    The missing label is never grouped."""
    def __init__(self, rare_min_frac=0.01, missing_label="Missing", rare_label="Other"):
        self.rare_min_frac = rare_min_frac
        self.missing_label = missing_label
        self.rare_label = rare_label

    def _text(self, X):
        return pd.DataFrame({c: level_text(X[c]).fillna(self.missing_label) for c in X.columns},
                            index=X.index)

    def fit(self, X, y=None):
        T = self._text(X)
        self.columns_ = list(T.columns)
        self.levels_ = {}
        for c in self.columns_:
            freq = T[c].value_counts(normalize=True)
            self.levels_[c] = sorted(set(freq[freq >= self.rare_min_frac].index) | {self.missing_label})
        return self

    def transform(self, X):
        T = self._text(X[self.columns_])
        return pd.DataFrame({c: T[c].where(T[c].isin(self.levels_[c]), self.rare_label)
                             for c in self.columns_}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class HighCardEncoder(BaseEstimator, TransformerMixin):
    """Supervised encoding of high-cardinality columns, learned from the training target only.
    method "ratio": one-vs-rest supervised ratio per class (m-estimate toward the class prior)
           "woe":   one-vs-rest WoE per class
           "meanrank": one column, the smoothed mean rank of the level (uses the order of the classes)
    Unseen levels get the prior (ratio / meanrank) or 0 (WoE).
    oof_folds >= 2: fit_transform encodes every training row with a mapping learned on the other folds
    (out-of-fold: the model does not see the row's own target in its encoding); transform (validation
    fold, test, scoring) always uses the mapping learned on all training rows."""
    def __init__(self, method="ratio", smoothing=1.0, woe_adjustment=0.5, oof_folds=0, random_state=None):
        self.method = method
        self.smoothing = smoothing
        self.woe_adjustment = woe_adjustment
        self.oof_folds = oof_folds
        self.random_state = random_state

    def _keys(self):
        return ["meanrank"] if self.method == "meanrank" else list(self.classes_)

    def _name(self, c, k):
        return f"{c}__meanrank" if k == "meanrank" else f"{c}__{self.method}_{k}"

    def _learn(self, X, y):
        m, a = self.smoothing, self.woe_adjustment
        maps, defaults = {}, {}
        for c in self.columns_:
            counts = pd.crosstab(X[c], y).reindex(columns=self.classes_, fill_value=0)
            n_cat = counts.sum(axis=1)
            mc, dc = {}, {}
            if self.method == "meanrank":
                prior = float(y.mean())
                ranks = pd.Series(self.classes_.astype(float), index=self.classes_)
                mc["meanrank"] = (counts @ ranks + m * prior) / (n_cat + m)
                dc["meanrank"] = prior
            else:
                for k in self.classes_:
                    pos = counts[k]
                    if self.method == "ratio":
                        prior = float((y == k).mean())
                        mc[k] = (pos + m * prior) / (n_cat + m)
                        dc[k] = prior
                    else:
                        neg = n_cat - pos
                        mc[k] = np.log(((pos + a) / (pos.sum() + a)) / ((neg + a) / (neg.sum() + a)))
                        dc[k] = 0.0
            maps[c], defaults[c] = mc, dc
        return maps, defaults

    def _encode(self, X, maps, defaults):
        return pd.DataFrame({self._name(c, k): X[c].map(maps[c][k]).astype(float).fillna(defaults[c][k])
                             for c in self.columns_ for k in self._keys()}, index=X.index)

    def fit(self, X, y):
        if self.method not in ("ratio", "woe", "meanrank"):
            raise ValueError("high_card_method must be 'ratio', 'woe' or 'meanrank'")
        y = pd.Series(np.asarray(y), index=X.index)
        self.columns_ = list(X.columns)
        self.classes_ = np.sort(y.unique())
        self.maps_, self.defaults_ = self._learn(X, y)
        return self

    def transform(self, X):
        check_is_fitted(self, "maps_")
        return self._encode(X[self.columns_], self.maps_, self.defaults_)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if not self.oof_folds or self.oof_folds < 2:
            return self.transform(X)
        y = pd.Series(np.asarray(y), index=X.index)
        out = pd.DataFrame(np.nan, index=X.index, columns=self.get_feature_names_out())
        folds = StratifiedKFold(n_splits=self.oof_folds, shuffle=True, random_state=self.random_state)
        for tr, va in folds.split(X, y):
            maps, defaults = self._learn(X.iloc[tr], y.iloc[tr])
            out.iloc[va] = self._encode(X.iloc[va], maps, defaults).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self._name(c, k) for c in self.columns_ for k in self._keys()], dtype=object)


class OrdinalRank(BaseEstimator, TransformerMixin):
    """Rank in the configured order (first level = 0); missing or unknown levels -> -1."""
    def __init__(self, orders=None):
        self.orders = orders

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.maps_ = {c: {k: i for i, k in enumerate(level_text(pd.Series(list(self.orders[c]))))}
                      for c in self.columns_}
        return self

    def transform(self, X):
        return pd.DataFrame({c: level_text(X[c]).map(self.maps_[c]).fillna(-1).astype(int)
                             for c in self.columns_}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class Preprocessor(BaseEstimator, TransformerMixin):
    """Steps (statistics learned in fit, i.e. on the training rows of each fold):
    1. dates -> parts (numeric afterwards)   2. drop columns with > max_missing_frac missing
    3. numeric: to number -> clip -> median impute (+ indicator) -> scale   (impute=None: NaN kept)
    4. nominal: Missing / rare -> Other, then one-hot (<= high_card_threshold levels) or
       supervised encoding ratio / WoE / meanrank (more levels, or listed in high_card),
       out-of-fold on the training rows if oof_folds >= 2
    5. ordinal: rank in the configured order, missing / unknown -> -1
    `columns`: dict with numeric / nominal / high_card / ordinal / datetime (from col_config.py).
    It is never written to the experiment log (confidential).
    `feature_origin_` maps every output feature to its original variable."""
    def __init__(self, columns=None, max_missing_frac=0.60, add_missing_indicator=True, impute="median",
                 clip_quantiles=(0.01, 0.99), scaling="zscore", rare_min_frac=0.01,
                 high_card_threshold=40, high_card_method="ratio", oof_folds=0, ratio_smoothing=1.0,
                 woe_adjustment=0.5, missing_label="Missing", rare_label="Other", random_state=None):
        self.columns = columns
        self.max_missing_frac = max_missing_frac
        self.add_missing_indicator = add_missing_indicator
        self.impute = impute
        self.oof_folds = oof_folds
        self.random_state = random_state
        self.clip_quantiles = clip_quantiles
        self.scaling = scaling
        self.rare_min_frac = rare_min_frac
        self.high_card_threshold = high_card_threshold
        self.high_card_method = high_card_method
        self.ratio_smoothing = ratio_smoothing
        self.woe_adjustment = woe_adjustment
        self.missing_label = missing_label
        self.rare_label = rare_label

    def _list(self, key):
        return list((self.columns or {}).get(key, []))

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        # Own fit_transform (not fit().transform()): the training rows must go through the
        # encoders' fit_transform, so out-of-fold target encoding is used for them.
        X, self.date_origin_ = date_parts(X, self._list("datetime"))
        num_all = self._list("numeric") + list(self.date_origin_)
        cat_all = list(dict.fromkeys(self._list("nominal") + self._list("high_card")))
        ord_all = self._list("ordinal")          # dict keys

        miss = X[num_all + cat_all + ord_all].isna().mean()
        self.dropped_missing_ = sorted(miss[miss > self.max_missing_frac].index)
        keep = lambda cols: [c for c in cols if c not in self.dropped_missing_]
        self.num_cols_, self.ord_cols_ = keep(num_all), keep(ord_all)

        forced = set(self._list("high_card"))
        self.ohe_cols_, self.hc_cols_ = [], []
        for c in keep(cat_all):
            n_levels = level_text(X[c]).fillna(self.missing_label).nunique()
            big = c in forced or n_levels > self.high_card_threshold
            (self.hc_cols_ if big else self.ohe_cols_).append(c)

        self.ct_ = self._build()
        Xt = self.ct_.fit_transform(X, y)
        self.feature_names_ = list(self.ct_.get_feature_names_out())
        self.feature_origin_ = self._origins()
        return Xt

    def _build(self):
        scalers = {"zscore": StandardScaler(), "minmax": MinMaxScaler(), None: "passthrough"}
        if self.scaling not in scalers:
            raise ValueError("scaling must be 'zscore', 'minmax' or None")
        if self.impute not in ("median", None):
            raise ValueError("impute must be 'median' or None")
        imputer = (SimpleImputer(strategy="median", add_indicator=self.add_missing_indicator)
                   if self.impute == "median" else "passthrough")
        clean = lambda: CategoryCleaner(self.rare_min_frac, self.missing_label, self.rare_label)
        num = Pipeline([("clip", Clipper(self.clip_quantiles)),
                        ("impute", imputer),
                        ("scale", scalers[self.scaling])])
        ohe = Pipeline([("clean", clean()),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                 feature_name_combiner=ohe_feature_name))])
        hc = Pipeline([("clean", clean()),
                       ("encode", HighCardEncoder(self.high_card_method, self.ratio_smoothing,
                                                  self.woe_adjustment, self.oof_folds, self.random_state))])
        ordinal = OrdinalRank({c: list(self.columns["ordinal"][c]) for c in self.ord_cols_})
        blocks = [("num", num, self.num_cols_), ("ohe", ohe, self.ohe_cols_),
                  ("hc", hc, self.hc_cols_), ("ord", ordinal, self.ord_cols_)]
        return ColumnTransformer([b for b in blocks if b[2]], remainder="drop",
                                 verbose_feature_names_out=False).set_output(transform="pandas")

    def _origins(self):
        # output feature -> original variable (for grouped permutation importance)
        origin = {}
        fitted = self.ct_.named_transformers_
        if self.num_cols_:
            for f in fitted["num"].get_feature_names_out():
                base = f.removeprefix("missingindicator_")
                origin[f] = self.date_origin_.get(base, base)
        if self.ohe_cols_:
            enc = fitted["ohe"].named_steps["onehot"]
            for c, cats in zip(self.ohe_cols_, enc.categories_):
                origin.update({ohe_feature_name(c, cat): c for cat in cats})
        if self.hc_cols_:
            enc = fitted["hc"].named_steps["encode"]
            origin.update({enc._name(c, k): c for c in self.hc_cols_ for k in enc._keys()})
        origin.update({c: c for c in self.ord_cols_})
        return {f: origin[f] for f in self.feature_names_}

    def transform(self, X):
        check_is_fitted(self, "ct_")
        X, _ = date_parts(X, self._list("datetime"))
        return self.ct_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)

    def summary(self):
        return pd.Series({
            "dropped (too many missing)": len(self.dropped_missing_),
            "numeric (incl. date parts)": len(self.num_cols_),
            "one-hot variables": len(self.ohe_cols_),
            "high-cardinality variables": len(self.hc_cols_),
            "ordinal variables": len(self.ord_cols_),
            "output features": len(self.feature_names_),
        })


# =========================================================================================================
# 2. Metrics and decision rules (ranks 0..7)
# =========================================================================================================
def one_notch_accuracy(y_true, y_pred):
    """Official metric: correct if |true - predicted| <= 1."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1))


def exact_accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def rank_mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


# Decision rules: probabilities (n x 8, columns = ranks 0..7) -> predicted rank
def _check_proba(proba):
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] != N_CLASSES:
        raise ValueError(f"expected probabilities for all {N_CLASSES} classes, got shape {proba.shape}")
    return proba


def argmax_rule(proba):
    return _check_proba(proba).argmax(axis=1)


def window_rule(proba):
    # class k maximising p(k-1) + p(k) + p(k+1): Bayes-optimal for 1-notch accuracy.
    # Side effect: A+ and G are (almost) never predicted - their window is covered by A / F.
    p = np.pad(_check_proba(proba), ((0, 0), (1, 1)))
    return (p[:, :-2] + p[:, 1:-1] + p[:, 2:]).argmax(axis=1)


DECISION_RULES = {"window": window_rule, "argmax": argmax_rule}
METRICS = {"one_notch": one_notch_accuracy, "exact": exact_accuracy, "mae": rank_mae}
METRIC_NAMES = [f"{m}_{r}" for r in DECISION_RULES for m in METRICS]
PRIMARY = "one_notch_window"   # used to choose models / settings


def full_proba(estimator, X):
    """predict_proba with one column per rank 0..7, also when a training fold missed a rare class
    (that class then gets probability 0). Small subsamples can miss e.g. A+ in a fold."""
    p = estimator.predict_proba(X)
    full = np.zeros((p.shape[0], N_CLASSES))
    full[:, np.asarray(estimator.classes_, dtype=int)] = p
    return full


def predict_rank(estimator, X, rule="window"):
    """Predicted rank 0..7 with a decision rule ("window" or "argmax")."""
    return DECISION_RULES[rule](full_proba(estimator, X))


def scores_from_proba(y, proba):
    """Every metric x decision rule, e.g. {"one_notch_window": ..., ..., "mae_argmax": ...}.
    MAE is a positive number (lower = better)."""
    return {f"{m}_{r}": mf(y, rf(proba)) for r, rf in DECISION_RULES.items() for m, mf in METRICS.items()}


def cv_scorer(estimator, X, y):
    """One scorer for every metric x rule: predict_proba once per fold (cross_validate accepts a
    callable that returns a dict)."""
    return scores_from_proba(y, full_proba(estimator, X))


def one_notch_window_score(estimator, X, y):
    """1-notch accuracy with the window rule (scorer for permutation importance)."""
    return one_notch_accuracy(y, predict_rank(estimator, X, "window"))


# =========================================================================================================
# 3. Model wrappers
# =========================================================================================================
class RankRegressor(ClassifierMixin, BaseEstimator):
    """Regression on the rank, used as a classifier so the same scorers and decision rules apply.
    The regressor predicts a continuous rank r (clipped to 0..7); predict_proba spreads it over the
    8 classes, p(k) proportional to exp(-(k - r)^2 / (2 sigma^2)). argmax = r rounded to the nearest class."""
    def __init__(self, regressor=None, sigma=1.0):
        self.regressor = regressor
        self.sigma = sigma

    def fit(self, X, y):
        self.regressor_ = clone(self.regressor).fit(X, np.asarray(y, dtype=float))
        self.classes_ = np.arange(N_CLASSES)
        return self

    def predict_rank(self, X):
        return np.clip(self.regressor_.predict(X), 0, N_CLASSES - 1)

    def predict_proba(self, X):
        r = self.predict_rank(X)[:, None]
        logits = -((self.classes_[None, :] - r) ** 2) / (2 * self.sigma ** 2)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def expected_rank(estimator, X):
    """Expected rank sum_k k * p(k) (0 = A+ ... 7 = G): the continuous output explained by the XAI."""
    return full_proba(estimator, X) @ np.arange(N_CLASSES)


class ExpectedRankModel(RegressorMixin, BaseEstimator):
    """A fitted pipeline seen as a regressor of the expected rank (for PartialDependenceDisplay)."""
    def __init__(self, pipe=None):
        self.pipe = pipe

    def fit(self, X=None, y=None):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return expected_rank(self.pipe, X)
