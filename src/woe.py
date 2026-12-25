"""Weight of Evidence (WOE) binning and Information Value (IV): the classic credit-scorecard toolkit.

WOE_bin = ln( share of goods in bin / share of bads in bin ). A logistic regression on WOE values
is the traditional, regulator-friendly scorecard: each feature's points are monotone in its bins.
IV = sum over bins of (share goods - share bads) * WOE; rule of thumb: < 0.02 useless,
0.02-0.1 weak, 0.1-0.3 medium, > 0.3 strong.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _bins(x, n_bins):
    x = pd.Series(x)
    if pd.api.types.is_numeric_dtype(x):
        q = np.unique(np.nanquantile(x.dropna(), np.linspace(0, 1, n_bins + 1))) if x.notna().any() else np.array([0, 1])
        edges = np.concatenate([[-np.inf], q[1:-1], [np.inf]]) if len(q) > 2 else np.array([-np.inf, np.inf])
        return edges
    return None


def _assign(x, edges):
    x = pd.Series(x)
    if edges is None:
        return x.astype(str).fillna("missing")
    b = pd.cut(x, edges, labels=False, include_lowest=True).astype("float")
    return b.fillna(-1).astype(int).astype(str)


def woe_table(x, y, n_bins=10, smoothing=0.5):
    edges = _bins(x, n_bins)
    b = _assign(x, edges)
    y = pd.Series(np.asarray(y), index=b.index)
    g = pd.DataFrame({"bin": b, "y": y}).groupby("bin")["y"].agg(["size", "sum"]).rename(columns={"size": "n", "sum": "bads"})
    g["goods"] = g["n"] - g["bads"]
    dist_g = (g["goods"] + smoothing) / (g["goods"].sum() + smoothing * len(g))
    dist_b = (g["bads"] + smoothing) / (g["bads"].sum() + smoothing * len(g))
    g["woe"] = np.log(dist_g / dist_b)
    g["iv"] = (dist_g - dist_b) * g["woe"]
    return g, edges


def information_value(df, cols, y, n_bins=10):
    rows = []
    for c in cols:
        g, _ = woe_table(df[c], y, n_bins)
        rows.append({"feature": c, "iv": g["iv"].sum(), "bins": len(g)})
    out = pd.DataFrame(rows).set_index("feature").sort_values("iv", ascending=False)
    out["strength"] = pd.cut(out["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                             labels=["useless", "weak", "medium", "strong", "suspicious (>0.5)"])
    return out


class WOEEncoder(BaseEstimator, TransformerMixin):
    """Replace every column by the WOE of its bin (numeric: quantile bins; categorical: levels)."""

    def __init__(self, n_bins=10, min_iv=0.0):
        self.n_bins = n_bins
        self.min_iv = min_iv

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.maps_, self.edges_, self.iv_ = {}, {}, {}
        for c in X.columns:
            g, edges = woe_table(X[c], y, self.n_bins)
            self.maps_[c], self.edges_[c], self.iv_[c] = g["woe"].to_dict(), edges, g["iv"].sum()
        self.columns_ = [c for c in X.columns if self.iv_[c] >= self.min_iv]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {c: _assign(X[c], self.edges_[c]).map(self.maps_[c]).fillna(0.0).astype(float).values for c in self.columns_}
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_)
