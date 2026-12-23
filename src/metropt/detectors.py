"""Unsupervised detectors. Every detector is fit on a training frame only and
returns a score where larger = more anomalous, plus a threshold taken from the
training scores (never from test data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

QUANTILE = 0.999          # threshold = this quantile of smoothed training scores
SMOOTH = "60min"          # rolling median window applied to scores
PCA_VAR = 0.90            # variance kept by the PCA model


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("timestamp", "n")]


def smooth(score: pd.Series) -> pd.Series:
    return score.rolling(SMOOTH).median()


class _Scaled:
    def __init__(self, quantile: float = QUANTILE, seed: int = 0) -> None:
        self.quantile, self.seed = quantile, seed

    def _fit_scale(self, X: pd.DataFrame) -> None:
        self.mu = X.mean()
        sd = X.std(ddof=0)
        self.sd = sd.where(sd > 1e-6, 1e-6)

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        return ((X - self.mu) / self.sd).to_numpy()


class Envelope(_Scaled):
    """Naive baseline: alarm when any feature leaves its training min..max range."""
    name = "envelope_baseline"

    def fit(self, X: pd.DataFrame) -> "Envelope":
        self._fit_scale(X)
        self.lo, self.hi = X.min(), X.max()
        self.threshold = 0.0
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        above = ((X - self.hi) / self.sd).clip(lower=0)
        below = ((self.lo - X) / self.sd).clip(lower=0)
        return smooth(pd.concat([above, below], axis=1).max(axis=1))


class PcaT2(_Scaled):
    """PCA on standardised features; score = max(T2/q_T2, SPE/q_SPE)."""
    name = "pca_t2_spe"

    def fit(self, X: pd.DataFrame) -> "PcaT2":
        self._fit_scale(X)
        z = self._z(X)
        self.pca = PCA(n_components=PCA_VAR, svd_solver="full").fit(z)
        t2, spe = self._parts(z)
        self.q_t2 = float(np.quantile(t2, self.quantile))
        self.q_spe = float(np.quantile(spe, self.quantile))
        self.threshold = float(np.nanquantile(self.score(X), self.quantile))
        return self

    def _parts(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.pca.transform(z)
        t2 = (s ** 2 / self.pca.explained_variance_).sum(axis=1)
        resid = z - self.pca.inverse_transform(s)
        return t2, (resid ** 2).sum(axis=1)

    def score(self, X: pd.DataFrame) -> pd.Series:
        t2, spe = self._parts(self._z(X))
        raw = np.maximum(t2 / self.q_t2, spe / self.q_spe)
        return smooth(pd.Series(raw, index=X.index))


class IForest(_Scaled):
    """Isolation forest on standardised features (fixed seed)."""
    name = "isolation_forest"

    def fit(self, X: pd.DataFrame) -> "IForest":
        self._fit_scale(X)
        self.m = IsolationForest(n_estimators=200, max_samples=256, random_state=self.seed).fit(self._z(X))
        self.threshold = float(np.nanquantile(self.score(X), self.quantile))
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        return smooth(pd.Series(-self.m.score_samples(self._z(X)), index=X.index))


class DomainRule:
    """Hand-written APU rule; thresholds come from training quantiles.

    air_duty     - compressor held under load: 1 h mean of DV_eletric above training q;
    pressure_lps - LPS active (pressure below 7 bar) for the whole 10-min bin;
    oil_temp     - 1 h max oil temperature above training q.
    Alarm when any part fires."""
    name = "domain_rule"

    def __init__(self, quantile: float = QUANTILE, seed: int = 0) -> None:
        self.quantile, self.seed = quantile, seed

    @staticmethod
    def _parts(X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "air_duty": X["DV_eletric_frac"].rolling(SMOOTH).mean(),
            "pressure_lps": X["LPS_frac"],
            "oil_temp": X["Oil_temperature_max"].rolling(SMOOTH).max(),
        })

    def fit(self, X: pd.DataFrame) -> "DomainRule":
        p = self._parts(X)
        self.q = {"air_duty": float(p["air_duty"].quantile(self.quantile)),
                  "pressure_lps": 1.0,
                  "oil_temp": float(p["oil_temp"].quantile(self.quantile))}
        self.threshold = 1.0
        return self

    def components(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ratio of each part to its limit; air/oil fire when > 1, LPS when >= 1."""
        p = self._parts(X)
        return pd.DataFrame({k: p[k] / self.q[k] for k in p.columns}).fillna(0.0)

    def score(self, X: pd.DataFrame) -> pd.Series:
        c = self.components(X)
        lps = np.where(c["pressure_lps"] >= 1.0, 2.0, 0.0)
        return pd.Series(np.maximum(np.maximum(c["air_duty"], c["oil_temp"]), lps), index=X.index)


DETECTORS = [Envelope, PcaT2, IForest, DomainRule]
