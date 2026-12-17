"""
Quantum-accelerated scikit-learn feature selector powered by Ojanvu Planck 2's
room-temperature 512-variable all-to-all optical QUBO hardware.
"""

import time
from typing import Any, Dict, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import (
    SelectKBest,
    SelectorMixin,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.utils.validation import check_is_fitted, validate_data

from .client import DEFAULT_API_BASE, OjanvuQuboClient


class OjanvuFeatureSelector(SelectorMixin, BaseEstimator):
    """
    1-line quantum drop-in replacement for `sklearn.feature_selection.SelectKBest`
    inside any `Pipeline`, `ColumnTransformer`, or `GridSearchCV`.

    Instead of scoring features independently (which picks correlated duplicates),
    `OjanvuFeatureSelector` solves the global Minimum-Redundancy Maximum-Relevance
    (mRMR) quadratic objective on Ojanvu Planck 2's 512-variable dense optical QUBO
    processor:

        min_x  -alpha * sum_i relevance(f_i, y) * x_i
               + (beta / (k - 1)) * sum_{i < j} |corr(f_i, f_j)| * x_i * x_j
               + lam * (sum_i x_i - k)^2

    Requires an Ojanvu Cloud API key (`export OJANVU_API_KEY="oj_live_..."` or
    `api_key="..."`). Get a free key at https://cloud.ojanvu.com.
    """

    def __init__(
        self,
        k: int = 20,
        beta: Union[float, str] = "auto",
        alpha: float = 1.0,
        task: str = "classification",
        relevance: str = "mutual_info",
        shots: int = 100,
        annealing_steps: int = 60,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
        random_state: int = 42,
    ):
        self.k = k
        self.beta = beta
        self.alpha = alpha
        self.task = task
        self.relevance = relevance
        self.shots = shots
        self.annealing_steps = annealing_steps
        self.api_key = api_key
        self.api_base = api_base
        self.device_id = device_id
        self.random_state = random_state

    def _compute_relevance(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.task == "regression":
            if self.relevance == "f_score":
                scores, _ = f_regression(X, y)
            else:
                scores = mutual_info_regression(X, y, random_state=self.random_state)
        else:
            if self.relevance == "f_score":
                scores, _ = f_classif(X, y)
            else:
                scores = mutual_info_classif(X, y, random_state=self.random_state)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        s_max = float(np.max(scores)) if len(scores) else 1.0
        return scores / s_max if s_max > 1e-12 else np.zeros_like(scores)

    def _resolve_beta(self, corr: np.ndarray) -> float:
        if isinstance(self.beta, (int, float)):
            return float(self.beta)
        iu = np.triu_indices(corr.shape[0], k=1)
        if len(iu[0]) == 0:
            return 0.8
        med_corr = float(np.median(corr[iu]))
        return float(np.clip(0.55 + 1.2 * med_corr, 0.6, 1.2))

    def fit(self, X, y):
        """Fit the global mRMR QUBO feature selector live on Ojanvu Planck 2."""
        t0 = time.perf_counter()
        X_arr, y_arr = validate_data(self, X, y, dtype=float)
        n_total = X_arr.shape[1]
        k_target = max(1, min(int(self.k), n_total))

        if k_target == n_total:
            self.support_mask_ = np.ones(n_total, dtype=bool)
            self.scores_ = np.ones(n_total, dtype=float)
            self.job_id_ = ""
            self.receipt_url_ = ""
            self.fit_time_s_ = time.perf_counter() - t0
            return self

        rel_full = self._compute_relevance(X_arr, y_arr)
        self.scores_ = rel_full

        if n_total > 512:
            cand_idx = np.argsort(rel_full)[::-1][:512]
            cand_idx.sort()
        else:
            cand_idx = np.arange(n_total)

        X_sub = X_arr[:, cand_idx]
        rel = rel_full[cand_idx]
        n = len(cand_idx)

        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(X_sub, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 0.0)

        beta_eff = self._resolve_beta(corr)
        self.beta_resolved_ = beta_eff
        beta_scaled = beta_eff / max(1, k_target - 1)
        lam = max(0.35, 0.45 * float(self.alpha))

        Q = np.zeros((n, n), dtype=float)
        for i in range(n):
            Q[i, i] = -float(self.alpha) * rel[i] + lam * (1.0 - 2.0 * k_target)
        iu, ju = np.triu_indices(n, k=1)
        Q[iu, ju] = beta_scaled * corr[iu, ju] + 2.0 * lam

        client = OjanvuQuboClient(
            api_key=self.api_key,
            api_base=self.api_base,
            device_id=self.device_id,
        )
        qres = client.solve_qubo(
            Q,
            shots=self.shots,
            annealing_steps=self.annealing_steps,
            name=f"sklearn-ojanvu-fs-{n}to{k_target}",
        )

        self.job_id_ = qres.job_id
        self.receipt_url_ = qres.receipt_url
        self.qpu_time_s_ = qres.elapsed_s
        self.raw_selected_count_ = qres.raw_selected_count

        selected = set(np.where(qres.bits == 1)[0].tolist())
        while len(selected) > k_target:
            worst = min(
                selected,
                key=lambda idx: float(self.alpha) * rel[idx]
                - beta_scaled * sum(corr[idx, j] for j in selected if j != idx),
            )
            selected.remove(worst)
        while len(selected) < k_target:
            rem = [i for i in range(n) if i not in selected]
            best = max(
                rem,
                key=lambda idx: float(self.alpha) * rel[idx]
                - beta_scaled * sum(corr[idx, j] for j in selected),
            )
            selected.add(best)

        mask = np.zeros(n_total, dtype=bool)
        mask[cand_idx[sorted(selected)]] = True
        self.support_mask_ = mask

        sel_sub = sorted(selected)
        if len(sel_sub) >= 2:
            C_sel = corr[np.ix_(sel_sub, sel_sub)]
            self.selected_redundancy_ = float(np.mean(C_sel[np.triu_indices(len(sel_sub), k=1)]))
        else:
            self.selected_redundancy_ = 0.0

        self.fit_time_s_ = time.perf_counter() - t0
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return self.support_mask_

    def compare(self, X, y, estimator=None, test_size: float = 0.25) -> Dict[str, Any]:
        """
        Side-by-side benchmark comparing All Features vs `SelectKBest` vs
        `OjanvuFeatureSelector` (live Planck 2) on your dataset.
        """
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.metrics import accuracy_score, r2_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        strat = y_arr if self.task == "classification" else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_arr, y_arr, test_size=test_size, random_state=self.random_state, stratify=strat
        )
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        def _make_est():
            if estimator is not None:
                from sklearn.base import clone
                return clone(estimator)
            if self.task == "regression":
                return Ridge()
            return LogisticRegression(max_iter=1000, random_state=self.random_state)

        def _score_fn(yt, yp):
            return float(r2_score(yt, yp)) if self.task == "regression" else float(accuracy_score(yt, yp))

        def _mean_red(Xs):
            if Xs.shape[1] < 2:
                return 0.0
            C = np.nan_to_num(np.abs(np.corrcoef(Xs, rowvar=False)), nan=0.0)
            return float(np.mean(C[np.triu_indices(C.shape[0], k=1)]))

        k_eff = min(int(self.k), X_tr_s.shape[1])
        score_func = f_regression if self.task == "regression" else f_classif
        kb = SelectKBest(score_func, k=k_eff).fit(X_tr_s, y_tr)
        self.fit(X_tr_s, y_tr)

        summary: Dict[str, Any] = {}
        for label, mask in [
            ("all_features", np.ones(X_tr_s.shape[1], dtype=bool)),
            ("sklearn_selectkbest", kb.get_support()),
            ("ojanvu_planck2", self.get_support()),
        ]:
            Xtr_m = np.ascontiguousarray(X_tr_s[:, mask])
            Xte_m = np.ascontiguousarray(X_te_s[:, mask])
            clf = _make_est()
            t0 = time.perf_counter()
            clf.fit(Xtr_m, y_tr)
            train_ms = (time.perf_counter() - t0) * 1000.0
            sc = _score_fn(y_te, clf.predict(Xte_m))
            summary[label] = {
                "n_features": int(np.sum(mask)),
                "ram_mb": round((Xtr_m.nbytes + Xte_m.nbytes) / (1024 * 1024), 3),
                "train_ms": round(train_ms, 2),
                "score": round(sc, 4),
                "mean_redundancy": round(_mean_red(Xtr_m), 4),
            }

        summary["receipt_url"] = self.receipt_url_
        summary["job_id"] = self.job_id_
        return summary


QuantumFeatureSelector = OjanvuFeatureSelector

