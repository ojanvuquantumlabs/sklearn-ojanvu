"""Unit and live Planck 2 hardware integration tests for sklearn-ojanvu."""

import os
from dataclasses import dataclass
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from sklearn_ojanvu import (
    OjanvuContextSelector,
    OjanvuFeatureSelector,
    OjanvuQuboClient,
    QuantumContextSelector,
    QuantumFeatureSelector,
)
from sklearn_ojanvu.client import OjanvuQuboResult
from sklearn_ojanvu.langchain import OjanvuDocumentCompressor, QuantumDocumentCompressor


def test_quantum_aliases_exported():
    assert QuantumFeatureSelector is OjanvuFeatureSelector
    assert QuantumContextSelector is OjanvuContextSelector
    assert QuantumDocumentCompressor is OjanvuDocumentCompressor


def _stub_qubo_solve(self, Q, shots=100, annealing_steps=60, name="test"):
    """Deterministic unit-test stub for HTTP transport when running offline CI."""
    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    diag = np.diag(Q)
    bits = np.zeros(n, dtype=int)
    bits[np.argsort(diag)[: max(1, min(10, n))]] = 1
    return OjanvuQuboResult(
        bits=bits,
        job_id="oj_job_ci_stub",
        receipt_url="https://cloud.ojanvu.com/verify?job=oj_job_ci_stub",
        elapsed_s=0.001,
        raw_selected_count=int(bits.sum()),
    )


def test_missing_api_key_guides_user(monkeypatch):
    monkeypatch.delenv("OJANVU_API_KEY", raising=False)
    client = OjanvuQuboClient(api_key=None)
    with pytest.raises(ValueError, match="https://cloud.ojanvu.com"):
        client.solve_qubo(np.zeros((4, 4)))


def test_sklearn_pipeline_and_gridsearch_ci(monkeypatch):
    monkeypatch.setattr(OjanvuQuboClient, "solve_qubo", _stub_qubo_solve)
    X, y = make_classification(
        n_samples=120, n_features=40, n_informative=8, n_redundant=16, random_state=42
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("select", OjanvuFeatureSelector(k=10)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(X, y)
    assert pipe.named_steps["select"].get_support().sum() == 10
    assert pipe.named_steps["select"].receipt_url_.startswith("https://cloud.ojanvu.com/verify?job=")

    gs = GridSearchCV(pipe, param_grid={"select__k": [8, 12]}, cv=2)
    gs.fit(X, y)
    assert gs.best_params_["select__k"] in (8, 12)


def test_regression_task_ci(monkeypatch):
    monkeypatch.setattr(OjanvuQuboClient, "solve_qubo", _stub_qubo_solve)
    X, y = make_regression(n_samples=100, n_features=30, n_informative=8, random_state=42)
    sel = OjanvuFeatureSelector(k=8, task="regression", relevance="f_score")
    X_out = sel.fit_transform(X, y)
    assert X_out.shape == (100, 8)
    model = Ridge().fit(X_out, y)
    assert model.score(X_out, y) > 0.4


def test_context_selector_and_token_budget_ci(monkeypatch):
    monkeypatch.setattr(OjanvuQuboClient, "solve_qubo", _stub_qubo_solve)
    rng = np.random.default_rng(7)
    q = rng.normal(size=32)
    E = rng.normal(size=(50, 32))
    chunks = [f"chunk_{i}" for i in range(50)]
    toks = [200] * 50

    sel = OjanvuContextSelector(k=10, max_tokens=1000)
    chosen = sel.select(q, E, chunks, token_counts=toks)
    assert 1 <= len(chosen) <= 5
    assert len(set(chosen)) == len(chosen)


def test_langchain_document_compressor_ci(monkeypatch):
    monkeypatch.setattr(OjanvuQuboClient, "solve_qubo", _stub_qubo_solve)

    @dataclass
    class FakeDoc:
        page_content: str

    class FakeEmbeddings:
        def embed_query(self, text: str):
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts):
            rng = np.random.default_rng(0)
            return rng.normal(size=(len(texts), 4)).tolist()

    docs = [FakeDoc(page_content=f"Document {i} with several words of context.") for i in range(25)]
    comp = OjanvuDocumentCompressor(embeddings=FakeEmbeddings(), k=5)
    out = comp.compress_documents(docs, query="test query")
    assert len(out) == 5


@pytest.mark.skipif(not os.environ.get("OJANVU_API_KEY"), reason="OJANVU_API_KEY not set")
def test_live_planck2_sklearn_and_rag():
    bc = load_breast_cancer()
    X_poly = PolynomialFeatures(degree=2, include_bias=False).fit_transform(bc.data)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("select", OjanvuFeatureSelector(k=20, relevance="f_score")),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    pipe.fit(X_poly[:450], bc.target[:450])
    acc = pipe.score(X_poly[450:], bc.target[450:])
    assert acc > 0.90
    assert pipe.named_steps["select"].receipt_url_.startswith("https://cloud.ojanvu.com/verify?job=")

    rng = np.random.default_rng(42)
    q = rng.normal(size=32)
    E = rng.normal(size=(80, 32))
    chunks = [f"doc_{i}" for i in range(80)]
    rag = OjanvuContextSelector(k=8)
    out = rag.select(q, E, chunks)
    assert len(out) == 8
    assert rag.receipt_url_.startswith("https://cloud.ojanvu.com/verify?job=")
