"""
Drop-in LangChain document compressor (`BaseDocumentCompressor`-compatible)
powered by Ojanvu Planck 2's 512-variable all-to-all optical QUBO hardware.
"""

from typing import Any, Callable, Optional, Sequence

import numpy as np

from .client import DEFAULT_API_BASE
from .context_selector import OjanvuContextSelector

try:
    from langchain_core.documents.compressor import BaseDocumentCompressor as _BaseCompressor
except Exception:
    class _BaseCompressor:  # type: ignore[no-redef]
        """Lightweight duck-typed fallback when langchain-core is not installed."""


class OjanvuDocumentCompressor(_BaseCompressor):
    """
    1-line drop-in LangChain `BaseDocumentCompressor` for `ContextualCompressionRetriever`.
    Requires `OJANVU_API_KEY` (get a free key at https://cloud.ojanvu.com).
    """

    def __init__(
        self,
        embeddings: Any,
        k: int = 10,
        beta: Any = "auto",
        max_tokens: Optional[int] = None,
        token_counter: Optional[Callable[[str], int]] = None,
        shots: int = 100,
        annealing_steps: int = 80,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
    ):
        self.embeddings = embeddings
        self.token_counter = token_counter or (lambda text: max(1, len(text.split()) * 4 // 3))
        self.selector = OjanvuContextSelector(
            k=k,
            beta=beta,
            max_tokens=max_tokens,
            shots=shots,
            annealing_steps=annealing_steps,
            api_key=api_key,
            api_base=api_base,
            device_id=device_id,
        )

    @property
    def receipt_url_(self) -> str:
        return self.selector.receipt_url_

    @property
    def job_id_(self) -> str:
        return self.selector.job_id_

    def compress_documents(
        self,
        documents: Sequence[Any],
        query: str,
        callbacks: Optional[Any] = None,
    ) -> Sequence[Any]:
        """Compress retrieved LangChain `Document` objects live on Ojanvu Planck 2."""
        docs = list(documents)
        if not docs or len(docs) <= self.selector.k:
            return docs

        texts = [getattr(d, "page_content", str(d)) for d in docs]
        q_emb = np.asarray(self.embeddings.embed_query(query), dtype=float)
        d_embs = np.asarray(self.embeddings.embed_documents(texts), dtype=float)
        tok_counts = [int(self.token_counter(t)) for t in texts]

        return self.selector.select(
            query_embedding=q_emb,
            chunk_embeddings=d_embs,
            chunks=docs,
            token_counts=tok_counts,
        )


QuantumDocumentCompressor = OjanvuDocumentCompressor

