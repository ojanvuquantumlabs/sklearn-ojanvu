"""
Quantum-accelerated RAG / LLM Context & Token-Cost Optimizer powered by
Ojanvu Planck 2's room-temperature 512-variable all-to-all optical QUBO hardware.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .client import DEFAULT_API_BASE, OjanvuQuboClient


class OjanvuContextSelector:
    """
    Global QUBO Maximal Marginal Relevance (MMR) selector for RAG / LLM pipelines.

    Replaces greedy `top_k` or greedy MMR retrieval by jointly optimizing query
    relevance, pairwise semantic diversity, and optional token-budget efficiency
    across up to 512 retrieved candidate chunks simultaneously on Ojanvu Planck 2.

    Requires an Ojanvu Cloud API key (`export OJANVU_API_KEY="oj_live_..."` or
    `api_key="..."`). Get a free key at https://cloud.ojanvu.com.
    """

    def __init__(
        self,
        k: int = 10,
        beta: Union[float, str] = "auto",
        alpha: float = 1.0,
        max_tokens: Optional[int] = None,
        token_weight: float = 0.15,
        shots: int = 100,
        annealing_steps: int = 80,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
    ):
        self.k = k
        self.beta = beta
        self.alpha = alpha
        self.max_tokens = max_tokens
        self.token_weight = token_weight
        self.shots = shots
        self.annealing_steps = annealing_steps
        self.api_key = api_key
        self.api_base = api_base
        self.device_id = device_id
        self.job_id_: str = ""
        self.receipt_url_: str = ""
        self.qpu_time_s_: float = 0.0
        self.raw_selected_count_: int = 0

    @staticmethod
    def _normalize_rows(M: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return M / norms

    def select_indices(
        self,
        query_embedding: Sequence[float],
        chunk_embeddings: np.ndarray,
        token_counts: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Return the globally optimal list of selected chunk indices from Planck 2."""
        E = np.asarray(chunk_embeddings, dtype=float)
        if E.ndim != 2 or E.shape[0] == 0:
            return []
        q = np.asarray(query_embedding, dtype=float).reshape(1, -1)
        n_total = E.shape[0]
        k_target = max(1, min(int(self.k), n_total))

        E_norm = self._normalize_rows(E)
        q_norm = self._normalize_rows(q)[0]
        rel_full = np.clip(E_norm @ q_norm, 0.0, 1.0)

        if n_total > 512:
            cand_idx = np.argsort(rel_full)[::-1][:512]
            cand_idx.sort()
        else:
            cand_idx = np.arange(n_total)

        E_sub = E_norm[cand_idx]
        rel = rel_full[cand_idx]
        rel_min, rel_max = float(np.min(rel)), float(np.max(rel))
        if rel_max > rel_min + 1e-12:
            rel = (rel - rel_min) / (rel_max - rel_min)
        n = len(cand_idx)

        sim_mat = np.clip(E_sub @ E_sub.T, 0.0, 1.0)
        np.fill_diagonal(sim_mat, 0.0)

        tok_arr = None
        if token_counts is not None:
            tok_full = np.asarray(token_counts, dtype=float)
            tok_arr = tok_full[cand_idx]

        beta_eff = 0.9 if self.beta == "auto" else float(self.beta)
        lam_card = max(0.55, 0.75 * float(self.alpha))

        tok_pen = np.zeros(n, dtype=float)
        if self.max_tokens is not None and tok_arr is not None and np.max(tok_arr) > 0:
            tok_pen = float(self.token_weight) * (tok_arr / float(np.max(tok_arr)))

        Q = np.zeros((n, n), dtype=float)
        for i in range(n):
            Q[i, i] = -float(self.alpha) * rel[i] + tok_pen[i] + lam_card * (1.0 - 2.0 * k_target)
        iu, ju = np.triu_indices(n, k=1)
        Q[iu, ju] = beta_eff * sim_mat[iu, ju] + 2.0 * lam_card

        client = OjanvuQuboClient(
            api_key=self.api_key,
            api_base=self.api_base,
            device_id=self.device_id,
        )
        qres = client.solve_qubo(
            Q,
            shots=self.shots,
            annealing_steps=self.annealing_steps,
            name=f"sklearn-ojanvu-rag-{n}to{k_target}",
        )

        self.job_id_ = qres.job_id
        self.receipt_url_ = qres.receipt_url
        self.qpu_time_s_ = qres.elapsed_s
        self.raw_selected_count_ = qres.raw_selected_count

        sel_set = set(np.where(qres.bits == 1)[0].tolist())
        while len(sel_set) > k_target:
            worst = min(
                sel_set,
                key=lambda i: float(self.alpha) * rel[i]
                - tok_pen[i]
                - beta_eff * sum(sim_mat[i, j] for j in sel_set if j != i),
            )
            sel_set.remove(worst)
        while len(sel_set) < k_target:
            rem = [i for i in range(n) if i not in sel_set]
            best = max(
                rem,
                key=lambda i: float(self.alpha) * rel[i]
                - tok_pen[i]
                - beta_eff * sum(sim_mat[i, j] for j in sel_set),
            )
            sel_set.add(best)

        ordered = sorted(sel_set, key=lambda i: float(rel[i]), reverse=True)
        if self.max_tokens is not None and tok_arr is not None:
            kept: List[int] = []
            used = 0.0
            for i in ordered:
                if used + tok_arr[i] <= self.max_tokens or not kept:
                    kept.append(i)
                    used += tok_arr[i]
            ordered = kept

        return [int(cand_idx[i]) for i in ordered]

    def select(
        self,
        query_embedding: Sequence[float],
        chunk_embeddings: np.ndarray,
        chunks: Sequence[Any],
        token_counts: Optional[Sequence[int]] = None,
    ) -> List[Any]:
        """Select and return the optimal diverse subset of `chunks` via Planck 2."""
        indices = self.select_indices(
            query_embedding=query_embedding,
            chunk_embeddings=chunk_embeddings,
            token_counts=token_counts,
        )
        return [chunks[i] for i in indices]

    def compare(
        self,
        query_embedding: Sequence[float],
        chunk_embeddings: np.ndarray,
        token_counts: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Compare All Chunks vs Naive `top_k` vs Greedy MMR vs Planck 2 Global QUBO."""
        E = self._normalize_rows(np.asarray(chunk_embeddings, dtype=float))
        q = self._normalize_rows(np.asarray(query_embedding, dtype=float).reshape(1, -1))[0]
        rel = np.clip(E @ q, 0.0, 1.0)
        sim_mat = np.clip(E @ E.T, 0.0, 1.0)
        np.fill_diagonal(sim_mat, 0.0)
        n = E.shape[0]
        k = max(1, min(int(self.k), n))
        toks = np.asarray(token_counts, dtype=int) if token_counts is not None else np.full(n, 180, dtype=int)
        total_toks = int(np.sum(toks))

        topk_idx = np.argsort(rel)[::-1][:k].tolist()
        mmr_idx = [int(np.argmax(rel))]
        while len(mmr_idx) < k:
            best_i = max(
                (i for i in range(n) if i not in mmr_idx),
                key=lambda i: 0.5 * rel[i] - 0.5 * max(sim_mat[i, j] for j in mmr_idx),
            )
            mmr_idx.append(best_i)

        p2_idx = self.select_indices(query_embedding, chunk_embeddings, token_counts=token_counts)

        def _stats(idxs: List[int]) -> Dict[str, Any]:
            t_used = int(np.sum(toks[idxs]))
            sub = sim_mat[np.ix_(idxs, idxs)]
            ui = np.triu_indices(len(idxs), k=1)
            red = float(np.mean(sub[ui])) if len(ui[0]) else 0.0
            return {
                "n_chunks": len(idxs),
                "tokens": t_used,
                "token_savings_pct": round((1.0 - t_used / max(1, total_toks)) * 100.0, 1),
                "mean_redundancy": round(red, 4),
                "mean_relevance": round(float(np.mean(rel[idxs])), 4),
            }

        return {
            "all_chunks": _stats(list(range(n))),
            "naive_top_k": _stats(topk_idx),
            "greedy_mmr": _stats(mmr_idx),
            "ojanvu_planck2": _stats(p2_idx),
            "job_id": self.job_id_,
            "receipt_url": self.receipt_url_,
        }


QuantumContextSelector = OjanvuContextSelector

