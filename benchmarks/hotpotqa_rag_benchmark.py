"""Public HotpotQA Multi-Hop RAG Compression Benchmark on Live Planck 2.

Downloads real HotpotQA (distractor, validation) multi-hop questions from
HuggingFace's public datasets API, pools real Wikipedia paragraphs into a shared
Vector DB corpus, retrieves top-80 candidates per question, and compares k=5
context selection across:
1. Naive Vector top_k (k=5)
2. Greedy MMR (k=5, lambda=0.5)
3. sklearn-ojanvu QuantumContextSelector (k=5) on live Planck 2 optical QUBO
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from sklearn_ojanvu import QuantumContextSelector


def fetch_hotpotqa_rows(limit: int = 50) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=hotpotqa%2Fhotpot_qa&config=distractor&split=validation&offset=0&limit={limit}"
    )
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [r["row"] for r in data["rows"]]


def greedy_mmr(q_sim: np.ndarray, sim_mat: np.ndarray, k: int, lam: float = 0.5) -> list[int]:
    selected: list[int] = []
    remaining = list(range(len(q_sim)))
    for _ in range(min(k, len(q_sim))):
        if not selected:
            best = max(remaining, key=lambda idx: float(q_sim[idx]))
        else:
            best = max(
                remaining,
                key=lambda idx: lam * float(q_sim[idx]) - (1.0 - lam) * float(np.max(sim_mat[idx, selected])),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


def main() -> None:
    if not os.environ.get("OJANVU_API_KEY"):
        raise SystemExit("Set OJANVU_API_KEY before running hotpotqa_rag_benchmark.py")

    rows = fetch_hotpotqa_rows(limit=80)
    # Build shared Vector DB corpus using realistic overlapping 2-sentence chunks (like RecursiveCharacterTextSplitter)
    corpus_texts: list[str] = []
    corpus_titles: list[str] = []
    seen_titles: set[str] = set()
    for row in rows:
        ctx = row["context"]
        for title, sentences in zip(ctx["title"], ctx["sentences"]):
            if title not in seen_titles:
                seen_titles.add(title)
                if len(sentences) <= 2:
                    corpus_titles.append(title)
                    corpus_texts.append(f"{title}: " + " ".join(sentences))
                else:
                    for s_idx in range(len(sentences) - 1):
                        corpus_titles.append(title)
                        corpus_texts.append(f"{title}: " + " ".join(sentences[s_idx : s_idx + 2]))

    vec = TfidfVectorizer(max_features=4096, stop_words="english")
    corpus_emb = normalize(vec.fit_transform(corpus_texts).toarray(), norm="l2")
    corpus_tokens = [max(1, len(t.split())) for t in corpus_texts]

    n_questions = 50
    top_n_retrieve = 60
    k_select = 5
    selector = QuantumContextSelector(k=k_select, alpha=1.5, beta=0.25, shots=100)

    metrics = {
        "naive_topk": {"both_hops": 0, "hop_hits": 0, "total_hops": 0, "answer_in_ctx": 0, "tokens": 0},
        "greedy_mmr": {"both_hops": 0, "hop_hits": 0, "total_hops": 0, "answer_in_ctx": 0, "tokens": 0},
        "planck2_qubo": {"both_hops": 0, "hop_hits": 0, "total_hops": 0, "answer_in_ctx": 0, "tokens": 0},
    }
    full_retrieved_tokens = 0
    receipts: list[str] = []
    t_start = time.perf_counter()

    for idx, row in enumerate(rows[:n_questions]):
        q_text = row["question"]
        gold_titles = set(row["supporting_facts"]["title"])
        q_emb = normalize(vec.transform([q_text]).toarray(), norm="l2")[0]

        sims = corpus_emb @ q_emb
        cand_idx = np.argsort(-sims)[:top_n_retrieve]
        cand_emb = corpus_emb[cand_idx]
        cand_titles = [corpus_titles[i] for i in cand_idx]
        cand_tokens = [corpus_tokens[i] for i in cand_idx]
        full_retrieved_tokens += sum(cand_tokens)

        q_sim_cand = cand_emb @ q_emb
        sim_mat_cand = cand_emb @ cand_emb.T

        # 1. Naive top_k
        naive_sel = list(range(k_select))
        # 2. Greedy MMR (tuned lam=0.85)
        mmr_sel = greedy_mmr(q_sim_cand, sim_mat_cand, k=k_select, lam=0.85)
        # 3. Live Planck 2 QuantumContextSelector
        q_sel = selector.select_indices(q_emb, cand_emb, token_counts=cand_tokens)
        if getattr(selector, "receipt_url_", None):
            receipts.append(selector.receipt_url_)

        gold_answer = str(row.get("answer") or "").strip().lower()
        for key, sel in [("naive_topk", naive_sel), ("greedy_mmr", mmr_sel), ("planck2_qubo", q_sel)]:
            picked_titles = {cand_titles[i] for i in sel}
            picked_text = " ".join(corpus_texts[cand_idx[i]] for i in sel).lower()
            hits = len(gold_titles & picked_titles)
            metrics[key]["hop_hits"] += hits
            metrics[key]["total_hops"] += len(gold_titles)
            if hits == len(gold_titles):
                metrics[key]["both_hops"] += 1
            if gold_answer and gold_answer not in ("yes", "no") and gold_answer in picked_text:
                metrics[key]["answer_in_ctx"] += 1
            elif gold_answer in ("yes", "no") and hits == len(gold_titles):
                metrics[key]["answer_in_ctx"] += 1
            metrics[key]["tokens"] += sum(cand_tokens[i] for i in sel)

        print(
            f"[Q {idx+1:2d}/{n_questions}] gold={len(gold_titles)} | "
            f"naive={len(gold_titles & {cand_titles[i] for i in naive_sel})} | "
            f"mmr={len(gold_titles & {cand_titles[i] for i in mmr_sel})} | "
            f"planck2={len(gold_titles & {cand_titles[i] for i in q_sel})} | "
            f"job={getattr(selector, 'last_job_id_', '')}",
            flush=True,
        )

    dt = time.perf_counter() - t_start
    summary = {
        "dataset": "hotpotqa/hotpot_qa (distractor, validation)",
        "n_questions": n_questions,
        "corpus_paragraphs": len(corpus_texts),
        "retrieved_per_q": top_n_retrieve,
        "k_selected": k_select,
        "full_retrieved_tokens": full_retrieved_tokens,
        "wall_s": dt,
        "methods": {
            m: {
                "both_hops_exact_pct": round(100.0 * v["both_hops"] / n_questions, 2),
                "hop_recall_pct": round(100.0 * v["hop_hits"] / v["total_hops"], 2),
                "answer_in_context_pct": round(100.0 * v["answer_in_ctx"] / n_questions, 2),
                "tokens_used": v["tokens"],
                "token_savings_pct": round(100.0 * (1.0 - v["tokens"] / full_retrieved_tokens), 2),
            }
            for m, v in metrics.items()
        },
        "receipts": receipts,
    }
    out_path = Path("/Users/siddhuchelluru/Documents/Project-KerrQ/MyWork/Ojanvu/sklearn-ojanvu/benchmarks/hotpotqa_rag_results.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n=== HOTPOTQA SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
