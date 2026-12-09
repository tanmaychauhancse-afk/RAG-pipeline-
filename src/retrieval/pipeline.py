import time
import numpy as np
from src.config import (
    RETRIEVAL_TOP, RETRIEVAL_TOP_FINAL,
    RETRIEVAL_TOP_THRESHOLD, RETRIEVAL_MEDIAN_THRESHOLD
)

def handle_rerank_and_validation(
    query: str,
    table,
    e5_model,
    reranker_model,
    top_k: int = RETRIEVAL_TOP,
    final_top_k: int = RETRIEVAL_TOP_FINAL,
    top_threshold: float = RETRIEVAL_TOP_THRESHOLD,
    median_threshold: float = RETRIEVAL_MEDIAN_THRESHOLD
):
    query_vector = e5_model.encode(f"query: {query}", normalize_embeddings=True)
    summary_triggers = ["summarize", "summary", "overview", "what is this document about", "main points"]

    if any(trigger in query.lower() for trigger in summary_triggers):
        all_chunks = table.search().limit(20).to_list()
        summary_chunks = all_chunks if len(all_chunks) <= 8 else all_chunks[:5] + all_chunks[-3:]
        for c in summary_chunks:
            c["rerank_score"] = 1.0
        return summary_chunks, True, 1.0, 1.0

    candidates = table.search(query_type="hybrid").vector(query_vector).text(query).limit(top_k).to_list()
    if not candidates:
        return [], False, 0.0, 0.0

    t_encoder_start = time.perf_counter()
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker_model.predict(pairs)
    print(f"encoder run-time: {time.perf_counter() - t_encoder_start:.4f}s")

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    reranked_candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    top_candidates = reranked_candidates[:final_top_k]
    top_scores = [c["rerank_score"] for c in top_candidates]

    top_score = float(top_scores[0])
    median_score = float(np.median(top_scores))
    is_valid = top_score >= top_threshold or median_score >= median_threshold

    return top_candidates, is_valid, top_score, median_score