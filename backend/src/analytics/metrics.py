import math
import statistics
from typing import Any


def compute_retrieval_metrics_for_query(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit@k, Precision@k (fixed k denominator), Recall@k, MRR@k, and nDCG@k."""
    top = [str(cid) for cid in (retrieved_ids or [])[:k]]
    if not relevant_ids:
        # Negative / unsupported query: empty retrieval is ideal
        score = 1.0 if not top else 0.0
        return {
            "hit_at_k": score,
            "precision_at_k": score,
            "recall_at_k": score,
            "mrr_at_k": score,
            "ndcg_at_k": score,
        }

    rel_set = {str(cid) for cid in relevant_ids}
    hits_in_top = [cid for cid in top if cid in rel_set]
    hit = 1.0 if hits_in_top else 0.0
    precision = len(hits_in_top) / float(max(1, k))
    recall = len(set(hits_in_top)) / float(len(rel_set))

    mrr = 0.0
    for rank, cid in enumerate(top, start=1):
        if cid in rel_set:
            mrr = 1.0 / float(rank)
            break

    dcg = 0.0
    for rank, cid in enumerate(top, start=1):
        if cid in rel_set:
            dcg += 1.0 / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel_set), k) + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit_at_k": round(hit, 4),
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "mrr_at_k": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def aggregate_retrieval_metrics(per_query: list[dict[str, float]]) -> dict[str, Any]:
    """Average per-query retrieval metrics across a dataset."""
    if not per_query:
        return {
            "query_count": 0,
            "Hit@5": 0.0,
            "Precision@5": 0.0,
            "Recall@5": 0.0,
            "MRR@5": 0.0,
            "nDCG@5": 0.0,
        }
    n = float(len(per_query))
    return {
        "query_count": len(per_query),
        "Hit@5": round(sum(q["hit_at_k"] for q in per_query) / n, 4),
        "Precision@5": round(sum(q["precision_at_k"] for q in per_query) / n, 4),
        "Recall@5": round(sum(q["recall_at_k"] for q in per_query) / n, 4),
        "MRR@5": round(sum(q["mrr_at_k"] for q in per_query) / n, 4),
        "nDCG@5": round(sum(q["ndcg_at_k"] for q in per_query) / n, 4),
    }


def compute_latency_stats(values_ms: list[float]) -> dict[str, Any]:
    """Compute sample count, avg, median, p90, p95, and max latency in ms."""
    clean = sorted(float(v) for v in (values_ms or []) if v is not None and float(v) >= 0.0)
    n = len(clean)
    if n == 0:
        return {"count": 0, "avg_ms": 0.0, "median_ms": 0.0, "p90_ms": None, "p95_ms": None, "max_ms": 0.0}

    def _pct(p: float) -> float | None:
        if n < 2:
            return None
        idx = min(n - 1, max(0, int(math.ceil((p / 100.0) * n)) - 1))
        return round(clean[idx], 2)

    return {
        "count": n,
        "avg_ms": round(sum(clean) / n, 2),
        "median_ms": round(statistics.median(clean), 2),
        "p90_ms": _pct(90.0),
        "p95_ms": _pct(95.0),
        "max_ms": round(clean[-1], 2),
    }
