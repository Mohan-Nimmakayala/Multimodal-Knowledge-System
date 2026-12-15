import re
import threading
from typing import Any

from config import Config

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, int], Any] = {}

_CAMEL_OR_DOTTED_RE = re.compile(
    r"\b(?:[a-z]+(?:[A-Z][a-zA-Z0-9]*)+|[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]*)+|[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)+|[a-zA-Z]+_[a-zA-Z0-9_]+)\b"
)
_NUMERIC_ID_RE = re.compile(r"\b\d{2,6}\b")


def extract_technical_identifiers(query: str) -> list[str]:
    """Extract literal technical identifiers and multi-digit section numbers from a query."""
    if not query or not isinstance(query, str):
        return []
    found: list[str] = []
    for match in _CAMEL_OR_DOTTED_RE.findall(query):
        if match not in found:
            found.append(match)
    for num in _NUMERIC_ID_RE.findall(query):
        if num not in found:
            found.append(num)
    return found


def _contains_exact_identifier(content: str, identifiers: list[str]) -> bool:
    if not content or not identifiers:
        return False
    lowered = content.lower()
    return any(ident.lower() in lowered for ident in identifiers)


def get_cached_cross_encoder(
    model_id: str | None = None,
    max_length: int | None = None,
) -> Any:
    """Lazily load and cache a Sentence-Transformers CrossEncoder instance."""
    resolved_model = (model_id or Config.RERANKER_MODEL_ID).strip()
    resolved_max_len = int(max_length if max_length is not None else Config.RERANK_MAX_LENGTH)
    cache_key = (resolved_model, resolved_max_len)

    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(resolved_model, max_length=resolved_max_len)
        _MODEL_CACHE[cache_key] = model
        return model


class CrossEncoderReranker:
    """Second-stage local CrossEncoder reranker preserving all retrieval metadata."""

    def __init__(
        self,
        model_id: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        model_loader: Any = None,
    ) -> None:
        self.model_id = (model_id or Config.RERANKER_MODEL_ID).strip()
        self.batch_size = max(1, int(batch_size if batch_size is not None else Config.RERANK_BATCH_SIZE))
        self.max_length = max(32, int(max_length if max_length is not None else Config.RERANK_MAX_LENGTH))
        self._model_loader = model_loader or get_cached_cross_encoder

    def rerank(
        self,
        question: str,
        candidates: list[dict],
        top_k: int | None = None,
        protect_exact_identifiers: bool = True,
    ) -> dict:
        """Score and reorder retrieved candidates; fall back safely on model errors."""
        clean_question = question.strip() if isinstance(question, str) else ""
        final_k = max(1, int(top_k if top_k is not None else Config.RERANK_FINAL_TOP_K))

        if not candidates:
            return {
                "success": True,
                "reranked": False,
                "reranker_status": "skipped_empty",
                "model_id": self.model_id,
                "results": [],
                "candidate_count": 0,
                "error": None,
            }

        if not clean_question:
            fallback = [dict(c) for c in candidates[:final_k]]
            for idx, item in enumerate(fallback, start=1):
                item["pre_rerank_rank"] = item.get("final_rank") or idx
                item["reranker_score"] = None
                item["reranked_final_rank"] = None
                item["final_rank"] = idx
            return {
                "success": False,
                "reranked": False,
                "reranker_status": "fallback",
                "model_id": self.model_id,
                "results": fallback,
                "candidate_count": len(candidates),
                "error": "Question cannot be empty for reranking.",
            }

        try:
            model = self._model_loader(self.model_id, self.max_length)
            pairs = [(clean_question, str(item.get("content", ""))) for item in candidates]
            raw_scores = model.predict(pairs, batch_size=self.batch_size)
            scores = [float(s) for s in raw_scores]
            if len(scores) != len(candidates):
                raise ValueError(
                    f"CrossEncoder returned {len(scores)} scores for {len(candidates)} candidates."
                )
        except Exception as exc:
            fallback = []
            for idx, item in enumerate(candidates[:final_k], start=1):
                copy_item = dict(item)
                copy_item["pre_rerank_rank"] = copy_item.get("final_rank") or idx
                copy_item["reranker_score"] = None
                copy_item["reranked_final_rank"] = None
                copy_item["exact_identifier_match"] = False
                copy_item["exact_identifier_protected"] = False
                copy_item["final_rank"] = idx
                fallback.append(copy_item)
            return {
                "success": False,
                "reranked": False,
                "reranker_status": "fallback",
                "model_id": self.model_id,
                "results": fallback,
                "candidate_count": len(candidates),
                "error": str(exc),
            }

        identifiers = extract_technical_identifiers(clean_question) if protect_exact_identifiers else []
        enriched: list[dict] = []
        for idx, (item, score) in enumerate(zip(candidates, scores), start=1):
            copy_item = dict(item)
            copy_item["pre_rerank_rank"] = copy_item.get("final_rank") or idx
            copy_item["reranker_score"] = round(score, 6)
            copy_item["exact_identifier_match"] = _contains_exact_identifier(
                copy_item.get("content", ""), identifiers
            )
            copy_item["exact_identifier_protected"] = False
            enriched.append(copy_item)

        enriched.sort(
            key=lambda x: (
                -float(x["reranker_score"]),
                -float(x.get("rrf_score") if x.get("rrf_score") is not None else -1.0),
                -float(x.get("dense_similarity") if x.get("dense_similarity") is not None else -1.0),
                -float(x.get("bm25_score") if x.get("bm25_score") is not None else -1.0),
                str(x.get("chunk_id") or ""),
            )
        )

        top_results = enriched[:final_k]
        if protect_exact_identifiers and identifiers and len(enriched) > final_k:
            has_exact_in_top = any(item["exact_identifier_match"] for item in top_results)
            if not has_exact_in_top:
                exact_outside = [item for item in enriched[final_k:] if item["exact_identifier_match"]]
                if exact_outside:
                    promoted = exact_outside[0]
                    promoted["exact_identifier_protected"] = True
                    top_results = top_results[:-1] + [promoted]

        for rank, item in enumerate(top_results, start=1):
            item["reranked_final_rank"] = rank
            item["final_rank"] = rank

        return {
            "success": True,
            "reranked": True,
            "reranker_status": "applied",
            "model_id": self.model_id,
            "results": top_results,
            "candidate_count": len(candidates),
            "error": None,
        }


def rerank_candidates(
    question: str,
    candidates: list[dict],
    top_k: int | None = None,
    model_id: str | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> dict:
    """Convenience wrapper to rerank retrieval candidates."""
    active_reranker = reranker or CrossEncoderReranker(
        model_id=model_id,
        batch_size=batch_size,
        max_length=max_length,
    )
    return active_reranker.rerank(
        question=question,
        candidates=candidates,
        top_k=top_k,
    )
