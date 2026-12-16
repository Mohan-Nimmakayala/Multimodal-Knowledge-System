import re

from config import Config

# Broad instructional, grammatical, and umbrella domain words that should not
# qualify an unrelated passage on their own when more specific concepts exist.
_BROAD_OR_STOP_WORDS = frozenset(
    {
        "a", "about", "above", "after", "an", "and", "answer", "are", "as", "at", "be", "before",
        "being", "below", "between", "brief", "briefly", "by", "can", "class", "classes", "code",
        "compare", "comparison", "concept", "concepts", "could", "define", "definition",
        "describe", "detail", "details", "difference", "differences", "do", "does",
        "document", "documents", "during", "example", "examples", "explain", "feature",
        "features", "file", "files", "for", "from", "give", "having", "help", "how", "in",
        "interview", "into", "is", "it", "its", "java", "key", "know", "language",
        "list", "me", "mean", "meaning", "means", "method", "methods", "must", "notes",
        "object", "objects", "of", "on", "onto", "or", "over", "overview", "please", "point",
        "points", "programming", "python", "question", "questions", "rule",
        "rules", "short", "should", "simple", "software", "some", "summarize", "summary",
        "system", "tell", "that", "the", "these", "this", "those", "through", "to", "topic",
        "type", "types", "under", "understand", "use", "used", "using", "vs", "versus",
        "was", "way", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "within", "without", "work", "works", "would", "you", "your",
    }
)

# Lightweight terminology/synonym variants for common technical concepts.
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "generic": ("generics", "generic", "parameterized type", "parameterized types", "type parameter", "type parameters"),
    "generics": ("generics", "generic", "parameterized type", "parameterized types", "type parameter", "type parameters"),
    "interface": ("interface", "interfaces", "implements", "interface inheritance", "default method", "default methods"),
    "interfaces": ("interface", "interfaces", "implements", "interface inheritance", "default method", "default methods"),
    "abstract": ("abstract", "abstraction", "abstract class", "abstract classes", "abstract method"),
    "abstraction": ("abstract", "abstraction", "abstract class", "abstract classes"),
    "collection": ("collection", "collections", "list", "set", "map", "arraylist", "hashmap", "iterable"),
    "collections": ("collection", "collections", "list", "set", "map", "arraylist", "hashmap", "iterable"),
    "multithreading": ("multithreading", "thread", "threads", "runnable", "callable", "concurrency", "concurrent", "synchronized"),
    "thread": ("thread", "threads", "multithreading", "runnable", "concurrency"),
    "threads": ("thread", "threads", "multithreading", "runnable", "concurrency"),
    "embedding": ("embedding", "embeddings", "vector", "vectors", "semantic similarity"),
    "embeddings": ("embedding", "embeddings", "vector", "vectors", "semantic similarity"),
    "retrieval": ("retrieval", "retrieve", "search", "bm25", "dense", "hybrid"),
    "rag": ("rag", "retrieval-augmented", "retrieval augmented", "agentic rag", "graph rag"),
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]+")


def extract_focus_concepts(question: str) -> list[str]:
    """Extract meaningful technical/content query terms, excluding broad filler words."""
    raw_tokens = [t.lower().strip(".,?!:;()[]{}\"'") for t in _TOKEN_RE.findall(question or "")]
    raw_tokens = [t for t in raw_tokens if len(t) >= 2]
    focus = [t for t in raw_tokens if t not in _BROAD_OR_STOP_WORDS]
    if not focus:
        # Fall back to non-trivial tokens if the entire question used broad words (e.g., "What is Java?")
        focus = [t for t in raw_tokens if len(t) >= 3]
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in focus:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def _expand_concept_variants(concept: str) -> tuple[str, ...]:
    variants = [concept]
    if concept in _CONCEPT_SYNONYMS:
        variants.extend(_CONCEPT_SYNONYMS[concept])
    if concept.endswith("s") and len(concept) > 4:
        variants.append(concept[:-1])
    if concept.endswith("ing") and len(concept) > 5:
        variants.append(concept[:-3])
    return tuple(dict.fromkeys(variants))


def _count_concept_hits(text: str, focus_concepts: list[str]) -> int:
    if not focus_concepts or not text:
        return 0
    lowered = text.lower()
    hits = 0
    for concept in focus_concepts:
        variants = _expand_concept_variants(concept)
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", lowered)
            for v in variants
        ):
            hits += 1
    return hits


def assess_evidence_relevance(
    question: str,
    candidates: list[dict],
    min_dense_similarity: float | None = None,
    strong_semantic_threshold: float = 0.68,
) -> dict:
    """Filter retrieved candidates using semantic, lexical, concept, and reranker signals.

    Never relies on RRF rank/score alone as proof of relevance.
    """
    min_sim = Config.MIN_RELEVANCE_SCORE if min_dense_similarity is None else float(min_dense_similarity)
    focus_concepts = extract_focus_concepts(question)

    accepted: list[dict] = []
    diagnostics: list[dict] = []

    for chunk in candidates:
        content = str(chunk.get("content") or "")
        file_name = str(chunk.get("file_name") or "")
        section_path = str(chunk.get("section_path") or "")
        searchable = f"{file_name} {section_path} {content}"

        dense_sim = chunk.get("dense_similarity")
        if dense_sim is None:
            dense_sim = chunk.get("relevance_score")
        dense_val = float(dense_sim) if dense_sim is not None else 0.0

        bm25_raw = chunk.get("bm25_score")
        bm25_val = float(bm25_raw) if bm25_raw is not None else 0.0

        rrf_raw = chunk.get("rrf_score")
        rrf_val = float(rrf_raw) if rrf_raw is not None else 0.0

        rerank_raw = (
            chunk.get("reranker_score")
            if chunk.get("reranker_score") is not None
            else chunk.get("rerank_score")
        )
        rerank_val = float(rerank_raw) if rerank_raw is not None else None

        methods = set(chunk.get("retrieval_methods") or [])
        hits = _count_concept_hits(searchable, focus_concepts)
        coverage = (hits / len(focus_concepts)) if focus_concepts else 1.0

        reason = ""
        is_relevant = False

        min_hits = 2 if (len(focus_concepts) >= 4 and bm25_val < 0.30 and dense_val < 0.55) else 1
        has_concept_support = (hits >= min_hits) if focus_concepts else True

        if rerank_val is not None:
            if rerank_val >= 0.0 or (has_concept_support and (dense_val >= min_sim or bm25_val >= 0.35)) or dense_val >= strong_semantic_threshold:
                is_relevant = True
                reason = "reranker_and_concept_match" if has_concept_support else "reranker_score"
            else:
                reason = "rejected_low_reranker_score"
        elif focus_concepts:
            if has_concept_support and (dense_val >= min_sim or bm25_val >= 0.35 or "graph" in methods):
                is_relevant = True
                reason = "concept_and_retrieval_signal"
            elif dense_val >= strong_semantic_threshold:
                is_relevant = True
                reason = "strong_dense_semantic_match"
            else:
                reason = "rejected_missing_focus_concepts_and_weak_semantic_match"
        else:
            if dense_val >= min_sim or bm25_val >= 0.5 or "graph" in methods:
                is_relevant = True
                reason = "broad_query_retrieval_signal"
            else:
                reason = "rejected_below_threshold"

        diag = {
            "file_name": file_name,
            "page_number": chunk.get("page_number"),
            "dense_similarity": round(dense_val, 4),
            "bm25_score": round(bm25_val, 4),
            "rrf_score": round(rrf_val, 6),
            "rerank_score": round(rerank_val, 4) if rerank_val is not None else None,
            "concept_coverage": round(coverage, 3),
            "accepted": is_relevant,
            "reason": reason,
        }
        diagnostics.append(diag)

        if is_relevant:
            enriched = dict(chunk)
            enriched["concept_coverage"] = round(coverage, 3)
            enriched["relevance_decision_reason"] = reason
            accepted.append(enriched)

    return {
        "sufficient": len(accepted) > 0,
        "accepted_chunks": accepted,
        "accepted_count": len(accepted),
        "rejected_count": len(candidates) - len(accepted),
        "focus_concepts": focus_concepts,
        "diagnostics": diagnostics,
    }
