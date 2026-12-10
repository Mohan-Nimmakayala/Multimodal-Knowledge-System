from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.retriever import retrieve_relevant_chunks


def answer_question(
    question: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    answer_generator: AnswerGenerator | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
) -> dict:
    """End-to-end single-turn question workflow: validate, retrieve, cite, and answer/fallback."""
    retrieval = retrieve_relevant_chunks(
        question=question,
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=top_k,
        min_relevance_score=min_relevance_score,
    )

    if not retrieval["success"]:
        return {
            "success": False,
            "question": retrieval["question"],
            "answer": "",
            "answer_mode": "insufficient_evidence",
            "evidence_sufficient": False,
            "retrieved_chunks": [],
            "citations": [],
            "warnings": retrieval.get("warnings", []),
            "error": retrieval["error"],
        }

    generator = answer_generator or AnswerGenerator()
    return generator.generate_answer(
        question=retrieval["question"],
        retrieved_chunks=retrieval["results"],
        warnings=retrieval.get("warnings", []),
    )
