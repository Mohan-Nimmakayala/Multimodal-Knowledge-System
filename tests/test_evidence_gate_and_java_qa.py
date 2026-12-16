from __future__ import annotations

from unittest.mock import MagicMock

import requests

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.evidence_gate import assess_evidence_relevance, extract_focus_concepts
from src.services.library_service import upload_and_index_file
from src.services.question_service import answer_question

DUMMY_KEY = "test-placeholder-key-not-real"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

NEGATIVE_JAVA_CORPUS = (
    "java_basics.txt",
    b"Type conversion in Java converts values between compatible primitive types such as int and double.\n\n"
    b"Wrapper classes such as Integer and Double wrap primitive values in objects.\n\n"
    b"The Java Collections framework provides List, Set, and Map interfaces for storing objects.\n\n"
    b"The instanceof operator tests whether an object is an instance of a specific class or interface.\n",
)

POSITIVE_JAVA_CORPUS = (
    "java_interview_notes.txt",
    b"Java Generics enable parameterized types so generic classes and generic methods operate safely on specified types.\n"
    b"Using type parameters like <T> provides compile-time type safety and eliminates manual casts.\n\n"
    b"A Java interface defines a contract of abstract methods, default methods, static methods, and private helper methods.\n"
    b"A class uses implements to implement an interface, while an interface uses extends for interface inheritance.\n\n"
    b"An abstract class can declare abstract methods and concrete methods and can maintain instance state.\n\n"
    b"The Java Collections framework includes ArrayList, HashSet, and HashMap for dynamic data structures.\n\n"
    b"Java multithreading allows concurrent execution using Thread, Runnable, and synchronized blocks.\n",
)


def test_evidence_gate_rejects_unrelated_java_passages_and_weak_rrf():
    unrelated_candidates = [
        {
            "chunk_id": "c1",
            "file_name": "java_notes.pdf",
            "page_number": 12,
            "content": "Type conversion in Java converts int to double automatically.",
            "dense_similarity": 0.24,
            "bm25_score": 0.8,
            "rrf_score": 0.032,
            "retrieval_methods": ["dense", "bm25"],
        },
        {
            "chunk_id": "c2",
            "file_name": "java_notes.pdf",
            "page_number": 15,
            "content": "Wrapper classes like Integer wrap primitives into objects.",
            "dense_similarity": 0.22,
            "bm25_score": 0.4,
            "rrf_score": 0.031,
            "retrieval_methods": ["dense", "bm25"],
        },
        {
            "chunk_id": "c3",
            "file_name": "java_notes.pdf",
            "page_number": 21,
            "content": "The instanceof operator checks runtime object types.",
            "dense_similarity": 0.21,
            "bm25_score": 0.3,
            "rrf_score": 0.030,
            "retrieval_methods": ["dense"],
        },
    ]

    assert extract_focus_concepts("Explain briefly about generics in Java.") == ["generics"]
    gate = assess_evidence_relevance("Explain briefly about generics in Java.", unrelated_candidates)
    assert gate["sufficient"] is False
    assert gate["accepted_count"] == 0
    assert gate["rejected_count"] == 3
    assert all(d["accepted"] is False for d in gate["diagnostics"])


def test_evidence_gate_accepts_terminology_variations():
    synonym_candidate = [
        {
            "chunk_id": "g1",
            "file_name": "java_generics.txt",
            "page_number": None,
            "content": "Parameterized types and type parameters <T> ensure compile-time type safety.",
            "dense_similarity": 0.34,
            "bm25_score": 1.2,
            "rrf_score": 0.031,
            "retrieval_methods": ["dense", "bm25"],
        }
    ]
    gate = assess_evidence_relevance("Explain briefly about generics in Java.", synonym_candidate)
    assert gate["sufficient"] is True
    assert gate["accepted_count"] == 1
    assert gate["diagnostics"][0]["concept_coverage"] == 1.0


def test_generics_negative_vs_positive_corpus_e2e(monkeypatch, tmp_path):
    embedder = EmbeddingService()
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "QUERY_REFINEMENT_ENABLED", False)
    monkeypatch.setattr(Config, "ANALYTICS_ENABLED", False)
    monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
    monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

    # 1. Negative corpus (Type conversion, Wrapper classes, Collections, instanceof — NO generics)
    neg_dir = tmp_path / "neg"
    neg_store = VectorStore(persist_dir=neg_dir / "vs", collection_name="neg_java")
    up_neg = upload_and_index_file(
        NEGATIVE_JAVA_CORPUS[0],
        NEGATIVE_JAVA_CORPUS[1],
        embedding_service=embedder,
        vector_store=neg_store,
        upload_dir=neg_dir / "uploads",
        manifest_path=neg_dir / "manifest.json",
        visual_analysis_dir=neg_dir / "va",
        lexical_index_dir=neg_dir / "lex",
        workspace_manifest_path=neg_dir / "ws.json",
    )
    assert up_neg["success"] is True

    gemini_calls = 0

    def fake_post(url, headers=None, json=None, timeout=None):
        nonlocal gemini_calls
        gemini_calls += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Java Generics enable parameterized types and generic methods for compile-time type safety [C1]."
                        )
                    }
                }
            ]
        }
        return resp

    monkeypatch.setattr(requests, "post", fake_post)

    neg_res = answer_question(
        question="Explain briefly about generics in Java.",
        embedding_service=embedder,
        vector_store=neg_store,
        answer_generator=AnswerGenerator(),
        retrieval_mode="hybrid",
        lexical_index_dir=neg_dir / "lex",
    )
    assert neg_res["answer_mode"] == "insufficient_evidence"
    assert neg_res["evidence_sufficient"] is False
    assert neg_res["citations"] == []
    assert gemini_calls == 0  # Irrelevant passages must not be sent to Gemini

    # 2. Positive corpus (contains actual Generics evidence)
    pos_dir = tmp_path / "pos"
    pos_store = VectorStore(persist_dir=pos_dir / "vs", collection_name="pos_java")
    up_pos = upload_and_index_file(
        POSITIVE_JAVA_CORPUS[0],
        POSITIVE_JAVA_CORPUS[1],
        embedding_service=embedder,
        vector_store=pos_store,
        upload_dir=pos_dir / "uploads",
        manifest_path=pos_dir / "manifest.json",
        visual_analysis_dir=pos_dir / "va",
        lexical_index_dir=pos_dir / "lex",
        workspace_manifest_path=pos_dir / "ws.json",
    )
    assert up_pos["success"] is True

    pos_res = answer_question(
        question="Explain briefly about generics in Java.",
        embedding_service=embedder,
        vector_store=pos_store,
        answer_generator=AnswerGenerator(),
        retrieval_mode="hybrid",
        lexical_index_dir=pos_dir / "lex",
    )
    assert pos_res["answer_mode"] == "llm_generated"
    assert pos_res["evidence_sufficient"] is True
    assert len(pos_res["citations"]) >= 1
    assert gemini_calls == 1


def test_java_interview_evaluation_benchmark(monkeypatch, tmp_path):
    embedder = EmbeddingService()
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "QUERY_REFINEMENT_ENABLED", False)
    monkeypatch.setattr(Config, "ANALYTICS_ENABLED", False)

    eval_dir = tmp_path / "eval"
    store = VectorStore(persist_dir=eval_dir / "vs", collection_name="java_eval")
    upload_and_index_file(
        POSITIVE_JAVA_CORPUS[0],
        POSITIVE_JAVA_CORPUS[1],
        embedding_service=embedder,
        vector_store=store,
        upload_dir=eval_dir / "uploads",
        manifest_path=eval_dir / "manifest.json",
        visual_analysis_dir=eval_dir / "va",
        lexical_index_dir=eval_dir / "lex",
        workspace_manifest_path=eval_dir / "ws.json",
    )

    answerable = [
        ("Explain briefly about generics in Java.", "generic"),
        ("Explain interfaces in Java.", "interface"),
        ("What is an abstract class in Java?", "abstract"),
        ("How does the Java Collections framework work?", "collection"),
        ("Explain multithreading in Java.", "thread"),
    ]
    unanswerable = [
        "Explain Java RMI distributed garbage collection.",
        "What is Kubernetes HorizontalPodAutoscaler?",
        "How does PostgreSQL MVCC vacuuming work?",
    ]

    from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks

    tp = 0
    for q, expected_kw in answerable:
        ret = retrieve_hybrid_chunks(
            q,
            embedding_service=embedder,
            vector_store=store,
            lexical_index_dir=eval_dir / "lex",
        )
        if ret["results"] and any(expected_kw in r["content"].lower() for r in ret["results"]):
            tp += 1

    tn = 0
    for q in unanswerable:
        ret = retrieve_hybrid_chunks(
            q,
            embedding_service=embedder,
            vector_store=store,
            lexical_index_dir=eval_dir / "lex",
        )
        if not ret["results"]:
            tn += 1

    answerable_recall = tp / len(answerable)
    unanswerable_rejection = tn / len(unanswerable)
    assert answerable_recall == 1.0
    assert unanswerable_rejection == 1.0
