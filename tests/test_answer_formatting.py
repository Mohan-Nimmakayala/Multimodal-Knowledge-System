from unittest.mock import patch

from src.qa.answer_generator import (
    QWEN_SYSTEM_PROMPT,
    AnswerGenerator,
    determine_answer_style,
)


def test_qwen_system_prompt_enforces_prose_default_and_grounding():
    lower = QWEN_SYSTEM_PROMPT.lower()
    assert "only" in lower
    assert "untrusted" in lower
    assert "natural explanatory prose is the default" in lower
    assert "do not generate a comparison table merely because" in lower
    assert "insufficient_evidence" in lower


def test_determine_answer_style_all_required_intents():
    cases = [
        ("What is Graph RAG?", "definition"),
        ("Explain how Graph RAG works in simple way.", "steps"),
        ("Why is Graph RAG useful?", "prose"),
        ("Give differences between abstract classes and interfaces.", "comparison"),
        ("Compare RAG and Graph RAG.", "comparison"),
        ("What are the advantages of Graph RAG?", "bullets"),
        ("Summarize the Graph RAG workflow.", "steps"),
        ("Explain Graph RAG in a table.", "comparison"),
        # Explicit formatting overrides inferred style
        ("Compare RAG and Graph RAG in paragraphs.", "prose"),
        ("Explain how Graph RAG works in bullet points.", "bullets"),
    ]
    for question, expected_style in cases:
        assert determine_answer_style(question) == expected_style, question


def test_infographic_evidence_does_not_force_table_for_explanatory_question():
    gen = AnswerGenerator(
        provider="ollama", model="qwen3.5:4b", base_url="http://localhost:11434"
    )
    infographic_chunk = [
        {
            "chunk_id": "c1",
            "file_name": "rag_comparison.png",
            "file_type": "png",
            "image_name": "rag_comparison.png",
            "source_type": "image_visual_analysis",
            "content": (
                "Diagram Title: RAG vs. Agentic RAG vs. Graph RAG\n"
                "Processing Workflows: User query -> Query classification -> "
                "Local search / Global search -> LLM synthesis."
            ),
            "relevance_score": 0.72,
            "distance": 0.28,
        }
    ]

    prose_steps = (
        "Graph RAG answers questions by classifying the query and routing it to "
        "local or global graph search [C1].\n\n"
        "1. The user submits a query [C1].\n"
        "2. Query classification routes specific queries to local search and broad "
        "queries to global search [C1].\n"
        "3. The LLM synthesizes the final response from the retrieved context [C1]."
    )

    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        return_value={
            "status": "answered",
            "answer_markdown": prose_steps,
            "citation_ids": ["C1"],
            "limitations": "",
        },
    ) as chat_mock:
        res = gen.generate_answer(
            "Explain how Graph RAG works in simple way.", infographic_chunk
        )

    sent_user_prompt = chat_mock.call_args.kwargs["user_prompt"]
    assert "Preferred Answer Format: steps" in sent_user_prompt
    assert res["answer_mode"] == "llm_generated"
    assert res["answer_style"] == "steps"
    assert "|" not in res["answer"]
    assert "[C1]" in res["answer"]


def test_comparison_table_and_insufficient_evidence_handling():
    gen = AnswerGenerator(
        provider="ollama", model="qwen3.5:4b", base_url="http://localhost:11434"
    )
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "java.pdf",
            "file_type": "pdf",
            "page_number": 2,
            "content": "Interface contains only abstract methods. Abstract class has abstract and concrete methods.",
            "relevance_score": 0.70,
            "distance": 0.30,
        }
    ]

    table_md = (
        "| Aspect | Abstract Class | Interface |\n"
        "|---|---|---|\n"
        "| Methods | Abstract and concrete [C1] | Only abstract [C1] |"
    )
    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        return_value={
            "status": "answered",
            "answer_markdown": table_md,
            "citation_ids": ["C1"],
            "limitations": "",
        },
    ):
        res = gen.generate_answer(
            "Give me the differences between abstract classes and interfaces.", chunks
        )

    assert res["answer_mode"] == "llm_generated"
    assert res["answer_style"] == "comparison"
    assert "| Aspect | Abstract Class | Interface |" in res["answer"]
    assert "[C1]" in res["answer"]

    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        return_value={
            "status": "insufficient_evidence",
            "answer_markdown": "The retrieved passages do not state memory usage.",
            "citation_ids": [],
            "limitations": "Memory overhead is not covered.",
        },
    ):
        insuff = gen.generate_answer("Compare memory overhead.", chunks)

    assert insuff["answer_mode"] == "insufficient_evidence"
    assert insuff["evidence_sufficient"] is False
