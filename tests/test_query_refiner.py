from src.retrieval.query_refiner import classify_query, refine_query


def test_classify_query_categories():
    assert classify_query("What is Graph RAG?") == "direct"
    assert classify_query("What causes ConcurrentModificationException?") == "exact_identifier"
    assert classify_query("Give me the differences between abstract classes and interfaces.") == "comparison"
    assert classify_query("How does HashMap work and why is hashCode important?") == "multi_part"
    assert classify_query(
        "Explain the architectural trade-offs of retrieval augmented generation in enterprise knowledge systems."
    ) == "conceptual"


def test_direct_and_exact_identifier_skip_llm():
    called = {"count": 0}

    def _should_not_call(q, qtype):
        called["count"] += 1
        return ["should not run"]

    res_direct = refine_query("What is Graph RAG?", enabled=True, llm_caller=_should_not_call)
    res_ident = refine_query(
        "What causes ConcurrentModificationException?", enabled=True, llm_caller=_should_not_call
    )

    assert called["count"] == 0
    assert res_direct["queries"] == ["What is Graph RAG?"]
    assert res_direct["refinement_applied"] is False
    assert res_ident["queries"] == ["What causes ConcurrentModificationException?"]
    assert res_ident["refinement_applied"] is False


def test_comparison_query_refines_and_caps_at_three():
    res = refine_query(
        "Give me the differences between abstract classes and interfaces.",
        enabled=True,
        max_queries=3,
        llm_caller=lambda q, qt: [
            "abstract classes features Java",
            "interfaces features Java",
            "extra fourth query dropped",
        ],
    )
    assert res["query_type"] == "comparison"
    assert res["refinement_applied"] is True
    assert len(res["queries"]) == 3
    assert res["queries"][0] == "Give me the differences between abstract classes and interfaces."


def test_refiner_preserves_technical_identifiers_and_rejects_drifted_rewrites():
    res = refine_query(
        "Compare LinkedHashMap and TreeMap ordering and how does getOrDefault work?",
        enabled=True,
        max_queries=3,
        llm_caller=lambda q, qt: [
            "generic map overview without identifiers",
            "LinkedHashMap TreeMap getOrDefault ordering",
        ],
    )
    assert res["queries"][0].startswith("Compare LinkedHashMap")
    assert "generic map overview without identifiers" not in res["queries"]
    assert "LinkedHashMap TreeMap getOrDefault ordering" in res["queries"]


def test_refiner_fallback_when_llm_fails():
    def _failing_llm(q, qt):
        raise TimeoutError("Ollama timed out")

    res = refine_query(
        "Explain how Graph RAG builds entity relationships for retrieval.",
        enabled=True,
        llm_caller=_failing_llm,
    )
    assert res["queries"] == ["Explain how Graph RAG builds entity relationships for retrieval."]
    assert res["refinement_applied"] is False
    assert res["method"] == "fallback"
