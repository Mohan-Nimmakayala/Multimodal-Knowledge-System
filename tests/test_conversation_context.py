from src.services.conversation_context import (
    build_bounded_context,
    classify_follow_up,
    contextualize_follow_up,
)


def test_bounded_context_respects_message_and_char_limits():
    msgs = [
        {"role": "user", "content": f"Question {i} about Java HashMap", "status": "completed"}
        for i in range(10)
    ]
    bounded_m = build_bounded_context(msgs, max_messages=4, max_chars=5000)
    assert len(bounded_m) == 4
    assert bounded_m[0]["content"] == "Question 6 about Java HashMap"

    bounded_c = build_bounded_context(msgs, max_messages=8, max_chars=100)
    assert len(bounded_c) < 8
    assert bounded_c[-1]["content"] == "Question 9 about Java HashMap"


def test_follow_up_classification_contextualization_and_fallbacks():
    history = [
        {"role": "user", "content": "Explain the difference between abstract classes and interfaces in Java."},
        {"role": "assistant", "content": "Abstract classes support state; interfaces define contracts."},
    ]

    # Standalone exact-identifier query skips LLM
    called = {"n": 0}
    res_exact = contextualize_follow_up(
        "What causes ConcurrentModificationException?",
        history,
        llm_caller=lambda q, h, c: (called.__setitem__("n", called["n"] + 1), {"requires_context": False, "contextualized_query": q, "identified_references": []})[1],
    )
    assert called["n"] == 0
    assert res_exact["contextualized_query"] == "What causes ConcurrentModificationException?"

    # Pronoun follow-up resolves references while preserving original question
    assert classify_follow_up("What are their limitations?", history) == "follow_up"
    res_fu = contextualize_follow_up(
        "What are their limitations?",
        history,
        llm_caller=lambda q, h, c: {
            "requires_context": True,
            "contextualized_query": "What are the limitations of Java abstract classes and interfaces?",
            "identified_references": ["abstract classes", "interfaces"],
        },
    )
    assert res_fu["original_question"] == "What are their limitations?"
    assert "abstract classes and interfaces" in res_fu["contextualized_query"]

    # Dropping exact identifier in rewrite triggers safe fallback to original question
    res_drop = contextualize_follow_up(
        "How does it handle HashMap?",
        history,
        llm_caller=lambda q, h, c: {
            "requires_context": True,
            "contextualized_query": "How does it handle maps?",
            "identified_references": [],
        },
    )
    assert res_drop["method"] == "fallback"
    assert res_drop["contextualized_query"] == "How does it handle HashMap?"

    # Malformed JSON falls back safely
    res_err = contextualize_follow_up("What are their limitations?", history, llm_caller=lambda q, h, c: "{bad")
    assert res_err["method"] == "fallback"
    assert res_err["contextualized_query"] == "What are their limitations?"
