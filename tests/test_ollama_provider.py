import json
from unittest.mock import MagicMock, patch

import requests

from src.qa.answer_generator import QWEN_SYSTEM_PROMPT, AnswerGenerator
from src.qa.ollama_client import (
    OLLAMA_RESPONSE_SCHEMA,
    call_ollama_chat,
    check_ollama_health,
    is_local_ollama_url,
)


def _sample_chunks():
    return [
        {
            "chunk_id": "c1",
            "file_name": "notes.pdf",
            "file_type": "pdf",
            "page_number": 2,
            "content": "Interfaces contain abstract methods and public static final variables.",
            "relevance_score": 0.71,
            "distance": 0.29,
        }
    ]


def test_local_url_policy_and_health_checks():
    assert is_local_ollama_url("http://localhost:11434") is True
    assert is_local_ollama_url("http://127.0.0.1:11434") is True
    assert is_local_ollama_url("https://example.com:11434") is False

    blocked = check_ollama_health(
        base_url="https://remote.example.com", model_name="qwen3.5:4b", allow_remote=False
    )
    assert blocked["status"] == "blocked_non_local"
    assert blocked["server_reachable"] is False

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "qwen3.5:4b"}, {"name": "qwen3.5:2b"}]}
    with patch("src.qa.ollama_client.requests.get", return_value=mock_resp):
        ready = check_ollama_health(model_name="qwen3.5:4b")
        missing = check_ollama_health(model_name="qwen3.5:99b")

    assert ready["status"] == "ready"
    assert ready["model_available"] is True
    assert missing["status"] == "model_not_installed"
    assert missing["model_available"] is False

    with patch(
        "src.qa.ollama_client.requests.get",
        side_effect=requests.ConnectionError("Connection refused"),
    ):
        down = check_ollama_health(model_name="qwen3.5:4b")
    assert down["status"] == "server_unavailable"
    assert down["server_reachable"] is False


def test_ollama_chat_request_structure_and_json_schema():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "message": {
            "content": json.dumps(
                {
                    "status": "answered",
                    "answer_markdown": "Interfaces define contracts [C1].",
                    "citation_ids": ["C1"],
                    "limitations": "",
                }
            )
        }
    }

    with patch("src.qa.ollama_client.requests.post", return_value=mock_resp) as post_mock:
        parsed = call_ollama_chat(
            system_prompt=QWEN_SYSTEM_PROMPT,
            user_prompt="Question: What is an interface?",
            model="qwen3.5:4b",
            base_url="http://localhost:11434",
            temperature=0.1,
            timeout=60,
        )

    assert parsed["status"] == "answered"
    sent_json = post_mock.call_args.kwargs["json"]
    assert sent_json["model"] == "qwen3.5:4b"
    assert sent_json["stream"] is False
    assert sent_json["format"] == OLLAMA_RESPONSE_SCHEMA
    assert sent_json["options"]["temperature"] == 0.1


def test_ollama_timeout_malformed_json_and_citation_validation_fallback():
    gen = AnswerGenerator(
        provider="ollama",
        model="qwen3.5:4b",
        base_url="http://localhost:11434",
        timeout=30,
    )
    chunks = _sample_chunks()

    # 1. Timeout -> generation_unavailable
    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        side_effect=requests.Timeout("Read timed out"),
    ):
        r_timeout = gen.generate_answer("Explain interfaces.", chunks)
    assert r_timeout["success"] is False
    assert r_timeout["answer_mode"] == "generation_unavailable"
    assert "Read timed out" in r_timeout["error"]

    # 2. Malformed JSON / ValueError -> generation_unavailable
    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        side_effect=ValueError("Ollama returned malformed JSON"),
    ):
        r_bad_json = gen.generate_answer("Explain interfaces.", chunks)
    assert r_bad_json["success"] is False
    assert r_bad_json["answer_mode"] == "generation_unavailable"

    # 3. Fabricated [C99] citation -> rejected & returns generation_unavailable
    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        return_value={
            "status": "answered",
            "answer_markdown": "Interfaces support multiple inheritance [C99].",
            "citation_ids": ["C99"],
            "limitations": "",
        },
    ):
        r_bad_cite = gen.generate_answer("Explain interfaces.", chunks)
    assert r_bad_cite["success"] is False
    assert r_bad_cite["answer_mode"] == "generation_unavailable"
    assert any("invalid citation" in w.lower() for w in r_bad_cite["warnings"])

    # 4. Valid citation -> llm_generated
    with patch(
        "src.qa.answer_generator.call_ollama_chat",
        return_value={
            "status": "answered",
            "answer_markdown": "Interfaces contain abstract methods [C1].",
            "citation_ids": ["C1"],
            "limitations": "",
        },
    ):
        r_ok = gen.generate_answer("Explain interfaces.", chunks)
    assert r_ok["success"] is True
    assert r_ok["answer_mode"] == "llm_generated"
    assert r_ok["provider"] == "ollama"
    assert r_ok["model"] == "qwen3.5:4b"
