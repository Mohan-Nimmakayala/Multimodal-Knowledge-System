from src.knowledge_graph.entity_resolver import (
    build_entity_identity_key,
    build_fact_dedup_key,
    is_valid_entity_name,
    normalize_entity_name,
    normalize_predicate,
)


def test_normalization_preserves_technical_punctuation_and_distinguishes_types():
    assert normalize_entity_name("  java.util.Map  ") == "java.util.map"
    assert normalize_entity_name("C++") == "c++"
    assert normalize_entity_name(".NET") == ".net"
    assert normalize_entity_name("Qwen3.5") == "qwen3.5"

    k1 = build_entity_identity_key("Spring", "Framework")
    k2 = build_entity_identity_key("Spring", "Organization")
    assert k1 != k2

    assert is_valid_entity_name("ConcurrentModificationException") is True
    assert is_valid_entity_name("document") is False
    assert is_valid_entity_name("a") is False


def test_directed_fact_key_preserves_direction_and_predicate():
    pred, disp = normalize_predicate("built on")
    assert pred == "BUILT_ON" and disp == "built on"

    f1 = build_fact_dedup_key("ent_a", "DEPENDS_ON", "entity", "ent_b", None)
    f2 = build_fact_dedup_key("ent_b", "DEPENDS_ON", "entity", "ent_a", None)
    assert f1 != f2
