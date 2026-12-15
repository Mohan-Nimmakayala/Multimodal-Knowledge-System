import os
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config


@pytest.fixture(autouse=True)
def _disable_live_vision_in_unit_tests(monkeypatch, tmp_path):
    """Keep routine pytest runs fast and isolate production DBs from test mutations."""
    if os.getenv("OLLAMA_LIVE_TESTS") != "1":
        monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", False)
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", tmp_path / "isolated_test_graph.db")
    monkeypatch.setattr(Config, "ANALYTICS_DB_PATH", tmp_path / "isolated_test_analytics.db")
