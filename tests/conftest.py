import json
import shutil
from pathlib import Path

import pytest

from agent_eval.suite import load_suite

REPO = Path(__file__).resolve().parent.parent
SUITE_DIR = REPO / "evals" / "bookshop"
AGENTS = SUITE_DIR / "agents"


@pytest.fixture(scope="session")
def suite():
    return load_suite(SUITE_DIR)


@pytest.fixture
def make_suite(tmp_path):
    """Copy the bookshop suite into tmp_path with custom tasks (and optionally a custom prompt)."""
    def _make(tasks: list[dict], system_prompt: str | None = None):
        root = tmp_path / "suite"
        shutil.copytree(SUITE_DIR, root, ignore=shutil.ignore_patterns("agents", "baseline_results.json"))
        (root / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
        if system_prompt is not None:
            (root / "system_prompt.md").write_text(system_prompt)
        return load_suite(root)
    return _make
