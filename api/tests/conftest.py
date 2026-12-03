"""Shared test setup.

The API loads the match bank from data/match_bank.json, which is downloaded
and built on each computer (and may not exist). Tests must not depend on it,
so before app.main is imported we build a tiny bank from the hand-made fixture
(tests/statsbomb_fixture.py) into a temporary file and point the API at it.

The trained model file is also left out on purpose (MODEL_PATH points to a file
that does not exist), so most tests check the simple, hand-checkable fallback.
tests/test_model.py loads a tiny fake model, and the real file if it exists.
"""
import atexit
import json
import os
import shutil
import tempfile

from app.statsbomb import add_form_features, build_match_record
from tests.statsbomb_fixture import all_matches


def _write_fixture_bank() -> str:
    """Build the fixture matches into a temporary match_bank.json and return its path."""
    records = [build_match_record(meta, events) for meta, events in all_matches()]
    add_form_features(records)
    folder = tempfile.mkdtemp(prefix="match_bank_test_")
    atexit.register(shutil.rmtree, folder, True)  # tidy up when the test run ends
    path = os.path.join(folder, "match_bank.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"matches": records}, f)
    return path


os.environ["MATCH_BANK_PATH"] = _write_fixture_bank()
os.environ["MODEL_PATH"] = os.path.join(tempfile.gettempdir(), "no_model_here_for_tests.joblib")


import pytest  # noqa: E402
import urllib.request  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests must never reach the internet: any real urlopen call fails loudly.

    tests/test_market.py replaces urlopen with a fake that returns saved JSON.
    """
    def refuse(*args, **kwargs):
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
