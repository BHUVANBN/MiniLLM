import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the user's real ~/.minillm (settings, chats, voices) during tests."""
    home = tmp_path / "minillm_home"
    monkeypatch.setenv("MINILLM_HOME", str(home))
    monkeypatch.delenv("STT_ENGINE", raising=False)
    monkeypatch.delenv("ALLOW_ONLINE_STT", raising=False)
    return home
