import pytest

from app import main
from app.endpoint_settings import SettingsStore


@pytest.fixture(autouse=True)
def settings_store(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "data" / "settings.sqlite3")
    monkeypatch.setattr(main.app.state, "endpoint_settings", store)
    return store
