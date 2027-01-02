"""A test never holds the logins of the machine it runs on."""
from aerys_v2.config import Settings


def test_a_settings_file_in_the_working_folder_is_not_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("HA_TOKEN=a-real-one\nDATABASE_URL=postgresql://real\n")
    monkeypatch.chdir(tmp_path)
    for name in ("HA_TOKEN", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(anthropic_api_key="x")
    assert s.ha_token is None and not s.database_url
