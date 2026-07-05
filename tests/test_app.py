import pytest

from adaptive_rag.app import Settings


def test_from_env_lee_valores(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    settings = Settings.from_env()

    assert settings.openai_api_key == "sk-test"
    assert settings.tavily_api_key == "tvly-test"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.embedding_model == "text-embedding-3-small"


def test_from_env_falla_sin_clave(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
        Settings.from_env()
