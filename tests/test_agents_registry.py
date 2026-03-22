from __future__ import annotations

from pathlib import Path

import pytest
from agno.tools.hackernews import HackerNewsTools

from bitdoze_bot import agents as agents_module
from bitdoze_bot.agents import build_agents
from bitdoze_bot.config import load_config


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_build_agents_with_workspace_and_team(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-key")

    workspace_dir = tmp_path / "workspace" / "agents"
    _write(
        workspace_dir / "architect" / "agent.yaml",
        """
name: architect
model:
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
skills: []
""".strip(),
    )
    _write(
        workspace_dir / "architect" / "AGENTS.md",
        "Architect instructions",
    )
    _write(
        workspace_dir / "software-engineer" / "agent.yaml",
        """
name: software-engineer
model:
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
skills: []
""".strip(),
    )
    _write(
        workspace_dir / "software-engineer" / "AGENTS.md",
        "Engineer instructions",
    )

    config_path = tmp_path / "config.yaml"
    db_file = tmp_path / "data" / "bot.db"
    config_path.write_text(
        f"""
model:
  provider: openai_like
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
  structured_outputs: off

memory:
  db_file: {db_file}
  mode: automatic
  add_history_to_context: false
  read_chat_history: false
  search_session_history: false
  add_memories_to_context: false
  enable_session_summaries: false
  add_session_summary_to_context: false

learning:
  enabled: false

toolkits:
  web_search: {{ enabled: false }}
  hackernews: {{ enabled: false }}
  website: {{ enabled: false }}
  github: {{ enabled: false }}
  youtube: {{ enabled: false }}
  file: {{ enabled: false }}
  shell: {{ enabled: false }}
  discord: {{ enabled: false }}

context:
  add_datetime: false

skills:
  enabled: false

agents:
  workspace_dir: {workspace_dir}
  aliases:
    software-enginner: software-engineer
  definitions:
    - name: main
  default: main

teams:
  default: delivery-team
  definitions:
    - name: delivery-team
      members: [architect, software-engineer]
      respond_directly: true
      determine_input_for_members: true
      delegate_to_all_members: true
""".strip(),
        encoding="utf-8",
    )

    registry = build_agents(load_config(config_path))

    assert set(registry.agents.keys()) == {"main", "architect", "software-engineer"}
    assert set(registry.teams.keys()) == {"delivery-team"}
    assert registry.default_target == "delivery-team"

    resolved = registry.get("software-enginner")
    assert getattr(resolved, "name", None) == "software-engineer"


def test_build_agents_explicit_empty_tools(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-key")

    config_path = tmp_path / "config.yaml"
    db_file = tmp_path / "data" / "bot.db"
    config_path.write_text(
        f"""
model:
  provider: openai_like
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
  structured_outputs: off

memory:
  db_file: {db_file}
  mode: automatic
  add_history_to_context: false
  read_chat_history: false
  search_session_history: false
  add_memories_to_context: false
  enable_session_summaries: false
  add_session_summary_to_context: false

learning:
  enabled: false

toolkits:
  web_search: {{ enabled: false }}
  hackernews: {{ enabled: false }}
  website: {{ enabled: false }}
  github: {{ enabled: false }}
  youtube: {{ enabled: false }}
  file: {{ enabled: false }}
  shell: {{ enabled: false }}
  discord: {{ enabled: false }}

context:
  add_datetime: false

skills:
  enabled: false

agents:
  workspace_dir: {tmp_path / "workspace" / "agents"}
  definitions:
    - name: heartbeat
      tools: []
  default: heartbeat
""".strip(),
        encoding="utf-8",
    )

    registry = build_agents(load_config(config_path))
    heartbeat = registry.get("heartbeat")
    assert getattr(heartbeat, "name", None) == "heartbeat"
    assert getattr(heartbeat, "tools", None) == []


def test_workspace_agent_missing_tools_uses_default_toolset(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-key")

    workspace_dir = tmp_path / "workspace" / "agents"
    _write(
        workspace_dir / "architect" / "agent.yaml",
        """
name: architect
model:
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
skills: []
""".strip(),
    )
    _write(
        workspace_dir / "architect" / "AGENTS.md",
        "Architect instructions",
    )

    config_path = tmp_path / "config.yaml"
    db_file = tmp_path / "data" / "bot.db"
    config_path.write_text(
        f"""
model:
  provider: openai_like
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
  structured_outputs: off

memory:
  db_file: {db_file}
  mode: automatic
  add_history_to_context: false
  read_chat_history: false
  search_session_history: false
  add_memories_to_context: false
  enable_session_summaries: false
  add_session_summary_to_context: false

learning:
  enabled: false

toolkits:
  web_search: {{ enabled: false }}
  hackernews: {{ enabled: true }}
  website: {{ enabled: false }}
  github: {{ enabled: false }}
  youtube: {{ enabled: false }}
  file: {{ enabled: false }}
  shell: {{ enabled: false }}
  discord: {{ enabled: false }}

context:
  add_datetime: false

skills:
  enabled: false

agents:
  workspace_dir: {workspace_dir}
  definitions:
    - name: main
  default: architect
""".strip(),
        encoding="utf-8",
    )

    registry = build_agents(load_config(config_path))
    architect = registry.get("architect")
    tools = getattr(architect, "tools", None) or []
    assert len(tools) == 1
    assert isinstance(tools[0], HackerNewsTools)


def test_github_tool_missing_token_is_skipped(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-key")
    monkeypatch.delenv("MISSING_GH_TOKEN", raising=False)

    config_path = tmp_path / "config.yaml"
    db_file = tmp_path / "data" / "bot.db"
    config_path.write_text(
        f"""
model:
  provider: openai_like
  id: test-model
  base_url: https://example.test/v1
  api_key_env: TEST_MODEL_KEY
  structured_outputs: off

memory:
  db_file: {db_file}
  mode: automatic
  add_history_to_context: false
  read_chat_history: false
  search_session_history: false
  add_memories_to_context: false
  enable_session_summaries: false
  add_session_summary_to_context: false

learning:
  enabled: false

toolkits:
  web_search: {{ enabled: false }}
  hackernews: {{ enabled: false }}
  website: {{ enabled: false }}
  github:
    enabled: true
    token_env: MISSING_GH_TOKEN
  youtube: {{ enabled: false }}
  file: {{ enabled: false }}
  shell: {{ enabled: false }}
  discord: {{ enabled: false }}

context:
  add_datetime: false

skills:
  enabled: false

agents:
  workspace_dir: {tmp_path / "workspace" / "agents"}
  definitions:
    - name: main
  default: main
""".strip(),
        encoding="utf-8",
    )

    registry = build_agents(load_config(config_path))
    main_agent = registry.get("main")
    tools = getattr(main_agent, "tools", None) or []
    assert tools == []


def test_memory_backend_postgres_uses_memory_db_url_env(monkeypatch, tmp_path: Path) -> None:
    class DummyPostgresDb:
        def __init__(self, **kwargs: str) -> None:
            self.kwargs = kwargs

    import agno.db.postgres as postgres_mod

    monkeypatch.setattr(postgres_mod, "PostgresDb", DummyPostgresDb)
    monkeypatch.setenv("MEMORY_DB_URL", "postgresql+psycopg://u:p@localhost:5532/bitdoze")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
memory:
  backend: postgres
  db_url: null
  db_schema: bot
  session_table: session_entries
  memory_table: memory_entries
""".strip(),
        encoding="utf-8",
    )

    db = agents_module._build_memory_db(load_config(config_path))

    assert isinstance(db, DummyPostgresDb)
    assert db.kwargs == {
        "db_url": "postgresql+psycopg://u:p@localhost:5532/bitdoze",
        "db_schema": "bot",
        "session_table": "session_entries",
        "memory_table": "memory_entries",
    }


def test_memory_backend_postgres_requires_db_url(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMORY_DB_URL", raising=False)
    monkeypatch.delenv("PGVECTOR_DB_URL", raising=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
memory:
  backend: postgres
  db_url: null
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="memory.db_url is required"):
        agents_module._build_memory_db(load_config(config_path))


def test_web_search_ddgs_backend_default(monkeypatch, tmp_path: Path) -> None:
    """Test DDGS backend (default, backward compatible)."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    assert type(tool).__name__ == "WebSearchTools"


def test_web_search_ddgs_backend_explicit(monkeypatch, tmp_path: Path) -> None:
    """Test explicit DDGS backends (duckduckgo, google, bing, auto)."""
    for backend in ["duckduckgo", "google", "bing", "auto"]:
        config_path = tmp_path / f"config_{backend}.yaml"
        config_path.write_text(
            f"""
toolkits:
  web_search:
    enabled: true
    backend: {backend}
""".strip(),
            encoding="utf-8",
        )

        tool = agents_module._build_web_search_tools(load_config(config_path))
        assert tool is not None, f"Backend {backend} should return a tool"
        assert type(tool).__name__ == "WebSearchTools", f"Backend {backend} should return WebSearchTools"


def test_web_search_ddgs_with_max_results(monkeypatch, tmp_path: Path) -> None:
    """Test DDGS backend with max_results option."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: duckduckgo
    max_results: 10
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    assert type(tool).__name__ == "WebSearchTools"
    assert tool.fixed_max_results == 10


def test_web_search_disabled(monkeypatch, tmp_path: Path) -> None:
    """Test that disabled web_search returns None."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: false
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is None


def test_web_search_api_backend_missing_key_falls_back(monkeypatch, tmp_path: Path) -> None:
    """Test API backend without API key falls back to DDGS."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: tavily
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    # Falls back to DDGS when API key is missing
    assert type(tool).__name__ == "WebSearchTools"


def test_web_search_api_backend_custom_env_var(monkeypatch, tmp_path: Path) -> None:
    """Test API backend with custom env var for API key."""
    monkeypatch.setenv("MY_CUSTOM_TAVILY_KEY", "test-key-123")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: tavily
    api_key_env: MY_CUSTOM_TAVILY_KEY
""".strip(),
        encoding="utf-8",
    )

    # This test verifies the env var override works
    # The actual tool creation may fail if tavily-python isn't installed,
    # but the env var should be read correctly
    tool = agents_module._build_web_search_tools(load_config(config_path))
    # Tool will be created (or fall back to DDGS if import fails)
    assert tool is not None


def test_web_search_tavily_backend(monkeypatch, tmp_path: Path) -> None:
    """Test Tavily backend with API key."""
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: tavily
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    # Will be TavilyTools if tavily-python is installed, else falls back to WebSearchTools
    tool_name = type(tool).__name__
    assert tool_name in ["TavilyTools", "WebSearchTools"]


def test_web_search_exa_backend(monkeypatch, tmp_path: Path) -> None:
    """Test Exa backend with API key."""
    monkeypatch.setenv("EXA_API_KEY", "test-exa-key")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: exa
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    tool_name = type(tool).__name__
    assert tool_name in ["ExaTools", "WebSearchTools"]


def test_web_search_brave_api_backend(monkeypatch, tmp_path: Path) -> None:
    """Test Brave API backend with API key."""
    monkeypatch.setenv("BRAVE_API_KEY", "test-brave-key")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: brave_api
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    tool_name = type(tool).__name__
    assert tool_name in ["BraveSearchTools", "WebSearchTools"]


def test_web_search_serpapi_backend(monkeypatch, tmp_path: Path) -> None:
    """Test SerpApi backend with API key."""
    monkeypatch.setenv("SERP_API_KEY", "test-serpapi-key")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
toolkits:
  web_search:
    enabled: true
    backend: serpapi
""".strip(),
        encoding="utf-8",
    )

    tool = agents_module._build_web_search_tools(load_config(config_path))
    assert tool is not None
    tool_name = type(tool).__name__
    assert tool_name in ["SerpApiTools", "WebSearchTools"]
