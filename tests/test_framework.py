"""The framework without a server: parsing, turns, the command line, the dependency boundary."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from client import (
    OPENING,
    end_message,
    exchange,
    get,
    last_parts,
    opening,
    opening_message,
    results_message,
    texts,
    user_message,
)
from forms import Breaking, Failing, Numbered, Recorded, Refusing, Scripted, Silent, Slow

from a2a_agent import (
    A2A_PATH,
    CARD_PATH,
    HEARTBEAT_INTERVAL,
    REASONS,
    Agent,
    TaskState,
    Turn,
    parse_incoming,
)
from a2a_agent.__main__ import DEFAULT_PORT, agent_of, parse_args
from a2a_agent.convention import DATA_PART
from a2a_agent.server import CLOSING_STATE
from my_agent import MyAgent

ROOT = Path(__file__).resolve().parent.parent


def test_incoming_messages_parse_into_the_three_kinds() -> None:
    """`DataPart` kinds and directions: agent-spec.md, section 6.2."""
    incoming = parse_incoming(opening_message()["parts"])
    assert incoming.setup is not None
    assert incoming.setup.instructions.startswith("You are an operator")
    assert incoming.setup.tools[0]["function"]["name"] == "find_order"
    assert incoming.setup.rules["max_turns"] == 30
    assert incoming.setup.opening == OPENING
    assert (incoming.tool_results, incoming.user_text, incoming.run_end) == (None, None, None)

    results = parse_incoming(results_message({"call_1": "order found"})["parts"])
    assert results.tool_results == {"call_1": "order found"}
    assert (results.setup, results.user_text, results.run_end) == (None, None, None)

    reply = parse_incoming(user_message("Yes, extend it by three days")["parts"])
    assert reply.user_text == "Yes, extend it by three days"
    assert (reply.setup, reply.tool_results, reply.run_end) == (None, None, None)

    # The run end comes in one message with the results of the last turn.
    ending = parse_incoming(end_message("max_turns", {"call_2": "extended"})["parts"])
    assert (ending.run_end, ending.tool_results) == ("max_turns", {"call_2": "extended"})

    # A part of an unknown kind is ignored: the schema may grow.
    unknown = parse_incoming(
        [
            {"kind": DATA_PART, "data": {"kind": "run_budget", "left": 3}},
            {"kind": "file", "uri": "s3://bucket/attachment"},
        ]
    )
    assert unknown == parse_incoming([])


def test_the_framework_closes_a_task_by_every_reason_and_no_other() -> None:
    """`Agent.end` promises a reason from `REASONS`; the server can close by each of them."""
    assert set(CLOSING_STATE) == set(REASONS)


@pytest.mark.parametrize(
    "fields",
    [
        {"calls": [{"name": "find_order", "arguments": {}}], "text": "and this"},
        {"text": "reply", "silent": True},
        {"failure": "failure", "raw_parts": []},
        {},
        {"note": "a note without a turn"},
        {"failure": "failure", "note": "a note with a failure"},
    ],
)
def test_a_turn_is_exactly_one_of_five_kinds(fields: dict[str, Any]) -> None:
    """Two kinds at once or none — `ValueError`; a note only with calls or a reply."""
    with pytest.raises(ValueError, match=r"^Agent turn: "):
        Turn(**fields)


def test_implementations_declare_the_protocol_as_their_base() -> None:
    """A class without `turn` cannot be built: `Agent` is a base, not a structural check."""

    class WithoutTurn(Agent):
        def end(self, task: TaskState, reason: str) -> None:
            """Nothing."""

    with pytest.raises(TypeError, match=r"abstract method 'turn'$"):
        WithoutTurn()  # type: ignore[abstract]

    forms = [MyAgent, Scripted, Recorded, Slow, Silent, Refusing, Failing, Numbered, Breaking]
    assert all(Agent in form.__mro__ for form in forms)


def test_command_line_defaults_and_agent_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults: `my_agent:MyAgent` on port 8090; `--public-url` falls back to the variable."""
    monkeypatch.delenv("AGENT_PUBLIC_URL", raising=False)
    defaults = parse_args([])
    assert (defaults.port, defaults.agent, defaults.public_url) == (
        DEFAULT_PORT,
        "my_agent:MyAgent",
        None,
    )
    assert defaults.heartbeat_interval == HEARTBEAT_INTERVAL
    assert isinstance(agent_of(defaults.agent), MyAgent)

    monkeypatch.setenv("AGENT_PUBLIC_URL", "https://agent.example/a2a")
    assert parse_args([]).public_url == "https://agent.example/a2a"

    parsed = parse_args(["--port", "0", "--idle-timeout", "7", "--heartbeat-interval", "2"])
    assert (parsed.port, parsed.idle_timeout, parsed.heartbeat_interval) == (0, 7.0, 2.0)

    with pytest.raises(ValueError, match="module:Class"):
        agent_of("my_agent")


FOREIGN = """
from a2a_agent import Agent, Turn


class Foreign(Agent):
    def turn(self, task, incoming):
        return Turn(text="foreign implementation, turn " + str(task.turn_index))

    def end(self, task, reason):
        pass
"""
"""A module that exists only on `PYTHONPATH`, not in the tree."""


def test_the_agent_option_runs_a_foreign_implementation(tmp_path: Path) -> None:
    """`python -m a2a_agent --agent module:Class` serves another implementation."""
    (tmp_path / "foreign_agent.py").write_text(FOREIGN, encoding="utf-8")
    command = [sys.executable, "-m", "a2a_agent", "--port", "0", "--host", "127.0.0.1"]
    command += ["--agent", "foreign_agent:Foreign"]
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT), str(tmp_path))),
        "PYTHONUNBUFFERED": "1",
    }
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True, env=environment, cwd=tmp_path
    ) as process:
        try:
            assert process.stdout is not None
            port = int(process.stdout.readline())
            status, card = get(port, CARD_PATH)
            final = exchange(port, opening())
        finally:
            process.terminate()

    assert (status, card["url"]) == (200, f"http://127.0.0.1:{port}{A2A_PATH}")
    assert texts(last_parts(final)) == ["foreign implementation, turn 0"]


def imported_roots(paths: list[Path]) -> set[str]:
    """Root modules imported by the files, from the AST."""
    imported: set[str] = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
    return {name.split(".")[0] for name in imported}


def test_the_framework_needs_only_the_standard_library() -> None:
    """No runtime dependencies: the framework and the example import only the standard library."""
    sources = [*sorted((ROOT / "a2a_agent").rglob("*.py")), ROOT / "my_agent.py"]
    roots = imported_roots(sources) - {"a2a_agent", "my_agent"}
    assert roots <= set(sys.stdlib_module_names), roots - set(sys.stdlib_module_names)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    # The framework itself is standard-library only; the model client is an
    # optional dependency of the agent implementation, not of the framework.
    assert "dependencies = [" in pyproject
    assert 'from openai import' not in "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((ROOT / "a2a_agent").rglob("*.py"))
    )
