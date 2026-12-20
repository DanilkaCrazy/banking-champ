"""The `datapart-tools@v2` convention on the agent side: parsing incoming messages and building
replies.

Specification: agent-spec.md, section 6.2 (`DataPart` kinds and directions), section 6.3
(exchange sequence, contents of `run_setup`, run end), section 6.4 (convention rules), section 8
(`agent_note` self-reports).
"""

from dataclasses import dataclass
from typing import Any

from a2a_agent.agent import Turn

RUN_SETUP = "run_setup"
TOOL_RESULTS = "tool_results"
RUN_END = "run_end"
"""`DataPart` kinds sent by the platform to the agent (agent-spec.md, section 6.2)."""

TOOL_CALLS = "tool_calls"
AGENT_NOTE = "agent_note"
"""`DataPart` kinds sent by the agent to the platform."""

TEXT_PART = "text"
DATA_PART = "data"
"""Values of `kind` of an A2A message part (agent-spec.md, section 3)."""

ROLE_USER = "user"
ROLE_AGENT = "agent"
"""A2A message roles: the platform speaks as `user`, the agent answers as `agent`."""


@dataclass(frozen=True)
class RunSetup:
    """The parsed opening message of a run (agent-spec.md, section 6.3)."""

    instructions: str
    tools: list[dict[str, Any]]
    """Tool schemas in the OpenAI format."""

    rules: dict[str, Any]
    """`max_turns`, `run_timeout`, `channels`, `parallel_tool_calls` — what the agent can break
    or has to budget for (agent-spec.md, section 6.3)."""

    opening: str | None
    """The first user utterance of the episode, from the accompanying `TextPart`."""


@dataclass(frozen=True)
class Incoming:
    """A parsed platform message: one of three, mutually exclusive.

    `run_end` stands apart: the final message carries the results of the last turn and the
    end notice **together** (agent-spec.md, section 6.3, "Run end"), so it is compatible with
    `tool_results` rather than exclusive of them.
    """

    setup: RunSetup | None
    tool_results: dict[str, str] | None
    """`call_id` → result content."""

    user_text: str | None
    """The user simulator's reply."""

    run_end: str | None
    """Why the run ended: the run record's `stop_reason`."""


def parse_incoming(parts: list[dict[str, Any]]) -> Incoming:
    """Parse the parts of a platform message.

    `DataPart` kinds and directions follow the table in agent-spec.md, section 6.2. A part of
    an unknown kind is ignored: the schema may gain new kinds, and failing on them would break
    forward compatibility.

    Required fields of known kinds are read directly: their absence is a platform defect, and
    a silent default would hide it.
    """
    setup_data: dict[str, Any] | None = None
    results: dict[str, str] | None = None
    run_end: str | None = None
    texts: list[str] = []

    for part in parts:
        if part.get("kind") == TEXT_PART:
            texts.append(part["text"])
            continue
        if part.get("kind") != DATA_PART:
            continue
        data = part["data"]
        kind = data.get("kind")
        if kind == RUN_SETUP:
            setup_data = data
        elif kind == TOOL_RESULTS:
            results = {item["call_id"]: item["content"] for item in data["results"]}
        elif kind == RUN_END:
            run_end = data["reason"]

    opening = texts[0] if texts else None
    if setup_data is None:
        return Incoming(setup=None, tool_results=results, user_text=opening, run_end=run_end)

    setup = RunSetup(
        instructions=setup_data["instructions"],
        tools=list(setup_data["tools"]),
        rules=dict(setup_data["rules"]),
        opening=opening,
    )
    return Incoming(setup=setup, tool_results=results, user_text=None, run_end=run_end)


def tool_calls_part(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """`DataPart{kind: tool_calls}`: calls in the OpenAI format, each with its own `id`.

    The order of calls is the execution order (agent-spec.md, section 6.4, rule 2), and the
    platform returns each result by `id`.
    """
    return {"kind": DATA_PART, "data": {"kind": TOOL_CALLS, "calls": calls}}


def agent_note_part(text: str, data: dict[str, Any]) -> dict[str, Any]:
    """`DataPart{kind: agent_note}`: a voluntary self-report (agent-spec.md, section 8).

    Allowed in addition to any reply; it does not break the "one of two" rule.
    """
    return {"kind": DATA_PART, "data": {"kind": AGENT_NOTE, "text": text, "data": data}}


def text_part(text: str) -> dict[str, Any]:
    """`TextPart`: a reply to the benchmark's user simulator."""
    return {"kind": TEXT_PART, "text": text}


def answer_parts(turn: Turn, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parts of the agent's reply; `calls` come with their `id` already assigned.

    A turn is either a batch of calls or a single reply (agent-spec.md, section 6.4, rule 1),
    and `Turn` allows nothing else. The `agent_note` self-report goes as an extra part and does
    not break the rule (agent-spec.md, section 8). Raw parts (`Turn.raw_parts`) never come here:
    the framework sends them as is.
    """
    parts: list[dict[str, Any]] = []
    if turn.calls:
        parts.append(tool_calls_part(calls))
    if turn.text is not None:
        parts.append(text_part(turn.text))
    if turn.note is not None:
        parts.append(agent_note_part(turn.note, {}))
    return parts
