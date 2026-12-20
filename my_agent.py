"""Example agent logic — the file you replace.

`MyAgent` is deterministic and makes no model calls; it only shows the shape of a decision
function:

1. On the opening message (`run_setup`) it stores the run's tools and rules and calls the first
   tool, with placeholder arguments built from the tool's JSON schema.
2. On tool results it replies to the user with what the tool returned.
3. On a user reply it answers with a closing phrase.

A real agent sends `incoming.setup.instructions`, the tool schemas and the dialogue so far to a
model and turns the model's answer into a `Turn`. The framework (`a2a_agent/`) handles the
protocol; only this file needs to change.

Rules your turns must follow (agent-spec.md, section 6.4): a turn is either a batch of tool
calls or exactly one reply, never both; reply to the user only if `user_messages` is among
`rules["channels"]`.
"""

import json
import threading
from dataclasses import dataclass
from typing import Any

from a2a_agent import Agent, Incoming, TaskState, Turn

TOOLS_CHANNEL = "tools"
USER_CHANNEL = "user_messages"
"""Values of `rules["channels"]` in `run_setup` (agent-spec.md, section 6.3)."""

PLACEHOLDERS: dict[str, Any] = {
    "string": "",
    "integer": 0,
    "number": 0,
    "boolean": False,
    "array": [],
    "object": {},
}
"""Placeholder argument values by JSON schema type."""

CLOSING_TEXT = "Thank you. Is there anything else I can help you with?"


@dataclass
class Run:
    """What the agent remembers about one run between turns."""

    tools: list[dict[str, Any]]
    channels: list[str]


def placeholder_arguments(tool: dict[str, Any]) -> dict[str, Any]:
    """Arguments for the required parameters of an OpenAI-format tool schema: the schema's
    `default` when present, otherwise a placeholder of the declared type."""
    parameters = tool["function"].get("parameters") or {}
    properties: dict[str, Any] = parameters.get("properties") or {}
    arguments: dict[str, Any] = {}
    for name in parameters.get("required") or []:
        schema = properties.get(name) or {}
        if "default" in schema:
            arguments[name] = schema["default"]
        else:
            arguments[name] = PLACEHOLDERS.get(schema.get("type", "string"), "")
    return arguments


class MyAgent(Agent):
    """Example decision function. Replace with your own."""

    name = "my-agent"
    version = "0.1.0"
    description = "Example agent for Banking Championship"

    def __init__(self) -> None:
        # One object serves every run, possibly concurrently: state is kept per task id.
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:
        """The next turn."""
        if incoming.setup is not None:
            run = Run(
                tools=incoming.setup.tools,
                channels=list(incoming.setup.rules.get("channels", [])),
            )
            with self._lock:
                self._runs[task.id] = run
            return self._open(run)

        with self._lock:
            run = self._runs[task.id]
        if incoming.tool_results is not None:
            return self._report(run, incoming.tool_results)
        return self._reply(run)

    def end(self, task: TaskState, reason: str) -> None:  # noqa: ARG002 - nothing to report
        """Forget the run."""
        with self._lock:
            self._runs.pop(task.id, None)

    def _open(self, run: Run) -> Turn:
        """First turn: call the first tool if tools are allowed, otherwise greet the user."""
        if run.tools and TOOLS_CHANNEL in run.channels:
            tool = run.tools[0]
            call = {"name": tool["function"]["name"], "arguments": placeholder_arguments(tool)}
            return Turn(calls=[call], note="calling the first tool to look around")
        return self._reply(run)

    def _report(self, run: Run, results: dict[str, str]) -> Turn:
        """After tool results: tell the user what came back."""
        if USER_CHANNEL not in run.channels:
            # A tools-only benchmark expects more tool calls; this example has nothing to add.
            return Turn(failure="the example agent has no further tool calls to make")
        summary = json.dumps(results, ensure_ascii=False)
        return Turn(text=f"Here is what I found: {summary}")

    def _reply(self, run: Run) -> Turn:
        """A reply to the user, if the run allows one."""
        if USER_CHANNEL not in run.channels:
            return Turn(failure="the example agent cannot reply: no user channel in this run")
        return Turn(text=CLOSING_TEXT)
