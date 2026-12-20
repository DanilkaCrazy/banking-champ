"""Test implementations of the decision function.

Each form inherits from `Agent` and goes the same way as a real agent: the server knows nothing
about them. Between them they produce every outcome the platform distinguishes at the agent
boundary (agent-spec.md, section 9): a normal turn (`Scripted`), a transport refusal
(`Refusing`), a task failure (`Failing`), silence until `turn_timeout` (`Silent`) and a long
turn with heartbeats (`Slow`).
"""

import threading
import time
from typing import Any

from a2a_agent import Agent, Incoming, TaskState, Turn

FAILURE_TEXT = "The agent could not solve the task"
EXHAUSTED_TEXT = "Nothing more to add."


class Scripted(Agent):
    """Turns from a list, by `task.turn_index`; after the end of the list — a reply."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self._turns = [Turn(**item) for item in script]

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:  # noqa: ARG002 - test form
        """The scripted turn for the current turn index."""
        if task.turn_index < len(self._turns):
            return self._turns[task.turn_index]
        return Turn(text=EXHAUSTED_TEXT)

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""


class Recorded(Agent):
    """Wraps an implementation and records `turn` and `end` calls and the tasks.

    Tasks are kept as objects: the framework drops a closed task, but the dialogue record
    (`TaskState.history`) stays here, and tests read what the platform sent from it.
    """

    def __init__(self, inner: Agent) -> None:
        self.inner = inner
        self.turns: list[str] = []
        self.ends: list[tuple[str, str]] = []
        self.tasks: list[TaskState] = []
        self.turned = threading.Event()
        self._lock = threading.Lock()

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:
        """Record the task and the turn, then delegate."""
        with self._lock:
            self.turns.append(task.id)
            if all(seen is not task for seen in self.tasks):
                self.tasks.append(task)
        self.turned.set()
        return self.inner.turn(task, incoming)

    def end(self, task: TaskState, reason: str) -> None:
        """Record the closing, then delegate."""
        with self._lock:
            self.ends.append((task.id, reason))
        self.inner.end(task, reason)

    def available(self) -> bool:
        """Availability of the wrapped implementation."""
        return self.inner.available()


class Slow(Agent):
    """A scripted turn after a delay."""

    def __init__(self, script: list[dict[str, Any]], delay: float) -> None:
        self._scripted = Scripted(script)
        self._delay = delay

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:
        """Wait, then the scripted turn."""
        time.sleep(self._delay)
        return self._scripted.turn(task, incoming)

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""


class Silent(Agent):
    """Silence: the task stays `working` and the framework keeps sending heartbeats."""

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:  # noqa: ARG002 - test form
        """Stay silent."""
        return Turn(silent=True)

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""


class Refusing(Agent):
    """A transport refusal (503) of every platform message."""

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:  # noqa: ARG002 - test form
        """Never called: the message is refused before a task exists."""
        msg = f"Refusing must not be asked for a turn, but was asked about {task.id}"
        raise AssertionError(msg)

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""

    def available(self) -> bool:
        """Never available."""
        return False


class Failing(Agent):
    """A task failure: the task moves to `failed`."""

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:  # noqa: ARG002 - test form
        """Fail."""
        return Turn(failure=FAILURE_TEXT)

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""


class Numbered(Agent):
    """Three calls per turn, the middle one with its own `id`: the subject is id assignment."""

    def turn(self, task: TaskState, incoming: Incoming) -> Turn:  # noqa: ARG002 - test form
        """Two calls without an `id` around one with an `id`."""
        return Turn(
            calls=[
                {"name": "find_order", "arguments": {"order_id": "A-1001"}},
                {"id": f"own_{task.turn_index}", "name": "find_order", "arguments": {}},
                {"name": "find_order", "arguments": {"order_id": "A-1002"}},
            ]
        )

    def end(self, task: TaskState, reason: str) -> None:
        """Nothing to release."""


class Breaking(Scripted):
    """A scripted agent whose `end` raises."""

    def end(self, task: TaskState, reason: str) -> None:
        """Raise."""
        msg = f"closing task {task.id} with reason {reason} is broken"
        raise RuntimeError(msg)
