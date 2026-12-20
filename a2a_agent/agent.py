"""The decision function of an agent: the part you write. Everything else is the framework.

The server, tasks, agent card and exchange convention belong to the framework (`server.py`,
`card.py`, `convention.py`); the behaviour of an agent is an implementation of the `Agent`
protocol below. The example implementation is `MyAgent` in `my_agent.py`.

The agent receives one message per turn. The server calls `end` when the task closes.
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    # Annotations only: `server.py` imports this module, and importing it back at runtime
    # would create a cycle.
    from a2a_agent.convention import Incoming
    from a2a_agent.server import TaskState

DONE = "done"
MAX_TURNS = "max_turns"
RUN_TIMEOUT = "run_timeout"
"""Reasons set by the platform: the value of `run_end` (agent-spec.md, section 6.3)."""

CANCELED = "canceled"
FAILED = "failed"
ABANDONED = "abandoned"
"""Reasons set by the framework: `tasks/cancel`, a `failure` turn, the sweeper of abandoned
tasks."""

REASONS = (DONE, MAX_TURNS, RUN_TIMEOUT, CANCELED, FAILED, ABANDONED)
"""Every reason the framework passes to `Agent.end`."""


@dataclass(frozen=True)
class Turn:
    """One turn of the agent: exactly one of a batch of tool calls, a reply, a task failure,
    silence, or raw parts.

    A self-report `note` may accompany tool calls and a reply (agent-spec.md, section 8). A
    call without an `id` gets `call_N` from a per-task counter; a call with its own `id`
    keeps it.
    """

    calls: list[dict[str, Any]] = field(default_factory=list)
    """Tool calls `{name, arguments, id?}` in execution order."""

    text: str | None = None
    """A reply to the user (the benchmark's user simulator)."""

    note: str | None = None
    """An `agent_note` self-report sent as an extra part."""

    failure: str | None = None
    """Task failure: the framework moves the task to `failed` and calls `end(task, FAILED)`."""

    silent: bool = False
    """Silence: the task stays `working`, the framework keeps sending heartbeats, and the
    platform cancels the turn after its `turn_timeout`."""

    raw_parts: list[dict[str, Any]] | None = None
    """Message parts sent as is, bypassing assembly. An escape hatch for non-standard
    extensions: the framework does not check these parts against the convention."""

    def __post_init__(self) -> None:
        """Exactly one kind: two at once is ambiguous, none is not a turn."""
        kinds = [
            name
            for name, present in (
                ("calls", bool(self.calls)),
                ("text", self.text is not None),
                ("failure", self.failure is not None),
                ("silent", self.silent),
                ("raw_parts", self.raw_parts is not None),
            )
            if present
        ]
        if len(kinds) != 1:
            msg = f"Agent turn: exactly one kind of five is required, got {kinds or 'none'}"
            raise ValueError(msg)
        if self.note is not None and kinds[0] not in {"calls", "text"}:
            msg = f"Agent turn: a note is allowed with calls or a reply, not with {kinds[0]}"
            raise ValueError(msg)


class Agent(Protocol):
    """The part you write. Everything else is the framework.

    Implementations inherit from `Agent` explicitly. The class attributes below fill the agent
    card; override them in your class.
    """

    name: str = "my-agent"
    """Agent name in the card. It does not establish identity: the commit in the registration
    manifest (`setup.harness.git_commit`) does."""

    version: str = "0.1.0"
    """Agent version in the card. Yours to manage; the platform does not check it."""

    description: str = "Banking Championship agent"
    """Agent description in the card."""

    @abstractmethod
    def turn(self, task: "TaskState", incoming: "Incoming") -> Turn:
        """The next turn given the task state and the parsed platform message.

        `task.history` is the agent's own record of the dialogue: messages of both roles in
        exchange order; the platform neither receives nor sends history (agent-spec.md,
        section 6.1). Called from a background thread; it may take long — the framework keeps
        sending heartbeats meanwhile — and may check `task.state`: a cancellation
        (`tasks/cancel`) can arrive while the turn is still running, and a turn returned after
        the task has closed is discarded.
        """

    @abstractmethod
    def end(self, task: "TaskState", reason: str) -> None:
        """The task has closed; the reason is one of `REASONS`. Called exactly once per task.

        May arrive while `turn` of the same task is still running: the framework does not
        serialise the two. The framework forgets a closed task immediately; an implementation
        that keeps its own state by `task.id` releases it here.
        """

    def available(self) -> bool:
        """Whether the endpoint accepts platform messages (`message/stream`) right now.

        True by default; False answers with a transport error 503, which the platform records
        as `agent_error` of subtype `agent_unreachable` (agent-spec.md, section 9).
        """
        return True
