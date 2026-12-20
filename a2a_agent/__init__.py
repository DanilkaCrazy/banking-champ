"""A2A agent framework for the evaluation platform.

The endpoint the platform talks to: the agent card at the standard path, JSON-RPC 2.0 over
HTTP/1.1 with a persistent connection, each turn streamed with `message/stream` and heartbeats,
and the `datapart-tools@v2` exchange convention.

The package imports nothing from the platform and has no dependencies beyond the standard
library: the only link between an agent and the platform is the exchange convention.

How to plug in your agent
-------------------------

The server, tasks, card and convention are the framework; the behaviour of an agent is one
decision function, a class inheriting from `Agent` (`agent.py`). Replace `MyAgent` in
`my_agent.py`, or put your module anywhere on `sys.path` and run
`python -m a2a_agent --agent your_module:YourAgent` — the class is built without arguments.

`turn(task, incoming)` receives the task state (`TaskState`; mostly `id`, `history`,
`turn_index` and `state`) and the parsed platform message (`Incoming`: `setup` with
instructions, tool schemas and rules in the first message, `tool_results` by `call_id`,
`user_text` — the user simulator's reply; `run_end` never reaches `turn`, the run end arrives in
`end`). `task.history` is the agent's own dialogue record: the platform sends only the results
of the previous turn, and history is not exchanged (agent-spec.md, section 6.1). `turn` runs in
a background thread and may take long; the framework keeps the stream open and sends heartbeats
meanwhile, then sends the turn as the final event. A turn longer than the installation's
`turn_timeout` is cancelled by the platform.

`turn` returns a `Turn`: a batch of tool calls, a reply, a task failure (`failure`), silence
(`silent`) or raw parts. `end(task, reason)` is called exactly once when the task closes: the
platform's reason (`done`, `max_turns`, `run_timeout`), cancellation (`canceled`, may arrive
mid-turn — check `task.state`), failure (`failed`) or cleanup of an abandoned task
(`abandoned`). The framework forgets a closed task at once; keep your own state by `task.id`
and release it in `end`. `available()` is optional: False makes the platform see a transport
error.
"""

from a2a_agent.agent import (
    ABANDONED,
    CANCELED,
    DONE,
    FAILED,
    MAX_TURNS,
    REASONS,
    RUN_TIMEOUT,
    Agent,
    Turn,
)
from a2a_agent.card import CONVENTION, agent_card
from a2a_agent.convention import (
    Incoming,
    RunSetup,
    agent_note_part,
    answer_parts,
    parse_incoming,
    text_part,
    tool_calls_part,
)
from a2a_agent.server import (
    A2A_PATH,
    CARD_PATH,
    HEARTBEAT_INTERVAL,
    IDLE_TIMEOUT,
    AgentService,
    JsonRpcError,
    TaskState,
    build_server,
)

__all__ = [
    "A2A_PATH",
    "ABANDONED",
    "CANCELED",
    "CARD_PATH",
    "CONVENTION",
    "DONE",
    "FAILED",
    "HEARTBEAT_INTERVAL",
    "IDLE_TIMEOUT",
    "MAX_TURNS",
    "REASONS",
    "RUN_TIMEOUT",
    "Agent",
    "AgentService",
    "Incoming",
    "JsonRpcError",
    "RunSetup",
    "TaskState",
    "Turn",
    "agent_card",
    "agent_note_part",
    "answer_parts",
    "build_server",
    "parse_incoming",
    "text_part",
    "tool_calls_part",
]
