"""The A2A server: JSON-RPC 2.0 over HTTP/1.1, the turn stream, and A2A task states.

Specification: agent-spec.md, section 3 (protocol terms and task states), section 4 (participant
requirements: `message/stream` and `tasks/cancel`, a persistent connection, several concurrent
runs), section 6.1 (one run is one task and one context; history is not exchanged), section 6.3
(turn transport, heartbeat, the final message), section 7 (`traceparent` is optional for the
participant), section 11 (out of scope: push notifications, `tasks/resubscribe`, `FilePart`).

The server holds no behaviour: a turn is produced by the decision function (`agent.Agent`),
which the server calls in a background thread. For `message/stream` the server keeps the
response open and, until the turn is ready, sends a heartbeat every `heartbeat_interval` — a
`status-update` event in state `working`; the ready turn goes out as the final `input-required`
event.

**Responses never carry history.** `TaskState.history` is the dialogue record for the decision
function; stream events carry only the current turn, and the task object carries history of the
requested length (empty by default). A closed task is dropped from memory at once: after
`run_end` and `tasks/cancel` the platform no longer addresses it, and a long-lived process must
not accumulate closed tasks.

The server uses only the standard library, so the template has no runtime dependencies and you
are free to rewrite any part of it.
"""

import json
import threading
import time
import traceback
from collections.abc import Generator
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

from a2a_agent import agent as reasons
from a2a_agent.agent import Agent, Turn
from a2a_agent.card import agent_card
from a2a_agent.convention import ROLE_AGENT, Incoming, answer_parts, parse_incoming

A2A_PATH = "/a2a"
"""The single JSON-RPC endpoint (agent-spec.md, section 4, requirement 1)."""

CARD_PATH = "/.well-known/agent-card.json"
"""The standard agent card path (agent-spec.md, section 3)."""

JSON_CONTENT_TYPE = "application/json; charset=utf-8"
TEXT_CONTENT_TYPE = "text/plain; charset=utf-8"
EVENT_STREAM_CONTENT_TYPE = "text/event-stream"

JSONRPC_VERSION = "2.0"

MESSAGE_STREAM = "message/stream"
MESSAGE_SEND = "message/send"
TASKS_GET = "tasks/get"
TASKS_CANCEL = "tasks/cancel"
"""The four A2A methods implemented here. The platform with `datapart-tools@v2` uses
`message/stream` and `tasks/cancel`; `message/send` and `tasks/get` remain protocol methods and
answer with a task object without history."""

PARSE_ERROR = -32700
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
"""JSON-RPC error codes. Their purpose is to never leave the platform without an answer, even
on a defect of the server itself."""

SUBMITTED = "submitted"
WORKING = "working"
INPUT_REQUIRED = "input-required"
COMPLETED = "completed"
FAILED = "failed"
CANCELED = "canceled"
"""A2A task states (agent-spec.md, section 3). A task lives for the whole run and each turn
goes out as the final stream event, so `input-required` means "turn delivered, waiting for the
next platform message"."""

CLOSED_STATES = frozenset({COMPLETED, FAILED, CANCELED})
"""States a task does not leave: messages outside an active task are refused
(agent-spec.md, section 6.1)."""

CLOSING_STATE = {
    reasons.DONE: COMPLETED,
    reasons.MAX_TURNS: COMPLETED,
    reasons.RUN_TIMEOUT: COMPLETED,
    reasons.CANCELED: CANCELED,
    reasons.FAILED: FAILED,
    reasons.ABANDONED: CANCELED,
}
"""The state a task closes in, by closing reason. An abandoned task closes as canceled: the
platform no longer writes to it, and it was not a failure of the agent."""

IDLE_TIMEOUT = 900.0
"""Seconds without platform messages after which a task is abandoned. After an `agent_error`
without cancellation the platform no longer writes to the task, and without a sweeper a
long-lived process would accumulate open tasks and their state."""

SWEEP_INTERVAL = 5.0
"""Period of the abandoned-task sweeper, seconds."""

HEARTBEAT_INTERVAL = 5.0
"""Heartbeat period on the turn stream, seconds: the agent must send one at least every 5 s
(agent-spec.md, section 6.3)."""

TRACEPARENT_HEADER = "traceparent"
REFUSAL_TEXT = "The agent endpoint is temporarily unavailable"

STREAM_BROKEN = (BrokenPipeError, ConnectionResetError)
"""The stream write failed: the platform closed the connection (turn limit, silence, run
timeout). The task is left as is — cancellation or the sweeper closes it."""


class JsonRpcError(Exception):
    """A protocol error answered with an error envelope rather than a server crash.

    This is a system boundary: a bad request came from outside, and the answer to it is part of
    the protocol. The platform tells a protocol error from an unreachable endpoint
    (agent-spec.md, section 9), so it must get an answer.
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class TaskState:
    """The state of one A2A task, i.e. one run.

    Task and context ids come from a counter rather than randomness: predictable ids make logs
    easier to compare.
    """

    id: str
    context_id: str
    state: str
    history: list[dict[str, Any]] = field(default_factory=list)
    """Dialogue record **for the decision function**: messages of both roles in exchange order.
    It never goes into responses (agent-spec.md, section 6.1) — neither in events nor in task
    objects beyond the requested length."""

    turn_index: int = 0
    """How many turns the agent has delivered."""

    call_counter: int = 0
    """Run-wide counter of ids the framework assigns to tool calls."""

    last_message_at: float = 0.0
    """`time.monotonic()` of the last platform message; the sweeper uses it."""

    ended: bool = False
    """`Agent.end` has been called for the task."""

    reply: dict[str, Any] | None = None
    """The agent message of the current turn — the content of the final `input-required`
    event."""

    ready: threading.Event = field(default_factory=threading.Event)
    """The turn is ready or the task is closed: the stream stops sending heartbeats."""


def task_object(task: TaskState, history_length: int = 0) -> dict[str, Any]:
    """A `Task` object (`kind: task`) for `message/send`, `tasks/get`, `tasks/cancel`.

    History is the last `history_length` messages, empty by default: history is not exchanged
    (agent-spec.md, section 6.1). It is returned as a copy because the server serves several
    runs at once (section 4, requirement 6).
    """
    return {
        "id": task.id,
        "contextId": task.context_id,
        "kind": "task",
        "status": {"state": task.state},
        "history": list(task.history[-history_length:]) if history_length > 0 else [],
    }


def status_event(task: TaskState, *, final: bool) -> dict[str, Any]:
    """A `TaskStatusUpdateEvent` of the turn stream; the message is the agent turn when the
    state is `input-required`."""
    status: dict[str, Any] = {"state": task.state}
    if task.state == INPUT_REQUIRED and task.reply is not None:
        status["message"] = task.reply
    return {
        "taskId": task.id,
        "contextId": task.context_id,
        "kind": "status-update",
        "status": status,
        "final": final,
    }


class AgentService:
    """The framework on the A2A wire: run tasks, counters, calls to the decision function.

    One lock per service, taken by request handlers, turn threads, and the sweeper. The
    decision function itself runs outside the lock: it may take long, and the heartbeat stream
    and `tasks/cancel` of the same task must keep answering meanwhile. The framework does not
    judge run outcomes: the platform classifies them.
    """

    def __init__(
        self,
        agent: Agent,
        *,
        idle_timeout: float = IDLE_TIMEOUT,
        heartbeat_interval: float = HEARTBEAT_INTERVAL,
        public_url: str | None = None,
    ) -> None:
        self._agent = agent
        self._idle_timeout = idle_timeout
        self._heartbeat_interval = heartbeat_interval
        self._public_url = public_url
        self._tasks: dict[str, TaskState] = {}
        self._counter = 0
        self._lock = threading.Lock()

    def card(self, host: str) -> dict[str, Any]:
        """The agent card. Its `url` is `public_url` when given, otherwise derived from the
        `Host` header of the request."""
        return agent_card(self._public_url or f"http://{host}{A2A_PATH}", self._agent)

    def refuses_transport(self, method: str | None) -> bool:
        """Refuse at the transport level rather than with a JSON-RPC error, when the
        implementation is unavailable.

        The difference matters: a transport error is recorded as `agent_error` of subtype
        `agent_unreachable`, a protocol error is not (agent-spec.md, section 9). Asked only for
        platform messages: cancelling a started task still goes through.
        """
        return method in (MESSAGE_STREAM, MESSAGE_SEND) and not self._agent.available()

    def dispatch(
        self, method: str | None, params: dict[str, Any], traceparent: str | None
    ) -> dict[str, Any]:
        """Run a JSON-RPC method answered with a single body and return the task object."""
        if method == MESSAGE_SEND:
            return self.message_send(params, traceparent)
        if method == TASKS_GET:
            return self.tasks_get(params)
        if method == TASKS_CANCEL:
            return self.tasks_cancel(params)
        msg = f"Method {method!r} is not implemented by this endpoint"
        raise JsonRpcError(METHOD_NOT_FOUND, msg)

    def message_stream(
        self, params: dict[str, Any], traceparent: str | None
    ) -> Generator[dict[str, Any]]:
        """Stream events for one platform message (agent-spec.md, section 6.3).

        The message is accepted **immediately**, before the first event: a parameter error
        (closed or unknown task) must go out as a JSON envelope before the stream. Under the
        lock: the task by `message.taskId` (a new one without it), the history entry, `ready`
        cleared, state `working`, the turn started in a background thread. Then, outside the
        lock, the stream sends a heartbeat every `heartbeat_interval` until the turn is ready,
        and the final event: `input-required` with the turn, `failed`, or `canceled`. The final
        message (`run_end`) closes the task and yields a single final `completed` event.
        """
        task, incoming = self._accept(params, traceparent)
        if incoming.run_end is not None:
            self._close(task, incoming.run_end)
            return self._closing(task)
        return self._turn_events(task)

    def message_send(self, params: dict[str, Any], traceparent: str | None) -> dict[str, Any]:
        """Accept a platform message and answer with the task without history (A2A method).

        The turn runs in a background thread, as with the stream; it is never part of the
        answer. The final message (`run_end`) closes the task.
        """
        task, incoming = self._accept(params, traceparent)
        if incoming.run_end is not None:
            self._close(task, incoming.run_end)
        with self._lock:
            return task_object(task)

    def tasks_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """The task object with history of length `historyLength` (empty by default)."""
        length = params.get("historyLength", 0)
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            msg = f"historyLength must be a non-negative integer, not {length!r}"
            raise JsonRpcError(INVALID_PARAMS, msg)
        with self._lock:
            return task_object(self._task(params.get("id")), length)

    def tasks_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        """Cancel a task: the platform does so when `run_timeout` or `turn_timeout` runs out in
        the middle of a turn.

        The implementation learns about it from `end` at once, without waiting for the turn to
        finish; the turn stream yields the final `canceled` event. The task is dropped, and a
        late cancellation of it is `INVALID_PARAMS` "unknown task".
        """
        with self._lock:
            task = self._task(params.get("id"))
        self._close(task, reasons.CANCELED)
        with self._lock:
            return task_object(task)

    def tasks_held(self) -> int:
        """How many tasks are held in memory."""
        with self._lock:
            return len(self._tasks)

    def sweep(self, now: float) -> list[str]:
        """Close tasks without platform messages for longer than `idle_timeout`; return their
        ids. Closed tasks are not held, so the closing reason is always `ABANDONED`."""
        with self._lock:
            idle = [
                task
                for task in self._tasks.values()
                if now - task.last_message_at > self._idle_timeout
            ]
        for task in idle:
            self._close(task, reasons.ABANDONED)
        return [task.id for task in idle]

    def _accept(
        self, params: dict[str, Any], traceparent: str | None
    ) -> tuple[TaskState, Incoming]:
        """Accept a platform message into its task; unless it ends the run, start the turn.

        The `traceparent` header is stored in the history next to the message and not used
        otherwise: the participant may ignore it (agent-spec.md, section 7).
        """
        message = dict(params["message"])
        if traceparent is not None:
            message[TRACEPARENT_HEADER] = traceparent
        incoming = parse_incoming(message["parts"])
        with self._lock:
            task = self._task_for_send(message.get("taskId"))
            task.history.append(message)
            task.last_message_at = time.monotonic()
            if incoming.run_end is None:
                task.state = WORKING
                task.reply = None
                task.ready.clear()
                threading.Thread(target=self._produce, args=(task, incoming), daemon=True).start()
        return task, incoming

    def _turn_events(self, task: TaskState) -> Generator[dict[str, Any]]:
        """Heartbeats until the turn is ready, then the final event.

        Readiness is re-checked under the lock: the turn may become ready between the wait
        timing out and the lock being taken, and a heartbeat built then would carry
        `input-required` instead of `working`. `ready` is set under the same lock as the state
        (`_apply`, `_close`), so under the lock "not ready" means "`working`".
        """
        while not task.ready.wait(self._heartbeat_interval):
            with self._lock:
                if task.ready.is_set():
                    break
                heartbeat = status_event(task, final=False)
            yield heartbeat
        with self._lock:
            final = status_event(task, final=True)
        yield final

    def _closing(self, task: TaskState) -> Generator[dict[str, Any]]:
        """A single final event of a closed task — the answer to `run_end`."""
        with self._lock:
            final = status_event(task, final=True)
        yield final

    def _produce(self, task: TaskState, incoming: Incoming) -> None:
        """The turn in a background thread: decision function outside the lock, result applied
        under it.

        A result returned after the task has closed for any reason is discarded: the platform
        no longer waits for it. Silence (`Turn.silent`) does nothing: the stream keeps sending
        heartbeats until the platform cancels the turn after `turn_timeout`.
        """
        turn = self._agent.turn(task, incoming)
        with self._lock:
            if task.state in CLOSED_STATES:
                return
            if turn.silent:
                return
            if turn.failure is None:
                self._apply(task, turn)
                return
        self._close(task, reasons.FAILED)

    def _apply(self, task: TaskState, turn: Turn) -> None:
        """Put the agent reply into the current stream and the history; called under the lock.

        A call without an `id` gets `call_N` from the task counter: ids belong to the protocol,
        and the platform returns each result by them.
        """
        if turn.raw_parts is not None:
            parts = list(turn.raw_parts)
        else:
            calls: list[dict[str, Any]] = []
            for call in turn.calls:
                call_id = call.get("id")
                if call_id is None:
                    task.call_counter += 1
                    call_id = f"call_{task.call_counter}"
                calls.append({"id": call_id, "name": call["name"], "arguments": call["arguments"]})
            parts = answer_parts(turn, calls)
        task.reply = {
            "kind": "message",
            "role": ROLE_AGENT,
            "messageId": uuid4().hex,
            "taskId": task.id,
            "contextId": task.context_id,
            "parts": parts,
        }
        task.history.append(task.reply)
        task.turn_index += 1
        task.state = INPUT_REQUIRED
        task.ready.set()

    def _close(self, task: TaskState, reason: str) -> None:
        """Close the task, drop it, and tell the implementation — exactly once per task.

        State, the `ended` flag and removal happen under the lock and **at once**: after
        `run_end` and `tasks/cancel` the platform does not address the task, and a late request
        gets `INVALID_PARAMS` "unknown task". `ready` is set so that the stream yields its final
        event. `end` is called outside the lock: the implementation may take long there. An
        exception from `end` is printed and does not change the answer: the task is closed
        already.
        """
        with self._lock:
            if task.ended:
                return
            task.state = CLOSING_STATE[reason]
            task.ended = True
            del self._tasks[task.id]
            task.ready.set()
        try:
            self._agent.end(task, reason)
        except Exception:  # noqa: BLE001 - see the docstring: the task is already closed
            traceback.print_exc()

    def _task_for_send(self, task_id: Any) -> TaskState:
        """The task a platform message is addressed to; called under the lock.

        A closed task is dropped, so a message to it gets the same refusal as one to an unknown
        task.
        """
        if task_id is None:
            return self._new_task()
        return self._task(task_id)

    def _task(self, task_id: Any) -> TaskState:
        """The task by id; an unknown id is a parameter error, not a crash."""
        task = self._tasks.get(task_id) if isinstance(task_id, str) else None
        if task is None:
            msg = (
                f"Task {task_id!r} is unknown to this endpoint: closed tasks are not kept, "
                f"messages outside an active task are not accepted"
            )
            raise JsonRpcError(INVALID_PARAMS, msg)
        return task

    def _new_task(self) -> TaskState:
        """Start the task of a new run: one run is one task and one context. Called under the
        lock."""
        self._counter += 1
        number = self._counter
        task = TaskState(id=f"task_{number}", context_id=f"ctx_{number}", state=SUBMITTED)
        self._tasks[task.id] = task
        return task


class _Handler(BaseHTTPRequestHandler):
    """HTTP wrapper over `AgentService`: routing, the JSON-RPC envelope, status codes, the
    stream.

    **The connection is persistent (HTTP/1.1)**, as the endpoint must support it
    (agent-spec.md, section 4, requirement 1). The standard library needs an exact
    `Content-Length` on every single-body response, which `_send` provides; the stream goes in
    chunks (`Transfer-Encoding: chunked`) and ends with a zero chunk. The request body is read
    even for unknown paths — otherwise its rest would become the start of the next request.
    `ThreadingHTTPServer` gives a thread per connection: a turn stream blocks its handler, and
    concurrency is bounded by the number of connections.
    """

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    """`TCP_NODELAY`: a response goes out in two writes (headers and body), and without the flag
    the second segment waits for the client's delayed ACK on a persistent connection (~40 ms per
    response on Linux)."""

    def __init__(self, service: AgentService, *args: Any, **kwargs: Any) -> None:
        self._service = service
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        """The agent card: the only GET endpoint."""
        if self.path != CARD_PATH:
            self._not_found()
            return
        card = self._service.card(self.headers.get("Host", ""))
        self._send(HTTPStatus.OK, JSON_CONTENT_TYPE, dump(card))

    def do_POST(self) -> None:
        """The single A2A endpoint: a JSON-RPC envelope in, an envelope or a stream out.

        A defect of the server itself becomes error `-32603` rather than a dropped exchange.
        A transport refusal belongs to `Agent.available` and must not be mixed with an
        internal defect: the platform classifies them differently (agent-spec.md, section 9).
        A JSON-RPC error before the first stream event goes out as a JSON envelope.
        """
        if self.path != A2A_PATH:
            self._read_raw()
            self._not_found()
            return
        try:
            request = self._read_request()
        except (TypeError, ValueError) as error:
            self._error(None, PARSE_ERROR, f"Request body does not parse: {error}")
            return

        method = request.get("method")
        request_id = request.get("id")
        if self._service.refuses_transport(method):
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, TEXT_CONTENT_TYPE, REFUSAL_TEXT)
            return

        traceparent = self.headers.get(TRACEPARENT_HEADER)
        params = request.get("params") or {}
        try:
            if method == MESSAGE_STREAM:
                events = self._service.message_stream(params, traceparent)
            else:
                result = self._service.dispatch(method, params, traceparent)
        except JsonRpcError as error:
            self._error(request_id, error.code, str(error))
            return
        except Exception as error:  # noqa: BLE001 - see the docstring: an answer, not silence
            traceback.print_exc()
            self._error(request_id, INTERNAL_ERROR, f"{type(error).__name__}: {error}")
            return
        if method == MESSAGE_STREAM:
            self._stream(request_id, events)
            return
        envelope = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}
        self._send(HTTPStatus.OK, JSON_CONTENT_TYPE, dump(envelope))

    def log_message(self, format: str, *args: Any) -> None:
        """No access log: the platform records the exchange, and stdout carries the port."""

    def _read_request(self) -> dict[str, Any]:
        """Parse the request body; an empty or unparsable body is a parse error."""
        raw = self._read_raw()
        if not raw:
            msg = "empty request body"
            raise ValueError(msg)
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            msg = f"the JSON-RPC envelope is not an object but {type(payload).__name__}"
            raise TypeError(msg)
        return payload

    def _read_raw(self) -> bytes:
        """Read the request body exactly by `Content-Length`."""
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _stream(self, request_id: Any, events: Generator[dict[str, Any]]) -> None:
        """The event stream: each event is one `data: <JSON-RPC envelope>` chunk followed by an
        empty line.

        A failed write means the platform closed the connection: the generator is closed, the
        connection is no longer used (`close_connection`), the task is left as is.
        """
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", EVENT_STREAM_CONTENT_TYPE)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for event in events:
                envelope = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": event}
                self._chunk(f"data: {dump(envelope)}\n\n".encode())
            self.wfile.write(b"0\r\n\r\n")
        except STREAM_BROKEN:
            self.close_connection = True
        finally:
            events.close()

    def _chunk(self, data: bytes) -> None:
        """One `Transfer-Encoding: chunked` chunk: length, data, chunk end."""
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")

    def _error(self, request_id: Any, code: int, message: str) -> None:
        """Answer with a JSON-RPC error envelope; the HTTP status stays 200."""
        envelope = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "error": {"code": code, "message": message},
        }
        self._send(HTTPStatus.OK, JSON_CONTENT_TYPE, dump(envelope))

    def _not_found(self) -> None:
        """An endpoint the server does not have."""
        self._send(HTTPStatus.NOT_FOUND, TEXT_CONTENT_TYPE, f"No endpoint {self.path}")

    def _send(self, status: HTTPStatus, content_type: str, text: str) -> None:
        """Send a single-body response with an exact length: required for persistence."""
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def dump(payload: dict[str, Any]) -> str:
    """Serialise a response body. No newlines in the output, so an SSE event stays one line."""
    return json.dumps(payload, ensure_ascii=False)


def build_server(service: AgentService, port: int, host: str = "") -> ThreadingHTTPServer:
    """Create the server. Port 0 means "let the system pick a free one"; an empty host means
    all interfaces.

    The server is threaded: the endpoint must serve several runs at once (agent-spec.md,
    section 4, requirement 6).
    """
    return ThreadingHTTPServer((host, port), partial(_Handler, service))


def start_sweeper(service: AgentService, interval: float = SWEEP_INTERVAL) -> threading.Thread:
    """A daemon thread that calls `service.sweep(time.monotonic())` every `interval` seconds.

    It lives as long as the process does and needs no stopping.
    """

    def sweeping() -> None:
        while True:
            time.sleep(interval)
            service.sweep(time.monotonic())

    thread = threading.Thread(target=sweeping, daemon=True, name="a2a-agent-sweeper")
    thread.start()
    return thread
