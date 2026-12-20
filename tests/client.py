"""Test harness: what the platform does on its side of the protocol.

The server is exercised over real HTTP with `http.client` and hand-built convention messages.
"""

import json
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import partial
from http.client import HTTPConnection, HTTPResponse
from http.server import ThreadingHTTPServer
from typing import Any

from forms import Scripted

from a2a_agent import A2A_PATH, IDLE_TIMEOUT, Agent, AgentService, TaskState, build_server
from a2a_agent.convention import DATA_PART, ROLE_AGENT, TEXT_PART, TOOL_CALLS
from a2a_agent.server import JSONRPC_VERSION, MESSAGE_STREAM

SCRIPT: list[dict[str, Any]] = [
    {"calls": [{"name": "find_order", "arguments": {"order_id": "A-1001"}}]},
    {
        "calls": [{"name": "extend_storage", "arguments": {"order_id": "A-1001", "days": 3}}],
        "note": "extending storage",
    },
    {"text": "Done, the storage period is extended"},
]
"""Scripted turns: the domain belongs to the test, not to the framework."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_order",
            "description": "Find an order by its number",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]

RULES: dict[str, Any] = {
    "max_turns": 30,
    "run_timeout": "600s",
    "channels": ["tools", "user_messages"],
    "parallel_tool_calls": "allow",
}

OPENING = "Hello! Is order A-1001 still with you?"
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

WAIT = 5.0
"""Upper bound for waits in tests, seconds; a working server never reaches it."""

BEAT = 0.05
"""Heartbeat period in tests, seconds: the default (5 s) is longer than a test."""

TASK_FIELDS = {"id", "contextId", "kind", "status", "history"}
"""Fields of the task object in `message/send`, `tasks/get`, `tasks/cancel` answers."""


def count_connections(server: ThreadingHTTPServer) -> list[int]:
    """A one-element counter of accepted connections (not requests)."""
    counter = [0]
    process = server.process_request

    def counting(request: Any, client_address: Any) -> None:
        counter[0] += 1
        process(request, client_address)

    server.process_request = counting  # type: ignore[method-assign]
    return counter


def accepted_sockets(server: ThreadingHTTPServer) -> list[Any]:
    """Sockets accepted by the server, in order."""
    accepted: list[Any] = []
    process = server.process_request

    def recording(request: Any, client_address: Any) -> None:
        accepted.append(request)
        process(request, client_address)

    server.process_request = recording  # type: ignore[method-assign]
    return accepted


@contextmanager
def serving_service(
    agent: Agent | None = None,
    *,
    idle_timeout: float = IDLE_TIMEOUT,
    heartbeat_interval: float = BEAT,
    public_url: str | None = None,
) -> Iterator[tuple[int, AgentService, list[int]]]:
    """Start the server on a free port; yield the port, the service and a connection counter."""
    service = AgentService(
        Scripted(SCRIPT) if agent is None else agent,
        idle_timeout=idle_timeout,
        heartbeat_interval=heartbeat_interval,
        public_url=public_url,
    )
    with build_server(service, 0, "127.0.0.1") as server:
        counter = count_connections(server)
        # Frequent polling keeps `shutdown` fast: the default half a second per test adds up.
        thread = threading.Thread(target=partial(server.serve_forever, 0.02), daemon=True)
        thread.start()
        try:
            yield server.server_address[1], service, counter
        finally:
            server.shutdown()
            thread.join(timeout=5)


@contextmanager
def serving(agent: Agent | None = None, *, idle_timeout: float = IDLE_TIMEOUT) -> Iterator[int]:
    """Start the server on a free port and yield the port."""
    with serving_service(agent, idle_timeout=idle_timeout) as (port, _, _):
        yield port


def body_of(response: HTTPResponse) -> Any:
    """Response body: parsed JSON or text."""
    text = response.read().decode("utf-8")
    content_type = response.getheader("Content-Type") or ""
    return json.loads(text) if content_type.startswith("application/json") else text


def get(port: int, path: str) -> tuple[int, Any]:
    """A plain GET."""
    with closing(HTTPConnection("127.0.0.1", port)) as connection:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, body_of(response)


def envelope_of(method: str, params: dict[str, Any] | None = None) -> bytes:
    """A JSON-RPC 2.0 request envelope."""
    envelope = {
        "jsonrpc": JSONRPC_VERSION,
        "id": 1,
        "method": method,
        "params": params if params is not None else {},
    }
    return json.dumps(envelope, ensure_ascii=False).encode("utf-8")


def post_on(
    connection: HTTPConnection, body: bytes, headers: dict[str, str] | None = None
) -> tuple[int, str, str]:
    """One exchange on the A2A endpoint over a given connection: status, content type, body."""
    sent = {"Content-Type": "application/json", **(headers or {})}
    connection.request("POST", A2A_PATH, body=body, headers=sent)
    response = connection.getresponse()
    return response.status, response.getheader("Content-Type") or "", response.read().decode()


def post(port: int, body: bytes, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    """One exchange on the A2A endpoint: bytes in, parsed body out."""
    with closing(HTTPConnection("127.0.0.1", port)) as connection:
        status, content_type, text = post_on(connection, body, headers)
    return status, json.loads(text) if content_type.startswith("application/json") else text


def rpc(
    port: int,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    traceparent: str | None = None,
) -> tuple[int, Any]:
    """A JSON-RPC request answered with a single body."""
    headers = {"traceparent": traceparent} if traceparent is not None else None
    return post(port, envelope_of(method, params), headers)


def task_of(port: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """A successful single-body call: envelope checked, task object returned."""
    status, payload = rpc(port, method, params)
    assert status == 200, payload
    assert payload["jsonrpc"] == JSONRPC_VERSION
    assert "error" not in payload, payload
    result: dict[str, Any] = payload["result"]
    assert set(result) == TASK_FIELDS
    return result


def events_of(text: str) -> list[dict[str, Any]]:
    """SSE stream events: the `result` of each `data:` envelope, in order."""
    events: list[dict[str, Any]] = []
    for line in text.split("\n"):
        if not line.startswith("data: "):
            assert line == "", f"a non-event line in the stream: {line!r}"
            continue
        envelope = json.loads(line.removeprefix("data: "))
        assert (envelope["jsonrpc"], envelope["id"]) == (JSONRPC_VERSION, 1)
        events.append(envelope["result"])
    return events


def stream_on(
    connection: HTTPConnection, params: dict[str, Any], *, traceparent: str | None = None
) -> list[dict[str, Any]]:
    """`message/stream` over a given connection: read the stream to its end."""
    headers = {"traceparent": traceparent} if traceparent is not None else None
    status, content_type, text = post_on(connection, envelope_of(MESSAGE_STREAM, params), headers)
    assert (status, content_type) == (200, "text/event-stream"), text
    return events_of(text)


def stream(
    port: int, params: dict[str, Any], *, traceparent: str | None = None
) -> list[dict[str, Any]]:
    """`message/stream` over its own connection."""
    with closing(HTTPConnection("127.0.0.1", port)) as connection:
        return stream_on(connection, params, traceparent=traceparent)


def exchange(port: int, params: dict[str, Any]) -> dict[str, Any]:
    """The stream of one platform message: all but the last event are heartbeats; return the
    final one."""
    events = stream(port, params)
    assert [event["final"] for event in events] == [False] * (len(events) - 1) + [True]
    assert all(event["status"]["state"] == "working" for event in events[:-1]), events
    return events[-1]


def opening_message(opening: str = OPENING, rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """The opening platform message (agent-spec.md, section 6.3)."""
    return {
        "kind": "message",
        "role": "user",
        "messageId": "m-open",
        "parts": [
            {
                "kind": DATA_PART,
                "data": {
                    "kind": "run_setup",
                    "instructions": "You are an operator of an order pickup point",
                    "tools": TOOLS,
                    "rules": RULES if rules is None else rules,
                },
            },
            {"kind": TEXT_PART, "text": opening},
        ],
    }


def results_message(results: dict[str, str]) -> dict[str, Any]:
    """The platform's answer to tool calls: one result per call."""
    return {
        "kind": "message",
        "role": "user",
        "messageId": "m-results",
        "parts": [
            {
                "kind": DATA_PART,
                "data": {
                    "kind": "tool_results",
                    "results": [
                        {"call_id": call_id, "content": content}
                        for call_id, content in results.items()
                    ],
                },
            }
        ],
    }


def user_message(text: str) -> dict[str, Any]:
    """The user simulator's answer to an agent reply."""
    return {
        "kind": "message",
        "role": "user",
        "messageId": "m-user",
        "parts": [{"kind": TEXT_PART, "text": text}],
    }


def end_message(reason: str, results: dict[str, str] | None = None) -> dict[str, Any]:
    """The final message: results of the last turn and `run_end` together."""
    parts: list[dict[str, Any]] = results_message(results)["parts"] if results else []
    parts.append({"kind": DATA_PART, "data": {"kind": "run_end", "reason": reason}})
    return {"kind": "message", "role": "user", "messageId": "m-end", "parts": parts}


def opening(rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parameters of the first message of a run: no task, zero history length."""
    return {"message": opening_message(rules=rules), "configuration": {"historyLength": 0}}


def send_to(final: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    """Parameters of a message to an existing task: `taskId` inside the message (A2A 0.3.0)."""
    return {
        "message": {**message, "taskId": final["taskId"], "contextId": final["contextId"]},
        "configuration": {"historyLength": 0},
    }


def agent_turns(task: TaskState) -> list[dict[str, Any]]:
    """Agent turns in the decision function's dialogue record."""
    return [message for message in task.history if message["role"] == ROLE_AGENT]


def last_parts(final: dict[str, Any]) -> list[dict[str, Any]]:
    """Parts of the turn in a final event."""
    message = final["status"].get("message")
    assert message is not None, f"a final event without a turn: {final}"
    assert message["role"] == ROLE_AGENT
    parts: list[dict[str, Any]] = message["parts"]
    return parts


def data_parts(parts: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Data parts of a given kind."""
    found = [part["data"] for part in parts if part["kind"] == DATA_PART]
    return [data for data in found if data["kind"] == kind]


def texts(parts: list[dict[str, Any]]) -> list[str]:
    """Replies to the user among message parts."""
    return [part["text"] for part in parts if part["kind"] == TEXT_PART]


def calls_of(final: dict[str, Any]) -> list[dict[str, Any]]:
    """The batch of tool calls in a final event."""
    packs = data_parts(last_parts(final), TOOL_CALLS)
    assert len(packs) == 1, f"not exactly one batch of calls: {packs}"
    calls: list[dict[str, Any]] = packs[0]["calls"]
    return calls


def call_ids(task: TaskState) -> list[str]:
    """Ids of all calls of a run, in turn order, from the decision function's record."""
    return [
        call["id"]
        for turn in agent_turns(task)
        for pack in data_parts(turn["parts"], TOOL_CALLS)
        for call in pack["calls"]
    ]


def streaming(port: int, params: dict[str, Any]) -> tuple[threading.Thread, list[Any]]:
    """`message/stream` in the background: the stream blocks, and the test cancels meanwhile."""
    received: list[Any] = []
    thread = threading.Thread(target=lambda: received.append(stream(port, params)), daemon=True)
    thread.start()
    return thread, received
