"""The framework over real HTTP: agent card, JSON-RPC envelope, the turn stream, task lifecycle.

Specification: agent-spec.md, sections 3, 4, 5.2, 6, 7, 8, 9.
"""

import json
import threading
import time
from contextlib import closing
from functools import partial
from http.client import HTTPConnection
from socket import IPPROTO_TCP, TCP_NODELAY

import pytest
from client import (
    BEAT,
    SCRIPT,
    TRACEPARENT,
    WAIT,
    accepted_sockets,
    agent_turns,
    call_ids,
    calls_of,
    data_parts,
    end_message,
    envelope_of,
    exchange,
    get,
    last_parts,
    opening,
    opening_message,
    post,
    post_on,
    results_message,
    rpc,
    send_to,
    serving,
    serving_service,
    stream,
    stream_on,
    streaming,
    task_of,
    texts,
    user_message,
)
from forms import (
    EXHAUSTED_TEXT,
    Breaking,
    Failing,
    Numbered,
    Recorded,
    Refusing,
    Scripted,
    Silent,
    Slow,
)

from a2a_agent import (
    A2A_PATH,
    ABANDONED,
    CANCELED,
    CARD_PATH,
    CONVENTION,
    DONE,
    FAILED,
    IDLE_TIMEOUT,
    MAX_TURNS,
    AgentService,
    build_server,
    text_part,
    tool_calls_part,
)
from a2a_agent.card import DATA_MODE, TEXT_MODE
from a2a_agent.convention import AGENT_NOTE, DATA_PART, TOOL_CALLS
from a2a_agent.server import (
    INVALID_PARAMS,
    MESSAGE_SEND,
    MESSAGE_STREAM,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    TASKS_CANCEL,
    TASKS_GET,
)

# ─── Agent card ──────────────────────────────────────────────────────


def test_agent_card_matches_the_endpoint_and_declares_both_modes() -> None:
    """The platform checks the card at registration: `url`, modes, capabilities."""
    with serving() as port:
        status, card = get(port, CARD_PATH)
        assert status == 200
        assert get(port, "/status")[0] == 404

    assert card["url"] == f"http://127.0.0.1:{port}{A2A_PATH}"
    assert set(card["defaultInputModes"]) == {TEXT_MODE, DATA_MODE}
    assert set(card["defaultOutputModes"]) == {TEXT_MODE, DATA_MODE}
    # `@v2` streams each turn, so the card must declare streaming (agent-spec.md, section 4).
    assert card["capabilities"]["streaming"] is True
    assert card["capabilities"]["pushNotifications"] is False
    # The convention is declared as a card extension and checked against the manifest.
    assert [item["uri"] for item in card["capabilities"]["extensions"]] == [CONVENTION]
    assert CONVENTION == "datapart-tools@v2"
    assert card["securitySchemes"] == {}
    assert card["name"] and card["version"] and card["protocolVersion"]
    assert len(card["skills"]) == 1


def test_public_url_overrides_the_card_url() -> None:
    """Behind a proxy the Host header is not the registered endpoint: `public_url` wins."""
    url = "https://agent.example/a2a"
    with serving_service(public_url=url) as (port, _, _):
        _, card = get(port, CARD_PATH)
    assert card["url"] == url


def test_card_names_come_from_the_implementation() -> None:
    """Name, version and description are attributes of the agent class."""

    class Named(Scripted):
        name = "named-agent"
        version = "2.3.4"
        description = "described"

    with serving(Named(SCRIPT)) as port:
        _, card = get(port, CARD_PATH)
    assert (card["name"], card["version"], card["description"]) == (
        "named-agent",
        "2.3.4",
        "described",
    )


# ─── JSON-RPC envelope ───────────────────────────────────────────────


def test_jsonrpc_errors_never_leave_the_platform_without_an_answer() -> None:
    """Unknown method, unparsable body, unknown `taskId`."""
    with serving() as port:
        status, unknown_method = rpc(port, "tasks/resubscribe", {"id": "task_1"})
        assert status == 200
        assert unknown_method["error"]["code"] == METHOD_NOT_FOUND
        assert "tasks/resubscribe" in unknown_method["error"]["message"]

        status, unparsed = post(port, b"{ not json")
        assert status == 200
        assert unparsed["error"]["code"] == PARSE_ERROR
        assert unparsed["id"] is None

        status, unknown_task = rpc(port, TASKS_GET, {"id": "task_404"})
        assert status == 200
        assert unknown_task["error"]["code"] == INVALID_PARAMS

        # The server survives errors: the exchange goes on.
        assert calls_of(exchange(port, opening()))


# ─── Turn stream ─────────────────────────────────────────────────────


def test_the_stream_beats_until_the_turn_and_ends_with_it() -> None:
    """Until the turn is ready — heartbeats every `heartbeat_interval`, then the final
    `input-required` event with the turn (agent-spec.md, section 6.3).

    The turn takes 0.35 s with a 0.05 s period: about seven heartbeats; the bound is a range,
    so both too rare and too frequent heartbeats fail.
    """
    agent = Recorded(Slow(SCRIPT, delay=0.35))
    with serving_service(agent) as (port, _, _):
        events = stream(port, opening())

    *beats, final = events
    assert 3 <= len(beats) <= 8, len(beats)
    assert all(
        (event["kind"], event["status"], event["final"])
        == ("status-update", {"state": "working"}, False)
        for event in beats
    )
    assert (final["kind"], final["status"]["state"], final["final"]) == (
        "status-update",
        "input-required",
        True,
    )
    assert (final["taskId"], final["contextId"]) == ("task_1", "ctx_1")
    assert [call["name"] for call in calls_of(final)] == ["find_order"]
    assert agent.tasks[0].turn_index == 1


def test_no_answer_carries_a_history_longer_than_asked() -> None:
    """History is not exchanged (agent-spec.md, section 6.1): events carry only the current
    turn, the task object carries history of the requested length, empty by default."""
    agent = Recorded(Scripted(SCRIPT))
    with serving_service(agent) as (port, _, _):
        final = exchange(port, opening())
        second = exchange(port, send_to(final, results_message({"call_1": "order found"})))
        plain = task_of(port, TASKS_GET, {"id": final["taskId"]})
        short = task_of(port, TASKS_GET, {"id": final["taskId"], "historyLength": 1})
        _, malformed = rpc(port, TASKS_GET, {"id": final["taskId"], "historyLength": "many"})
        sent = task_of(port, MESSAGE_SEND, {"message": opening_message()})
        canceled = task_of(port, TASKS_CANCEL, {"id": sent["id"]})

    assert set(final) == set(second) == {"taskId", "contextId", "kind", "status", "final"}
    assert set(second["status"]) == {"state", "message"}
    assert (plain["history"], sent["history"], canceled["history"]) == ([], [], [])
    assert short["history"] == agent_turns(agent.tasks[0])[-1:]
    assert len(agent.tasks[0].history) == 4
    assert malformed["error"] == {
        "code": INVALID_PARAMS,
        "message": "historyLength must be a non-negative integer, not 'many'",
    }


def test_the_connection_is_persistent_across_requests() -> None:
    """HTTP/1.1: card, an unknown path with a body, a stream and a poll over one socket — one
    connection on the server (agent-spec.md, section 4, requirement 1)."""
    with (
        serving_service() as (port, _, counter),
        closing(HTTPConnection("127.0.0.1", port)) as connection,
    ):
        connection.request("GET", CARD_PATH)
        card = connection.getresponse()
        assert (card.status, json.loads(card.read())["url"]) == (
            200,
            f"http://127.0.0.1:{port}{A2A_PATH}",
        )
        socket = connection.sock
        # The body of a request to an unknown path is read: otherwise its rest would become the
        # start of the next request on the same connection.
        connection.request("POST", "/elsewhere", body=b'{"jsonrpc": "2.0"}')
        missing = connection.getresponse()
        assert (missing.status, missing.read().decode()) == (404, "No endpoint /elsewhere")
        final = stream_on(connection, opening())[-1]
        status, _, text = post_on(connection, envelope_of(TASKS_GET, {"id": final["taskId"]}))
        assert (status, json.loads(text)["result"]["status"]["state"]) == (200, "input-required")
        assert connection.sock is socket

    assert counter == [1]


def test_the_server_sets_tcp_nodelay_on_accepted_connections() -> None:
    """Without `TCP_NODELAY` each response waits for a delayed ACK on a persistent connection."""
    service = AgentService(Scripted(SCRIPT), heartbeat_interval=BEAT)
    with build_server(service, 0, "127.0.0.1") as server:
        accepted = accepted_sockets(server)
        thread = threading.Thread(target=partial(server.serve_forever, 0.02), daemon=True)
        thread.start()
        try:
            with closing(HTTPConnection("127.0.0.1", server.server_address[1])) as connection:
                connection.request("GET", CARD_PATH)
                card = connection.getresponse()
                card.read()
                nodelay = [sock.getsockopt(IPPROTO_TCP, TCP_NODELAY) != 0 for sock in accepted]
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert (card.status, nodelay) == (200, [True])


# ─── Turns and convention rules ──────────────────────────────────────


def test_turns_go_out_in_order_with_call_ids_from_the_task() -> None:
    """Turns in order; calls get unique run-wide ids; replies are single text parts."""
    agent = Recorded(Scripted(SCRIPT))
    with serving(agent) as port:
        first = exchange(port, opening())
        assert first["status"]["state"] == "input-required"
        assert [call["name"] for call in calls_of(first)] == ["find_order"]
        assert [call["id"] for call in calls_of(first)] == ["call_1"]

        second = exchange(port, send_to(first, results_message({"call_1": "order found"})))
        assert [call["name"] for call in calls_of(second)] == ["extend_storage"]
        assert [call["id"] for call in calls_of(second)] == ["call_2"]

        third = exchange(port, send_to(first, results_message({"call_2": "extended"})))
        assert texts(last_parts(third)) == ["Done, the storage period is extended"]

        fourth = exchange(port, send_to(first, user_message("Thanks!")))
        assert texts(last_parts(fourth)) == [EXHAUSTED_TEXT]

    (task,) = agent.tasks
    assert call_ids(task) == ["call_1", "call_2"]
    assert len(agent_turns(task)) == 4


def test_agent_note_is_an_extra_part_and_breaks_no_rule() -> None:
    """A self-report may accompany any reply (agent-spec.md, section 8)."""
    with serving() as port:
        final = exchange(port, opening())
        assert not data_parts(last_parts(final), AGENT_NOTE)
        final = exchange(port, send_to(final, results_message({"call_1": "order found"})))

    parts = last_parts(final)
    assert len(parts) == 2
    assert data_parts(parts, AGENT_NOTE) == [
        {"kind": AGENT_NOTE, "text": "extending storage", "data": {}}
    ]
    assert data_parts(parts, TOOL_CALLS) and not texts(parts)


def test_arguments_travel_as_json_types() -> None:
    """A number goes out as a number: benchmarks validate arguments strictly."""
    with serving() as port:
        final = exchange(port, opening())
        final = exchange(port, send_to(final, results_message({"call_1": "order found"})))

    arguments = calls_of(final)[0]["arguments"]
    assert arguments == {"order_id": "A-1001", "days": 3}
    assert isinstance(arguments["days"], int)


def test_calls_without_an_id_get_one_from_a_counter_of_the_task() -> None:
    """`call_N` from a per-task counter; an own `id` is kept; tasks are independent."""
    agent = Recorded(Numbered())
    with serving(agent) as port:
        first = exchange(port, opening())
        exchange(port, send_to(first, results_message({"call_1": "found"})))
        exchange(port, opening())

    first_task, other_task = agent.tasks
    assert call_ids(first_task) == ["call_1", "own_0", "call_2", "call_3", "own_1", "call_4"]
    assert call_ids(other_task) == ["call_1", "own_0", "call_2"]


def test_raw_parts_reach_the_turn_verbatim() -> None:
    """Raw parts go out as is, even when they break the convention."""
    parts = [tool_calls_part([{"id": "x", "name": "find_order", "arguments": {}}])]
    parts.append(text_part("and a reply"))
    with serving(Scripted([{"raw_parts": parts}])) as port:
        final = exchange(port, opening())
    assert last_parts(final) == parts


# ─── Task lifecycle ──────────────────────────────────────────────────


def test_cancel_during_a_turn_discards_its_result_and_ends_once() -> None:
    """Cancellation mid-turn: `end(CANCELED)` at once and once, the stream yields the final
    `canceled`, the turn result is discarded, the task is dropped."""
    agent = Recorded(Slow(SCRIPT, delay=0.5))
    with serving_service(agent) as (port, service, _):
        thread, received = streaming(port, opening())
        assert agent.turned.wait(WAIT)
        canceled = task_of(port, TASKS_CANCEL, {"id": "task_1"})
        ends_at_cancel = list(agent.ends)
        held_at_cancel = service.tasks_held()
        thread.join(WAIT)
        time.sleep(0.6)
        _, late = rpc(port, TASKS_CANCEL, {"id": "task_1"})

    assert canceled["status"]["state"] == "canceled"
    assert ends_at_cancel == [("task_1", CANCELED)]
    assert held_at_cancel == 0
    (events,) = received
    assert (events[-1]["status"], events[-1]["final"]) == ({"state": "canceled"}, True)
    assert agent.turns == ["task_1"]
    assert agent_turns(agent.tasks[0]) == []
    assert late["error"]["code"] == INVALID_PARAMS
    assert agent.ends == [("task_1", CANCELED)]


def test_run_end_closes_the_task_and_ends_once_with_the_reason_of_the_platform() -> None:
    """The final message carries the last results and `run_end` together; the task is dropped
    at once, and a later message gets `INVALID_PARAMS` as a JSON envelope before any stream."""
    agent = Recorded(Scripted(SCRIPT))
    with serving_service(agent) as (port, service, _):
        final = exchange(port, opening())
        ended = stream(port, send_to(final, end_message(MAX_TURNS, {"call_1": "order found"})))
        held = service.tasks_held()

        status, refused = rpc(port, MESSAGE_STREAM, send_to(final, user_message("once more")))
        _, canceled_after = rpc(port, TASKS_CANCEL, {"id": final["taskId"]})

    assert [(event["status"], event["final"]) for event in ended] == [
        ({"state": "completed"}, True)
    ]
    assert held == 0
    assert status == 200
    assert refused["error"]["code"] == INVALID_PARAMS
    assert "unknown to this endpoint" in refused["error"]["message"]
    # Cancelling a closed task does not call `end` again.
    assert canceled_after["error"]["code"] == INVALID_PARAMS
    assert agent.ends == [("task_1", MAX_TURNS)]
    assert agent.turns == ["task_1"]

    (task,) = agent.tasks
    assert len(agent_turns(task)) == 1
    closing_message = task.history[-1]
    kinds = [part["data"]["kind"] for part in closing_message["parts"] if part["kind"] == DATA_PART]
    assert kinds == ["tool_results", "run_end"]


def test_silent_leaves_the_task_working_with_a_heartbeat() -> None:
    """Silence: the task stays `working`, the stream sends heartbeats, `end` is not called
    until the platform cancels the turn."""
    agent = Recorded(Silent())
    with serving(agent) as port:
        thread, received = streaming(port, opening())
        assert agent.turned.wait(WAIT)
        time.sleep(0.3)
        polled = [task_of(port, TASKS_GET, {"id": "task_1"}) for _ in range(3)]
        ends_while_silent = list(agent.ends)
        task_of(port, TASKS_CANCEL, {"id": "task_1"})
        thread.join(WAIT)

    assert [task["status"]["state"] for task in polled] == ["working"] * 3
    assert ends_while_silent == []
    (events,) = received
    *beats, final = events
    assert len(beats) >= 4
    assert all(event["status"] == {"state": "working"} for event in beats)
    assert final["status"] == {"state": "canceled"}
    assert agent.ends == [("task_1", CANCELED)]


def test_refusing_answers_with_a_transport_failure() -> None:
    """A transport error, not a protocol error: the platform classifies them differently."""
    agent = Recorded(Refusing())
    with serving(agent) as port:
        status, text = rpc(port, MESSAGE_STREAM, opening())
        send_status, _ = rpc(port, MESSAGE_SEND, {"message": opening_message()})
        # Other methods are not refused at the transport level.
        get_status, unknown = rpc(port, TASKS_GET, {"id": "task_1"})

    assert (status, text) == (503, "The agent endpoint is temporarily unavailable")
    assert send_status == 503
    assert (get_status, unknown["error"]["code"]) == (200, INVALID_PARAMS)
    assert agent.turns == []


def test_failure_moves_the_task_to_failed_and_ends_once() -> None:
    """A `failure` turn: the final event is `failed` without a turn."""
    agent = Recorded(Failing())
    with serving_service(agent) as (port, service, _):
        final = exchange(port, opening())
        _, refused = rpc(port, MESSAGE_STREAM, send_to(final, user_message("hey")))
        held = service.tasks_held()

    assert final["status"] == {"state": "failed"}
    assert agent_turns(agent.tasks[0]) == []
    assert agent.ends == [("task_1", FAILED)]
    assert refused["error"]["code"] == INVALID_PARAMS
    assert held == 0


def test_closed_tasks_leave_the_memory_without_the_sweeper() -> None:
    """Closing drops a task at once: after `run_end`, `tasks/cancel` and a failure nothing is
    held; an abandoned task is dropped by the sweeper."""
    agent = Recorded(Scripted(SCRIPT))
    with serving_service(agent) as (port, service, _):
        ended = exchange(port, opening())
        stream(port, send_to(ended, end_message(DONE)))
        canceled = exchange(port, opening())
        task_of(port, TASKS_CANCEL, {"id": canceled["taskId"]})
        held_after_closing = service.tasks_held()
        exchange(port, opening())
        held_with_idle = service.tasks_held()
        swept = service.sweep(time.monotonic() + IDLE_TIMEOUT + 1)
        held_after_sweep = service.tasks_held()
    with serving_service(Failing()) as (port, service, _):
        exchange(port, opening())
        held_after_failure = service.tasks_held()

    assert (held_after_closing, held_with_idle, held_after_sweep) == (0, 1, 0)
    assert swept == ["task_3"]
    assert held_after_failure == 0


def test_the_sweeper_closes_only_idle_open_tasks() -> None:
    """A task without messages for longer than `idle_timeout` closes as `ABANDONED`, once."""
    agent = Recorded(Scripted(SCRIPT))
    with serving_service(agent, idle_timeout=0.2) as (port, service, _):
        idle = exchange(port, opening())
        closed = exchange(port, opening())
        stream(port, send_to(closed, end_message(DONE)))
        time.sleep(0.3)
        fresh = exchange(port, opening())

        swept = service.sweep(time.monotonic())
        again = service.sweep(time.monotonic() + 0.1)

    states = {task.id: task.state for task in agent.tasks}
    assert swept == [idle["taskId"]]
    assert again == []
    assert states == {
        idle["taskId"]: "canceled",
        closed["taskId"]: "completed",
        fresh["taskId"]: "input-required",
    }
    assert agent.ends == [(closed["taskId"], DONE), (idle["taskId"], ABANDONED)]


def test_a_failing_end_is_printed_and_does_not_change_the_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An exception from `end` is printed and does not change the answer to `run_end`."""
    with serving(Breaking(SCRIPT)) as port:
        final = exchange(port, opening())
        ended = stream(port, send_to(final, end_message(DONE)))

    assert [event["status"] for event in ended] == [{"state": "completed"}]
    printed = capsys.readouterr().err.strip().splitlines()
    assert printed[-1] == f"RuntimeError: closing task {final['taskId']} with reason done is broken"


def test_traceparent_is_kept_next_to_the_message() -> None:
    """The header is stored and not used: the participant may ignore it (section 7)."""
    agent = Recorded(Scripted(SCRIPT))
    with serving(agent) as port:
        stream(port, opening(), traceparent=TRACEPARENT)
        stream(port, opening())

    traced, plain = agent.tasks
    assert traced.history[0]["traceparent"] == TRACEPARENT
    assert "traceparent" not in plain.history[0]


def test_runs_are_independent_of_each_other() -> None:
    """The endpoint serves several runs at once (agent-spec.md, section 4)."""
    agent = Recorded(Scripted(SCRIPT))
    with serving(agent) as port:
        first = exchange(port, opening())
        second = exchange(port, opening())
        assert first["taskId"] != second["taskId"]
        assert first["contextId"] != second["contextId"]
        assert [call["id"] for call in calls_of(first)] == ["call_1"]
        assert [call["id"] for call in calls_of(second)] == ["call_1"]

        advanced = exchange(port, send_to(first, results_message({"call_1": "order found"})))
        untouched = task_of(port, TASKS_GET, {"id": second["taskId"]})

    assert [call["id"] for call in calls_of(advanced)] == ["call_2"]
    assert untouched["status"]["state"] == "input-required"
    _, other = agent.tasks
    assert len(other.history) == 2
