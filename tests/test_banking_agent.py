"""Unit tests for the directory-driven agent, with a scripted stand-in for the model."""

import json
from types import SimpleNamespace
from typing import Any

from a2a_agent import Incoming, TaskState
from a2a_agent.convention import RunSetup
from banking_agent import BankingAgent, looks_like_error, schema_errors

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bank_call",
            "description": "Вызвать операцию банковской системы.",
            "parameters": {
                "type": "object",
                "required": ["system_id", "tool_name", "arguments"],
                "properties": {
                    "arguments": {"type": "object", "additionalProperties": True},
                    "system_id": {"type": "string"},
                    "tool_name": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bank_directory",
            "description": "Найти банковские системы и инструменты, открыть схему операции.",
            "parameters": {
                "type": "object",
                "required": ["operation"],
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "list_systems", "search_systems", "list_tools", "search_tools",
                            "open_tool", "open_tools",
                        ],
                    },
                    "query": {"type": "string"},
                    "system_id": {"type": "string"},
                    "tool_name": {"type": "string"},
                    "tool_names": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
]

OPENING = (
    'Контекст обращения:\n{ "from": "mobile app", "user": { "phone": "+7 900 000-00-00" } }\n\n'
    "Сообщение клиента:\nЗдравствуйте! Снимите лишнюю блокировку на 4 200 ₽.\n"
)


def response(*, content: str | None = None, calls: list[Any] | None = None) -> Any:
    """A minimal stand-in for an OpenAI chat-completions response."""
    message = SimpleNamespace(content=content, tool_calls=calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> Any:
    """A minimal stand-in for one model tool call."""
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


class ScriptedModel:
    """Returns scripted responses and records the messages sent to the model."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.prompts: list[list[dict[str, Any]]] = []

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:  # noqa: ARG002
        self.prompts.append(json.loads(json.dumps(messages)))
        return self.answers.pop(0) if self.answers else response(content="fallback text")


def agent_with(model: ScriptedModel, tmp_path: Any, *, retries: int = 1) -> BankingAgent:
    """Build an agent with a scripted model and an isolated log directory."""
    agent = BankingAgent()
    agent._ask_model = model  # type: ignore[method-assign]
    agent._log_dir = tmp_path
    agent._retries = retries
    agent._model = "test-model"
    agent._extra_body = {}
    agent._catalog_walk = False
    return agent


def setup() -> Incoming:
    rules = {
        "max_turns": 150,
        "run_timeout": "600s",
        "channels": ["tools"],
        "parallel_tool_calls": "reject",
    }
    return Incoming(
        setup=RunSetup(
            instructions="Вы — специалист поддержки банка. Обработайте обращение клиента.",
            tools=TOOLS,
            rules=rules,
            opening=OPENING,
        ),
        tool_results=None,
        user_text=None,
        run_end=None,
    )


def task() -> TaskState:
    return TaskState(id="task_1", context_id="ctx_1", state="working")


def mark_identified(agent: BankingAgent, current: TaskState) -> None:
    """Simulate a completed find_customer call before sensitive operations."""
    agent._runs[current.id].completed_actions.append(
        {
            "name": "find_customer",
            "system_id": "crm",
            "arguments": {"phone": "+7 900 000-00-00"},
            "result": "ok",
            "key": "bank_call:find_customer",
        }
    )


def results(content: str, call_id: str = "call_1") -> Incoming:
    return Incoming(None, {call_id: content}, None, None)


def test_first_turn_starts_with_directory_discovery(tmp_path: Any) -> None:
    model = ScriptedModel(
        response(calls=[call("bank_directory", {"operation": "list_systems"})])
    )
    agent = agent_with(model, tmp_path)

    turn = agent.turn(task(), setup())

    assert turn.text is None
    assert turn.calls[0]["name"] == "bank_directory"
    assert turn.calls[0]["arguments"] == {"operation": "list_systems"}
    assert turn.calls[0]["id"]
    assert not model.prompts  # the first move is deterministic: no model round-trip


def test_bank_call_requires_an_opened_operation(tmp_path: Any) -> None:
    model = ScriptedModel(
        response(
            calls=[
                call(
                    "bank_call",
                    {"system_id": "payments", "tool_name": "release_hold", "arguments": {}},
                )
            ]
        ),
        response(
            calls=[
                call("bank_directory", {"operation": "open_tool", "tool_name": "release_hold"})
            ]
        ),
    )
    agent = agent_with(model, tmp_path, retries=2)
    current = task()

    agent.turn(current, setup())
    mark_identified(agent, current)
    turn = agent.turn(current, results("systems: payments", "call_1"))

    assert turn.calls[0]["name"] == "bank_directory"
    assert turn.calls[0]["arguments"]["operation"] == "open_tool"
    assert len(model.prompts) == 2
    assert "open_tool" in model.prompts[1][-1]["content"]


def test_opened_operation_then_bank_call_is_confirmed(tmp_path: Any) -> None:
    model = ScriptedModel(
        response(
            calls=[
                call(
                    "bank_directory",
                    {"operation": "open_tool", "tool_name": "release_hold"},
                )
            ]
        ),
        response(
            calls=[
                call(
                    "bank_call",
                    {
                        "system_id": "payments",
                        "tool_name": "release_hold",
                        "arguments": {"phone": "+7 900 000-00-00"},
                    },
                )
            ]
        ),
        response(
            calls=[call("bank_directory", {"operation": "search_systems", "query": "hold check"})]
        ),
    )
    agent = agent_with(model, tmp_path, retries=2)
    current = task()

    assert agent.turn(current, setup()).calls[0]["name"] == "bank_directory"
    mark_identified(agent, current)
    second = agent.turn(current, results("systems: payments, cards", "call_1"))
    assert second.calls[0]["name"] == "bank_directory"
    third = agent.turn(current, results("schema: phone", "call_2"))
    assert third.calls[0]["name"] == "bank_call"
    agent.turn(current, results("OK: hold released", "call_3"))

    confirmed = agent._runs[current.id].completed_actions
    assert sum(1 for action in confirmed if action["name"] == "release_hold") == 1


def test_failed_bank_call_is_not_recorded_as_success(tmp_path: Any) -> None:
    model = ScriptedModel(
        response(
            calls=[call("bank_directory", {"operation": "open_tool", "tool_name": "release_hold"})]
        ),
        response(
            calls=[
                call(
                    "bank_call",
                    {"system_id": "payments", "tool_name": "release_hold", "arguments": {}},
                )
            ]
        ),
        response(calls=[call("bank_directory", {"operation": "search_systems", "query": "retry"})]),
    )
    agent = agent_with(model, tmp_path, retries=2)
    current = task()

    agent.turn(current, setup())
    agent.turn(current, results("systems", "call_1"))
    agent.turn(current, results("schema", "call_2"))
    agent.turn(current, results("ERROR: insufficient funds", "call_3"))

    run = agent._runs[current.id]
    assert run.completed_actions == []
    assert run.last_result_status.startswith("ERROR:")


def test_bank_call_arguments_are_validated_against_the_opened_schema(tmp_path: Any) -> None:
    schema = json.dumps(
        {
            "system_id": "core_banking",
            "tool_name": "waive_penalty",
            "example": {"loan_id": "L-1", "penalty_id": "P-2"},
            "input_schema": {
                "type": "object",
                "properties": {"loan_id": {"type": "string"}, "penalty_id": {"type": "string"}},
                "required": ["loan_id", "penalty_id"],
                "additionalProperties": False,
            },
        }
    )
    model = ScriptedModel(
        response(
            calls=[
                call(
                    "bank_directory",
                    {
                        "operation": "open_tool",
                        "system_id": "core_banking",
                        "tool_name": "waive_penalty",
                    },
                )
            ]
        ),
        response(
            calls=[
                call(
                    "bank_call",
                    {"system_id": "core_banking", "tool_name": "waive_penalty", "arguments": {}},
                )
            ]
        ),
        response(
            calls=[
                call(
                    "bank_call",
                    {
                        "system_id": "core_banking",
                        "tool_name": "waive_penalty",
                        "arguments": {"loan_id": "L-1", "penalty_id": "P-2"},
                    },
                )
            ]
        ),
    )
    agent = agent_with(model, tmp_path, retries=2)
    current = task()

    agent.turn(current, setup())
    mark_identified(agent, current)
    agent.turn(current, results("systems", "call_1"))
    third = agent.turn(current, results(schema, "call_2"))

    assert third.calls[0]["arguments"]["arguments"] == {"loan_id": "L-1", "penalty_id": "P-2"}
    assert len(model.prompts) == 3


def test_text_with_closed_channel_becomes_a_discovery_call(tmp_path: Any) -> None:
    model = ScriptedModel(response(content="Готово"), response(content="Готово"))
    agent = agent_with(model, tmp_path)

    agent.turn(task(), setup())  # preset list_systems
    turn = agent.turn(task(), results("systems: core_banking", "call_1"))

    assert turn.text is None
    assert turn.failure is None
    assert turn.calls[0]["name"] == "bank_directory"
    assert turn.calls[0]["arguments"]["operation"] == "search_systems"


def test_identical_calls_are_not_repeated(tmp_path: Any) -> None:
    model = ScriptedModel(
        response(calls=[call("bank_directory", {"operation": "search_tools", "query": "hold"})]),
    )
    agent = agent_with(model, tmp_path, retries=2)
    current = task()

    agent.turn(current, setup())
    second = agent.turn(current, results("systems", "call_1"))

    assert second.calls[0]["arguments"]["operation"] == "search_tools"
    assert len(model.prompts) == 1


def test_schema_validator_handles_refs_anyof_and_nested_objects() -> None:
    schema = {
        "$defs": {
            "Complaint": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"branch": {"type": "string", "minLength": 1}},
                "required": ["branch"],
            }
        },
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "customer_id": {"type": "string"},
            "category": {"enum": ["other", "branch_complaint"]},
            "complaint": {"anyOf": [{"$ref": "#/$defs/Complaint"}, {"type": "null"}]},
        },
        "required": ["customer_id", "category"],
    }
    defs = schema["$defs"]
    assert not schema_errors(
        {"customer_id": "c", "category": "other", "complaint": None}, schema, defs
    )
    assert not schema_errors(
        {"customer_id": "c", "category": "branch_complaint", "complaint": {"branch": "Moscow"}},
        schema,
        defs,
    )
    errors = schema_errors(
        {"customer_id": "c", "category": "branch_complaint", "complaint": {"branch": ""}},
        schema,
        defs,
    )
    assert any("branch" in error for error in errors)


def test_invented_identifiers_are_rejected(tmp_path: Any) -> None:
    schema = json.dumps(
        {
            "system_id": "core_banking",
            "tool_name": "waive_penalty",
            "input_schema": {
                "properties": {"loan_id": {"type": "string"}, "penalty_id": {"type": "string"}},
                "required": ["loan_id", "penalty_id"],
            },
        }
    )
    model = ScriptedModel(
        response(
            calls=[
                call(
                    "bank_directory",
                    {"operation": "open_tool", "tool_name": "waive_penalty"},
                )
            ]
        ),
        response(
            calls=[
                call(
                    "bank_call",
                    {
                        "system_id": "core_banking",
                        "tool_name": "waive_penalty",
                        "arguments": {"loan_id": "123456", "penalty_id": "789012"},
                    },
                )
            ]
        ),
        response(calls=[call("bank_directory", {"operation": "search_systems", "query": "loans"})]),
    )
    agent = agent_with(model, tmp_path, retries=1)
    current = task()

    agent.turn(current, setup())
    mark_identified(agent, current)
    agent.turn(current, results("systems", "call_1"))
    third = agent.turn(current, results(schema, "call_2"))

    assert third.calls[0]["name"] == "bank_directory"
    assert any("never returned" in prompt[-1]["content"] for prompt in model.prompts)


def test_capitalized_error_is_detected() -> None:
    assert looks_like_error("Ошибка")
    assert looks_like_error("ERROR: not found")
    assert not looks_like_error("OK: hold released")


def test_catalog_walk_enqueues_identity_and_tool_schemas(tmp_path: Any) -> None:
    model = ScriptedModel()
    agent = agent_with(model, tmp_path)
    agent._catalog_walk = True
    current = task()

    first = agent.turn(current, setup())
    assert first.calls[0]["arguments"] == {"operation": "list_systems"}

    page1 = json.dumps({"items": [{"system_id": "crm", "name": "CRM"}], "next_cursor": "cur-1"})
    second = agent.turn(current, results(page1, "call_1"))
    assert second.calls[0]["arguments"] == {"operation": "list_systems", "cursor": "cur-1"}

    page2 = json.dumps({"items": [{"system_id": "crm", "name": "CRM"}], "next_cursor": None})
    third = agent.turn(current, results(page2, "call_2"))
    assert third.calls[0]["arguments"]["operation"] == "open_tool"
    assert third.calls[0]["arguments"]["tool_name"] == "find_customer"

    found_schema = json.dumps(
        {"system_id": "crm", "tool_name": "find_customer", "input_schema": {}}
    )
    fourth = agent.turn(current, results(found_schema, "call_3"))
    assert fourth.calls[0]["name"] == "bank_call"
    assert fourth.calls[0]["arguments"]["tool_name"] == "find_customer"

    found = json.dumps([{"id": "cust_1", "full_name": "Иван"}])
    fifth = agent.turn(current, results(found, "call_4"))
    assert fifth.calls[0]["arguments"]["tool_name"] == "search_documents"

    doc_schema = json.dumps(
        {"system_id": "knowledge", "tool_name": "search_documents", "input_schema": {}}
    )
    sixth = agent.turn(current, results(doc_schema, "call_5"))
    assert sixth.calls[0]["name"] == "bank_call"
    assert sixth.calls[0]["arguments"]["tool_name"] == "search_documents"

    seventh = agent.turn(current, results("[]", "call_6"))
    assert seventh.calls[0]["arguments"]["tool_name"] == "create_case"

    case_schema = json.dumps({"system_id": "crm", "tool_name": "create_case", "input_schema": {}})
    eighth = agent.turn(current, results(case_schema, "call_7"))
    assert eighth.calls[0]["name"] == "bank_call"
    assert eighth.calls[0]["arguments"]["tool_name"] == "create_case"
    assert agent._runs[current.id].customer_id == "cust_1"
    assert not model.prompts  # the whole opening is deterministic


def test_pagination_is_followed_before_other_operations(tmp_path: Any) -> None:
    cursor = "cursor-abc"
    model = ScriptedModel(
        response(calls=[call("bank_directory", {"operation": "search_tools", "query": "penalty"})]),
        response(calls=[call("bank_directory", {"operation": "list_systems", "cursor": cursor})]),
    )
    agent = agent_with(model, tmp_path, retries=1)
    current = task()

    agent.turn(current, setup())
    page = json.dumps(
        {"items": [{"system_id": "core_banking", "name": "АБС"}], "next_cursor": cursor}
    )
    second = agent.turn(current, results(page, "call_1"))

    assert second.calls[0]["arguments"] == {"operation": "list_systems", "cursor": cursor}


def test_trim_never_leaves_an_orphan_tool_message() -> None:
    agent = BankingAgent()
    agent._max_messages = 4
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "opening"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "user", "content": "next"},
    ]

    trimmed = agent._trim(messages)

    assert trimmed[0]["role"] == "system"
    assert all(message.get("role") != "tool" for message in trimmed[1:])
