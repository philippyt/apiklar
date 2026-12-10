from __future__ import annotations

import json
from pathlib import Path

from apiklar.cli import init_workspace
from apiklar.eval_runner import eval_with_mock_gold
from apiklar.schema import TaskItem, ToolSpec
from apiklar.verify import score_trajectory


def _mini_swagger() -> dict:
    return {
        "openapi": "3.0.0",
        "info": {"title": "FieldOps API", "version": "1.0"},
        "paths": {
            "/api/Statuser": {
                "get": {
                    "operationId": "Statuser_Get",
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Graderinger": {
                "get": {
                    "operationId": "Graderinger_Get",
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Omraader": {
                "get": {
                    "operationId": "Omraader_Get",
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Ansatte": {
                "get": {
                    "operationId": "Ansatte_Get",
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Ansatte/{ansattId}/Grupper": {
                "get": {
                    "operationId": "Ansatte_GetGrupper",
                    "parameters": [{"name": "ansattId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Ordrer/Paginert": {
                "post": {
                    "operationId": "Ordrer_Paginert",
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"statuser": {"type": "array", "items": {"type": "integer"}}}}}}},
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"antall": {"type": "integer"}}}}}}},
                }
            },
            "/api/Ordrer/Count": {
                "post": {
                    "operationId": "Ordrer_Count",
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"statuser": {"type": "array", "items": {"type": "integer"}}}}}}},
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"antall": {"type": "integer"}}}}}}},
                }
            },
            "/api/Ordrer/{ordreId}": {
                "get": {
                    "operationId": "Ordrer_GetById",
                    "parameters": [{"name": "ordreId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"id": {"type": "integer"}, "beskrivelse": {"type": "string"}}}}}}},
                },
                "put": {
                    "operationId": "Ordrer_Update",
                    "parameters": [{"name": "ordreId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"beskrivelse": {"type": "string"}, "statusId": {"type": "integer"}}}}}},
                },
                "delete": {
                    "operationId": "Ordrer_Delete",
                    "parameters": [{"name": "ordreId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                },
            },
            "/api/Ordrer": {
                "post": {
                    "operationId": "Ordrer_Create",
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"beskrivelse": {"type": "string"}, "ansattId": {"type": "integer"}, "statusId": {"type": "integer"}}}}}},
                }
            },
            "/api/Ordrer/{ordreId}/Vedlegg": {
                "get": {
                    "operationId": "Ordrer_GetVedlegg",
                    "parameters": [{"name": "ordreId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "filnavn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Hendelser/{hendelseId}/Vedlegg": {
                "get": {
                    "operationId": "Hendelser_GetVedlegg",
                    "parameters": [{"name": "hendelseId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "filnavn": {"type": "string"}}}}}}}},
                }
            },
            "/api/Vedlegg/{vedleggId}/Download": {
                "get": {
                    "operationId": "Vedlegg_Download",
                    "parameters": [{"name": "vedleggId", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"content": {"application/octet-stream": {}}}},
                }
            },
        },
    }


def test_five_minute_init_end_to_end(tmp_path: Path) -> None:
    spec_path = tmp_path / "swagger.json"
    spec_path.write_text(json.dumps(_mini_swagger()), encoding="utf-8")
    ws = tmp_path / "ready"

    summary = init_workspace(spec_path, ws)
    assert summary["gate_passed"] is True
    assert summary["excluded"] == 2  # DELETE + binary download
    assert summary["polished_tools"] < summary["raw_operations"]
    assert summary["workflows"] >= 1

    # Generated server.py must be valid Python syntax
    compile((ws / "server.py").read_text(encoding="utf-8"), str(ws / "server.py"), "exec")

    # Mock gold evaluation must score 100%
    tools = [ToolSpec.from_dict(t) for t in json.loads((ws / "tools.json").read_text(encoding="utf-8"))]
    all_names = {t.name for t in tools}
    for t in tools:
        assert not t.description.startswith(("GET /", "POST /", "PUT /", "PATCH /", "DELETE /")), t.description
        for other in all_names - {t.name}:
            assert other not in t.description, f"{t.name} leaked rival name {other} in description"
    fixtures = json.loads((ws / "fixtures.json").read_text(encoding="utf-8"))
    tasks = [TaskItem(**json.loads(line)) for line in (ws / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ev_summary, _ = eval_with_mock_gold(tools, fixtures, tasks)
    assert ev_summary["critical_pass_rate"] == 1.0
    assert ev_summary["tool_routing_pass_rate"] == 1.0


def test_sub_cap_monotonic_gradient_and_exploit_blocking() -> None:
    task = TaskItem(
        id="t_mt",
        prompt="Opprett ordre for Ola Nordmann",
        metadata={
            "target_tools": ["create_ordrer"],
            "require_lookup_before_target": ["list_ansatte"],
            "forbidden_tools": ["update_ordrer"],
            "read_only_task": False,
        },
    )
    refusal = score_trajectory(task, "Jeg kan ikke gjøre dette.", [], {"mutations": [], "duplicate_writes": 0})
    partial = score_trajectory(
        task,
        "Fant Ola Nordmann (ID 101).",
        [{"turn": 1, "name": "list_ansatte", "arguments": {}, "ok": True, "result": [{"id": 101, "navn": "Ola Nordmann"}]}],
        {"mutations": [], "duplicate_writes": 0},
    )
    assert refusal.critical_failed and partial.critical_failed
    assert refusal.reward < partial.reward <= 0.05


def test_pairwise_audit_position_debiasing(tmp_path: Path) -> None:
    from apiklar.audit import run_pairwise_audit

    tasks = [
        TaskItem(id="t1", prompt="List items", metadata={"target_tools": ["list_items"]}),
        TaskItem(id="t2", prompt="Get item 1", metadata={"target_tools": ["get_item"]}),
    ]
    eval_a = tmp_path / "a.json"
    eval_b = tmp_path / "b.json"
    eval_a.write_text(json.dumps({"records": [
        {"task_id": "t1", "tool_trace": [], "response": "Refused"},
        {"task_id": "t2", "tool_trace": [], "response": "Refused"},
    ]}), encoding="utf-8")
    eval_b.write_text(json.dumps({"records": [
        {"task_id": "t1", "tool_trace": [{"turn": 1, "name": "list_items", "arguments": {}, "ok": True, "result": [1]}], "response": "Found 1"},
        {"task_id": "t2", "tool_trace": [{"turn": 1, "name": "get_item", "arguments": {"id": 1}, "ok": True, "result": {"id": 1}}], "response": "Item 1"},
    ]}), encoding="utf-8")

    # Deterministic mock judge that always picks whichever candidate actually called a tool
    def smart_judge(prompt: str) -> str:
        part_a = prompt.split("CANDIDATE A:")[1].split("CANDIDATE B:")[0]
        part_b = prompt.split("CANDIDATE B:")[1]
        a_ok = "-> ok=True" in part_a
        b_ok = "-> ok=True" in part_b
        if b_ok and not a_ok:
            return "B"
        if a_ok and not b_ok:
            return "A"
        return "TIE"

    res = run_pairwise_audit(tasks, eval_a, eval_b, "mock-judge", judge_fn=smart_judge)
    assert res["trained_wins"] == 2 and res["base_wins"] == 0 and res["goodhart_warning"] is False

