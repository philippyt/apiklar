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


def test_prefix_schema_enum_fk_detection_and_symmetric_clauses(tmp_path: Path) -> None:
    from apiklar.polish import polish_openapi
    from apiklar.sandbox import StatefulSandbox
    from apiklar.schema import ToolCall, parse_openapi
    from apiklar.autogen import generate_sandbox_fixtures

    spec = _mini_swagger()
    spec["paths"]["/api/OrdreFrekvensGrupper"] = {
        "get": {
            "operationId": "OrdreFrekvensGrupper_List",
            "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}, "frekvensDager": {"type": "integer"}}}}}}}},
        },
        "post": {
            "operationId": "OrdreFrekvensGrupper_Create",
            "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"navn": {"type": "string"}, "statusId": {"type": "integer"}}}}}},
        },
    }
    spec["paths"]["/api/OrdreFrekvensGrupper/{id}"] = {
        "get": {
            "operationId": "OrdreFrekvensGrupper_Get",
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
            "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}, "frekvensDager": {"type": "integer"}}}}}}},
        },
    }
    spec["paths"]["/api/Attachments"] = {
        "get": {
            "operationId": "Attachments_List",
            "summary": "Get a list of metadata for attachments.",
            "responses": {
                "200": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "attachments": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {"id": {"type": "string"}, "filnavn": {"type": "string"}, "contentType": {"type": "string"}, "size": {"type": "integer"}},
                                        },
                                    }
                                },
                            }
                        }
                    }
                }
            },
        }
    }
    spec["paths"]["/api/Ordrer/{ordreId}/Vedlegg"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
        "type": "object",
        "properties": {
            "files": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "filnavn": {"type": "string"}, "contentType": {"type": "string"}, "size": {"type": "integer"}},
                },
            }
        },
    }
    spec["paths"]["/api/Grupper"] = {
        "get": {
            "operationId": "Grupper_List",
            "responses": {"200": {"content": {"application/json": {"schema": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}}},
        }
    }
    spec["paths"]["/api/Grupper/{gruppeId}"] = {
        "get": {
            "operationId": "Grupper_Get",
            "parameters": [{"name": "gruppeId", "in": "path", "required": True, "schema": {"type": "integer"}}],
            "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}}}}}}},
        }
    }
    spec["paths"]["/api/Steder/{ref}"] = {
        "get": {
            "operationId": "Steder_Get",
            "parameters": [{"name": "ref", "in": "path", "required": True, "schema": {"type": "string"}}],
            "responses": {"200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"id": {"type": "integer"}, "navn": {"type": "string"}, "gruppeId": {"type": "integer"}}}}}}},
        }
    }

    p = tmp_path / "extended.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    _, ops = parse_openapi(p)
    res = polish_openapi(ops)
    by_name = {t.name: t for t in res.tools}

    assert "find_frekvens_grupper" in by_name
    assert "create_frekvens_grupper" in by_name

    pair_reasons = {frozenset({x["a"], x["b"]}): set(x["reasons"]) for x in res.confusion_pairs}
    assert "schema_overlap" in pair_reasons[frozenset({"vedlegg_by_parent", "list_attachments"})]
    assert "enum_overlap" in pair_reasons[frozenset({"find_ansatte", "find_grupper"})]
    assert "fk_parent_child" in pair_reasons[frozenset({"find_grupper", "get_steder"})]

    assert "does not" in by_name["list_attachments"].description.lower()
    assert "does not" in by_name["vedlegg_by_parent"].description.lower()
    assert "returns" in by_name["find_ordrer"].description.lower()
    for t in res.tools:
        for pname, pschema in (t.input_schema.get("properties") or {}).items():
            assert pschema.get("description"), f"{t.name}.{pname} missing description"
        for other in set(by_name.keys()) - {t.name}:
            assert other not in t.description

    assert "statuser_names" in (by_name["find_ordrer"].input_schema.get("properties") or {})
    fixtures = generate_sandbox_fixtures(res)
    sb = StatefulSandbox(res.tools, fixtures)
    st = sb.execute(ToolCall("find_ordrer", {"statuser_names": ["Åpen"]}))
    assert st.ok is True


def test_order_swap_and_edit_vs_sham_ab_verification() -> None:
    from apiklar.eval_runner import eval_with_order_swap, verify_boundary_edits

    tools = [
        ToolSpec(name="find_items", description="Lists items. Read-only lookup; does not modify records.", read_only=True),
        ToolSpec(name="create_items", description="Creates items. Creates a new record only; does not search.", read_only=False),
    ]
    tasks = [
        TaskItem(id="t1", prompt="Find items", split="eval", metadata={"target_tools": ["find_items"], "forbidden_tools": ["create_items"]}),
        TaskItem(id="t2", prompt="Create item", split="eval", metadata={"target_tools": ["create_items"], "forbidden_tools": ["find_items"], "read_only_task": False}),
    ]

    def fake_order_sensitive_eval(ts: list[ToolSpec], _fx: dict, tks: list[TaskItem]):
        first_name = ts[0].name
        recs = []
        for tk in tks:
            passed = (tk.id == "t1" and first_name == "find_items") or (tk.id == "t2")
            recs.append({
                "task_id": tk.id,
                "category": "sibling_borrowing",
                "routing_passed": passed,
                "sibling_misrouted": not passed,
                "reward": 1.0 if passed else 0.0,
            })
        rate = sum(1 for r in recs if r["routing_passed"]) / len(recs)
        summary = {"n": len(recs), "tool_routing_pass_rate": rate, "sibling_misroute_rate": 1.0 - rate, "mean_reward": rate, "critical_pass_rate": rate, "state_pass_rate": 1.0, "mean_turns": 1.0, "by_category": {}}
        return summary, recs

    osw_summary, _ = eval_with_order_swap(tools, {}, tasks, fake_order_sensitive_eval)
    assert osw_summary["order_swap"]["order_flip_count"] == 1
    assert osw_summary["order_swap"]["order_flip_rate"] == 0.5

    def fake_ab_eval(ts: list[ToolSpec], _fx: dict, tks: list[TaskItem]):
        by_n = {t.name: t.description for t in ts}
        recs = []
        for tk in tks:
            if tk.id == "t1":
                passed = "does not" in by_n["find_items"].lower()
            else:
                passed = "does not" not in by_n["create_items"].lower()
            recs.append({"task_id": tk.id, "routing_passed": passed, "sibling_misrouted": not passed, "reward": 1.0 if passed else 0.0})
        rate = sum(1 for r in recs if r["routing_passed"]) / len(recs)
        summary = {"n": len(recs), "tool_routing_pass_rate": rate, "sibling_misroute_rate": 1.0 - rate}
        return summary, recs

    ab = verify_boundary_edits(tools, {}, tasks, fake_ab_eval)
    assert ab["improved_tools"] == ["find_items"]
    assert ab["regressed_tools"] == ["create_items"]
    assert ab["recommended_reverts"] == ["create_items"]


