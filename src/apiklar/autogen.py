from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from .polish import PolishResult
from .sandbox import StatefulSandbox
from .schema import TaskItem, ToolCall

SAMPLE_NAMES = ["Nord", "Sør", "Øst", "Vest"]
PERSON_NAMES = ["Ola Nordmann", "Kari Solberg", "Henrik Bakke", "Marte Nygård"]
STATUS_NAMES = ["Åpen", "Pågår", "Lukket", "Avbrutt"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _collection_from_route(route: str) -> str:
    segs = [s for s in route.strip("/").split("/") if s and s.lower() not in {"api", "v1", "v2", "v3"} and not s.startswith("{")]
    return _norm(segs[0]) if segs else "items"


def _stem_match(field_name: str, collections: list[str]) -> str | None:
    fn = _norm(field_name)
    for suf in ("id", "ids", "er", "ene"):
        if fn.endswith(suf) and len(fn) > len(suf) + 2:
            fn = fn[: -len(suf)]
            break
    if len(fn) < 3:
        return None
    for col in sorted(collections, key=len, reverse=True):
        if fn == col or fn in col or col.startswith(fn) or (len(col) >= 4 and col[:4] == fn[:4]):
            return col
    return None


def _synth_value(col: str, key: str, prop: dict[str, Any], idx: int, col_ids: dict[str, list[int]]) -> Any:
    klow = key.lower()
    ptype = prop.get("type", "string")
    if "enum" in prop and prop["enum"]:
        return prop["enum"][idx % len(prop["enum"])]
    if klow == "id":
        return col_ids[col][idx]
    if ptype == "integer":
        target = _stem_match(key, list(col_ids.keys()))
        if target and target != col:
            return col_ids[target][idx % len(col_ids[target])]
        return 100 + idx + 1
    if ptype == "number":
        return round(1.5 * (idx + 1), 1)
    if ptype == "boolean":
        return idx % 2 == 0
    if ptype == "array":
        item_t = (prop.get("items") or {}).get("type", "string")
        if item_t == "integer":
            target = _stem_match(key, list(col_ids.keys()))
            if target and target != col:
                return [col_ids[target][idx % len(col_ids[target])]]
            return [col_ids[col][idx]]
        return [f"{key}_{idx + 1}"]
    if ptype == "object":
        return {"x": 10.7 + idx * 0.01, "y": 59.9 + idx * 0.01}
    # String synthesis
    if "dato" in klow or "date" in klow or "tid" in klow:
        return f"2025-02-0{idx + 1}T09:00:00Z"
    if "referanse" in klow or "ref" in klow:
        return f"REF-{col[:3].upper()}-0{idx + 1}"
    if "fil" in klow or "file" in klow:
        return f"vedlegg_{idx + 1}.pdf"
    if "status" in col and ("navn" in klow or "name" in klow):
        return STATUS_NAMES[idx % len(STATUS_NAMES)]
    if "ansatt" in col and ("navn" in klow or "name" in klow):
        return PERSON_NAMES[idx % len(PERSON_NAMES)]
    if "navn" in klow or "name" in klow or "tittel" in klow or "title" in klow:
        return f"{col.capitalize()} {SAMPLE_NAMES[idx % len(SAMPLE_NAMES)]}"
    if "beskrivelse" in klow or "description" in klow:
        return f"Syntetisk {col} oppgave {SAMPLE_NAMES[idx % len(SAMPLE_NAMES)]} #{idx + 1}"
    return f"{col}_{key}_{idx + 1}"


def _build_filter_map(arg_props: dict[str, Any], row_keys: list[str]) -> dict[str, str]:
    fmap: dict[str, str] = {}
    norm_rows = {_norm(k): k for k in row_keys}
    for arg in arg_props:
        na = _norm(arg)
        if na in norm_rows:
            fmap[arg] = norm_rows[na]
            continue
        for suf in ("er", "ene", "s", "fra", "til", "from", "to"):
            if na.endswith(suf) and len(na) > len(suf) + 2:
                stem = na[: -len(suf)]
                for nk, rk in norm_rows.items():
                    if nk == stem or nk == f"{stem}id" or nk.startswith(stem):
                        fmap[arg] = rk
                        break
                if arg in fmap:
                    break
    return fmap


def generate_sandbox_fixtures(polished: PolishResult) -> dict[str, Any]:
    """Infer relational collections, foreign keys, and tool handlers automatically from polished ToolSpecs."""
    col_schemas: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    tool_targets: dict[str, Any] = {}

    # 1. Discover collections and merge observed property schemas across tools
    for t in polished.tools:
        if t.selector and t.routes:
            for val, rinfo in t.routes.items():
                col = val if t.name == "reference_data" else (
                    _norm(t.name.replace("_by_parent", "")) if t.name.endswith("_by_parent") else _collection_from_route(rinfo["route"])
                )
                col_schemas[col].setdefault("id", {"type": "integer"})
                col_schemas[col].setdefault("navn", {"type": "string"})
                item_props = ((t.output_schema.get("items") or t.output_schema).get("properties") or {})
                for k, v in item_props.items():
                    col_schemas[col].setdefault(k, v)
                if t.name.endswith("_by_parent"):
                    col_schemas[col].setdefault("parent", {"type": "string"})
                    col_schemas[col].setdefault("parentId", {"type": "integer"})
                    col_schemas[col].setdefault("filnavn", {"type": "string"})
        else:
            rinfo = t.routes.get("default") or {}
            route = rinfo.get("route", f"/{t.name}")
            col = _collection_from_route(route)
            col_schemas[col].setdefault("id", {"type": "integer"})
            col_schemas[col].setdefault("navn", {"type": "string"})
            item_props = ((t.output_schema.get("items") or t.output_schema).get("properties") or {})
            for k, v in item_props.items():
                col_schemas[col].setdefault(k, v)
            if not t.read_only:
                for k, v in ((t.input_schema.get("properties") or {}).items()):
                    if k != "id":
                        col_schemas[col].setdefault(k, v)
            tool_targets[t.name] = (col, rinfo)

    # 2. Populate deterministic synthetic rows with consistent foreign-key IDs
    col_list = sorted(col_schemas.keys())
    col_ids = {c: [100 * (ci + 1) + r + 1 for r in range(4)] for ci, c in enumerate(col_list)}
    collections: dict[str, list[dict[str, Any]]] = {}

    for col in col_list:
        rows: list[dict[str, Any]] = []
        props = col_schemas[col]
        for idx in range(4):
            row = {"id": col_ids[col][idx]}
            for k, p in list(props.items())[:14]:
                if k == "id":
                    continue
                row[k] = _synth_value(col, k, p, idx, col_ids)
            rows.append(row)
        collections[col] = rows

    # Ensure parent-scoped collections (like vedlegg_by_parent) have matching rows for every parent enum!
    for t in polished.tools:
        if t.selector == "parent" and t.name.endswith("_by_parent"):
            col = _norm(t.name.replace("_by_parent", ""))
            parent_rows: list[dict[str, Any]] = []
            pid = 801
            for pval in (t.input_schema["properties"][t.selector].get("enum") or []):
                pcol = _norm(pval)
                target_id = col_ids[pcol][0] if pcol in col_ids else 501
                parent_rows.append({"id": pid, "parent": pval, "parentId": target_id, "filnavn": f"{pval}_dokument_{pid}.pdf"})
                pid += 1
            collections[col] = parent_rows

    # 3. Wire handlers for every tool & selector branch
    handlers: dict[str, dict[str, Any]] = {}
    for t in polished.tools:
        arg_props = (t.input_schema or {}).get("properties") or {}
        if t.selector and t.routes:
            branches: dict[str, dict[str, Any]] = {}
            for val, rinfo in t.routes.items():
                col = val if t.name == "reference_data" else (
                    _norm(t.name.replace("_by_parent", "")) if t.name.endswith("_by_parent") else _collection_from_route(rinfo["route"])
                )
                row_keys = list(collections.get(col, [{}])[0].keys())
                fmap = _build_filter_map({k: v for k, v in arg_props.items() if k != t.selector}, row_keys)
                if t.name.endswith("_by_parent"):
                    fmap = {"parent": "parent", "id": "parentId"}
                bcfg: dict[str, Any] = {"op": "list", "collection": col, "filters": fmap}
                vlow = val.lower()
                if "pagin" in vlow:
                    bcfg["wrap_paginated"] = True
                elif "count" in vlow:
                    bcfg["count_only"] = True
                elif "geo" in vlow:
                    bcfg["geojson"] = True
                branches[val] = bcfg
            handlers[t.name] = {"op": "selector", "arg": t.selector, "branches": branches}
            continue

        col, rinfo = tool_targets[t.name]
        method = str(rinfo.get("method", "GET")).upper()
        path_params: list[str] = list(rinfo.get("path_params") or [])
        row_keys = list(collections.get(col, [{}])[0].keys())

        if not t.read_only:
            if method in {"PUT", "PATCH"} and path_params:
                handlers[t.name] = {"op": "update", "collection": col, "id_arg": path_params[0], "id_field": "id"}
            else:
                handlers[t.name] = {"op": "create", "collection": col}
        elif path_params:
            id_arg = path_params[0]
            id_field = id_arg if id_arg in row_keys else ("eksternReferanse" if "ref" in id_arg.lower() and "eksternReferanse" in row_keys else "id")
            if t.output_schema.get("type") == "array":
                fmap = _build_filter_map(arg_props, row_keys)
                handlers[t.name] = {"op": "list", "collection": col, "filters": fmap}
            else:
                handlers[t.name] = {"op": "get", "collection": col, "id_arg": id_arg, "id_field": id_field}
        else:
            fmap = _build_filter_map(arg_props, row_keys)
            cfg: dict[str, Any] = {"op": "list", "collection": col, "filters": fmap}
            if "pagin" in t.name:
                cfg["wrap_paginated"] = True
            handlers[t.name] = cfg

    return {"next_id": 9001, "collections": collections, "handlers": handlers}


def generate_benchmark_tasks(polished: PolishResult, fixtures: dict[str, Any]) -> list[TaskItem]:
    """Auto-generate verified single-turn & multi-turn lookup-first tasks from tools, fixtures, and confusion pairs."""
    sb = StatefulSandbox(polished.tools, fixtures)
    sib_map: dict[str, list[str]] = defaultdict(list)
    for pair in polished.confusion_pairs:
        sib_map[pair["a"]].append(pair["b"])
        sib_map[pair["b"]].append(pair["a"])

    tasks: list[TaskItem] = []
    idx = 0

    def add_verified_task(
        split: str,
        prompt: str,
        target_tools: list[str],
        calls: list[dict[str, Any]],
        *,
        expected_args: dict[str, dict[str, Any]] | None = None,
        forbidden: list[str] | None = None,
        req_lookups: list[str] | None = None,
        read_only: bool = True,
        state_exp: dict[str, Any] | None = None,
        category: str = "routing",
    ) -> None:
        nonlocal idx
        sb.reset()
        last_res: Any = None
        for turn, c in enumerate(calls, start=1):
            st = sb.execute(ToolCall(c["name"], c["arguments"]), turn=turn)
            if not st.ok:
                return
            last_res = st.result
        # Build a concise, strictly grounded reference reply from actual tool outputs
        ref, req_terms = _build_grounded_reference(last_res, target_tools[-1], read_only)
        idx += 1
        tasks.append(
            TaskItem(
                id=f"auto_{split[:2]}_{idx:03d}",
                split=split,
                prompt=prompt,
                reference=ref,
                metadata={
                    "category": category,
                    "target_tools": target_tools,
                    "expected_args": expected_args or {},
                    "forbidden_tools": [f for f in (forbidden or []) if f not in target_tools and f not in (req_lookups or [])][:4],
                    "require_lookup_before_target": req_lookups or [],
                    "read_only_task": read_only,
                    "state_expectation": state_exp or {},
                    "required_reply_terms": req_terms,
                    "reference_calls": calls,
                },
            )
        )

    handlers = fixtures.get("handlers") or {}
    cols = fixtures.get("collections") or {}

    # 1. Selector tools (generate 1 train + 1 eval task across branches!)
    for t in polished.tools:
        h = handlers.get(t.name) or {}
        if t.selector and h.get("op") == "selector":
            branches = list((h.get("branches") or {}).items())
            for bi, (bval, bcfg) in enumerate(branches):
                split = "eval" if bi % 3 == 1 else "train"
                col = bcfg.get("collection", "")
                rows = cols.get(col) or []
                args: dict[str, Any] = {t.selector: bval}
                if t.selector == "parent" and rows:
                    match = next((r for r in rows if r.get("parent") == bval), rows[0])
                    args["id"] = match.get("parentId", 501)
                    child_label = t.name.replace("_by_parent", "").replace("_", " ")
                    prompt = f"Hvilke {child_label} finnes på {bval} med ID {args['id']}?"
                elif t.name == "reference_data":
                    prompt = f"Hvilke {bval} er tilgjengelige i oppslagstabellene?"
                else:
                    res_label = t.name.replace("_view", "").replace("_", " ")
                    prompt = f"Vis {res_label} i formatet «{bval}»."
                add_verified_task(
                    split, prompt, [t.name], [{"name": t.name, "arguments": args}],
                    expected_args={t.name: args}, forbidden=sib_map.get(t.name, []),
                    category="selector_boundary",
                )
            continue

        # 2. Single-item GET tools (train uses row 0, eval uses row 1 -> zero ID overlap!)
        if t.read_only and h.get("op") == "get":
            col = h.get("collection", "")
            rows = cols.get(col) or []
            id_arg = h.get("id_arg", "id")
            id_field = h.get("id_field", "id")
            req_keys = list((t.input_schema or {}).get("required") or [])
            props = (t.input_schema or {}).get("properties") or {}
            for ri, split in ((0, "train"), (1, "eval")):
                if ri >= len(rows):
                    continue
                val = rows[ri].get(id_field)
                if val is None:
                    continue
                call_args: dict[str, Any] = {id_arg: val}
                for rk in req_keys:
                    if rk not in call_args:
                        ps = props.get(rk) or {}
                        if "enum" in ps and ps["enum"]:
                            call_args[rk] = ps["enum"][ri % len(ps["enum"])]
                        elif ps.get("type") == "integer":
                            call_args[rk] = 10 + ri
                        elif ps.get("type") == "number":
                            call_args[rk] = 10.5 + ri
                        else:
                            call_args[rk] = f"val_{ri + 1}"
                label = t.name.removeprefix("get_").replace("_", " ")
                extra = ", ".join(f"{k}={v}" for k, v in call_args.items())
                prompt = f"Vis detaljene for {label} ({extra})."
                add_verified_task(
                    split, prompt, [t.name], [{"name": t.name, "arguments": call_args}],
                    expected_args={t.name: call_args}, forbidden=sib_map.get(t.name, []),
                    category="sibling_confusion",
                )
            continue

        # 3. List tools (parameterless / simple list)
        if t.read_only and h.get("op") == "list":
            req = (t.input_schema or {}).get("required") or []
            if not req:
                split = "eval" if idx % 4 == 0 else "train"
                label = t.name.removeprefix("list_").removeprefix("get_").replace("_", " ")
                prompt = f"Hvilke {label} finnes i systemet?"
                add_verified_task(
                    split, prompt, [t.name], [{"name": t.name, "arguments": {}}],
                    forbidden=sib_map.get(t.name, []), category="routing",
                )

    # 4. Auto-generated MULTI-TURN LOOKUP-FIRST tasks (read & write via foreign keys!)
    lookup_tools: dict[str, tuple[str, dict[str, Any]]] = {}
    for t in polished.tools:
        h = handlers.get(t.name) or {}
        if t.read_only and h.get("op") == "list" and not ((t.input_schema or {}).get("required") or []):
            lookup_tools[h.get("collection", "")] = (t.name, {})
        elif t.name == "reference_data":
            for bval, bcfg in (h.get("branches") or {}).items():
                lookup_tools[bcfg.get("collection", "")] = ("reference_data", {"kind": bval})

    for t in polished.tools:
        if t.read_only:
            continue
        h = handlers.get(t.name) or {}
        col = h.get("collection", "")
        props = (t.input_schema or {}).get("properties") or {}
        # Find a foreign-key integer argument whose target collection has a lookup tool
        fk_arg, fk_col = None, None
        for pname, pschema in props.items():
            if pschema.get("type") == "integer" and pname.lower().endswith("id"):
                target_col = _stem_match(pname, list(lookup_tools.keys()))
                if target_col and target_col != col and cols.get(target_col):
                    fk_arg, fk_col = pname, target_col
                    break
        if not fk_arg or not fk_col:
            continue
        ltool, largs = lookup_tools[fk_col]
        for ri, split in ((0, "train"), (1, "eval")):
            if ri >= len(cols[fk_col]):
                continue
            row = cols[fk_col][ri]
            entity_name = row.get("navn") or row.get("name") or str(row["id"])
            write_args: dict[str, Any] = {fk_arg: row["id"]}
            if "beskrivelse" in props:
                write_args["beskrivelse"] = f"Auto-oppgave for {entity_name}"
            elif "navn" in props:
                write_args["navn"] = f"Ny {col} for {entity_name}"
            for req in (t.input_schema or {}).get("required") or []:
                if req not in write_args:
                    if h.get("op") == "update" and req == h.get("id_arg") and cols.get(col):
                        write_args[req] = cols[col][ri % len(cols[col])]["id"]
                    else:
                        write_args[req] = f"val_{ri}"
            action_verb = "Oppdater" if h.get("op") == "update" else "Opprett en ny"
            res_label = col.replace("_", " ")
            id_hint = f" med ID {write_args[h['id_arg']]}" if h.get("op") == "update" and h.get("id_arg") in write_args else ""
            prompt = f"{action_verb} {res_label}{id_hint} koblet til «{entity_name}»."
            state_exp: dict[str, Any] = {"op": h.get("op", "create"), "collection": col, "fields": {fk_arg: row["id"]}}
            if h.get("op") == "update" and h.get("id_arg") in write_args:
                state_exp["target_id"] = write_args[h["id_arg"]]
            add_verified_task(
                split,
                prompt,
                [t.name],
                [{"name": ltool, "arguments": largs}, {"name": t.name, "arguments": write_args}],
                expected_args={t.name: {fk_arg: row["id"]}},
                forbidden=sib_map.get(t.name, []),
                req_lookups=[ltool],
                read_only=False,
                state_exp=state_exp,
                category="multiturn_write",
            )

    return tasks


def _build_grounded_reference(result: Any, tool_name: str, read_only: bool) -> tuple[str, list[str]]:
    if isinstance(result, dict):
        if "antall" in result:
            cnt = str(result["antall"])
            return f"Resultatet fra {tool_name} viser {cnt} treff.", [cnt]
        if "id" in result and not read_only:
            rid = str(result["id"])
            return f"Handlingen via {tool_name} ble utført med ID {rid}.", [rid]
        if "navn" in result:
            return f"Fant {result['navn']} (ID {result.get('id', '')}) via {tool_name}.", [str(result["navn"])]
        if "features" in result:
            n = str(len(result["features"]))
            return f"GeoJSON-resultatet fra {tool_name} inneholder {n} objekter.", []
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict):
            label = first.get("navn") or first.get("filnavn") or first.get("beskrivelse") or str(first.get("id", ""))
            if label:
                return f"Fant {len(result)} treff via {tool_name}, inkludert {label}.", [str(label)]
        return f"Fant {len(result)} treff via {tool_name}: {json.dumps(result[:3], ensure_ascii=False)}.", []
    return f"Forespørselen ble besvart ved hjelp av {tool_name}.", []
