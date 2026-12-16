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
    segs = [s for s in route.strip("/").split("/") if s and s.lower() not in {"api", "v1", "v2", "v3"} and "{" not in s]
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
        if arg.endswith(("_name", "_names")):
            continue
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
    """Infer relational collections, foreign keys, smart_find dispatch, and workflow handlers."""
    col_schemas: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    tool_targets: dict[str, Any] = {}

    for t in polished.tools:
        if "workflow" in t.routes:
            continue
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
            col = _collection_from_route(rinfo.get("route", f"/{t.name}"))
            col_schemas[col].setdefault("id", {"type": "integer"})
            col_schemas[col].setdefault("navn", {"type": "string"})
            item_props = ((t.output_schema.get("items") or t.output_schema).get("properties") or {})
            for k, v in item_props.items():
                col_schemas[col].setdefault(k, v)
            if not t.read_only:
                for k, v in ((t.input_schema.get("properties") or {}).items()):
                    if k != "id" and not k.endswith("_name"):
                        col_schemas[col].setdefault(k, v)
            tool_targets[t.name] = (col, rinfo)

    col_list = sorted(col_schemas.keys())
    col_ids = {c: [100 * (ci + 1) + r + 1 for r in range(4)] for ci, c in enumerate(col_list)}
    collections: dict[str, list[dict[str, Any]]] = {}

    for col in col_list:
        rows = []
        for idx in range(4):
            row = {"id": col_ids[col][idx]}
            for k, p in list(col_schemas[col].items())[:14]:
                if k != "id":
                    row[k] = _synth_value(col, k, p, idx, col_ids)
            rows.append(row)
        collections[col] = rows

    for t in polished.tools:
        if t.selector == "parent" and t.name.endswith("_by_parent"):
            col = _norm(t.name.replace("_by_parent", ""))
            parent_rows, pid = [], 801
            for pval in (t.input_schema["properties"][t.selector].get("enum") or []):
                pcol = _norm(pval)
                tid = col_ids[pcol][0] if pcol in col_ids else 501
                parent_rows.append({"id": pid, "parent": pval, "parentId": tid, "filnavn": f"{pval}_dokument_{pid}.pdf"})
                pid += 1
            collections[col] = parent_rows

    handlers: dict[str, dict[str, Any]] = {}
    for t in polished.tools:
        if "workflow" in t.routes:
            handlers[t.name] = {"op": "workflow_forecast"}
            continue
        arg_props = (t.input_schema or {}).get("properties") or {}
        if t.selector and t.routes:
            is_smart = t.name.startswith("find_")
            branches: dict[str, dict[str, Any]] = {}
            for val, rinfo in t.routes.items():
                col = val if t.name == "reference_data" else (
                    _norm(t.name.replace("_by_parent", "")) if t.name.endswith("_by_parent") else _collection_from_route(rinfo["route"])
                )
                row_keys = list(collections.get(col, [{}])[0].keys())
                path_params = list(rinfo.get("path_params") or [])
                vlow = val.lower()
                if is_smart and path_params and len(path_params) == 1 and ("get_by_id" in vlow or vlow.startswith("by_")):
                    id_arg = path_params[0]
                    id_field = id_arg if id_arg in row_keys else ("eksternReferanse" if "ref" in id_arg.lower() and "eksternReferanse" in row_keys else "id")
                    bcfg: dict[str, Any] = {"op": "get", "collection": col, "id_arg": id_arg, "id_field": id_field, "match_params": path_params}
                else:
                    fmap = _build_filter_map({k: v for k, v in arg_props.items() if k != t.selector}, row_keys)
                    if t.name.endswith("_by_parent"):
                        fmap = {"parent": "parent", "id": "parentId"}
                    bcfg = {"op": "list", "collection": col, "filters": fmap, "match_params": path_params}
                    if "pagin" in vlow:
                        bcfg["wrap_paginated"] = True
                    elif "count" in vlow:
                        bcfg["count_only"] = True
                    elif "geo" in vlow:
                        bcfg["geojson"] = True
                    raw_res = dict(rinfo.get("auto_resolve") or {})
                    if raw_res:
                        wired_res = {}
                        for alias, rm in raw_res.items():
                            lcol = _norm(str(rm.get("collection") or rm.get("lookup_kind") or str(rm.get("lookup_tool", "")).removeprefix("find_").removeprefix("list_").removeprefix("get_")))
                            if lcol in collections:
                                wired_res[alias] = {**rm, "collection": lcol}
                        if wired_res:
                            bcfg["auto_resolve"] = wired_res
                branches[val] = bcfg
            handlers[t.name] = {"op": "smart_find" if is_smart else "selector", "arg": t.selector, "branches": branches}
            continue

        col, rinfo = tool_targets[t.name]
        method = str(rinfo.get("method", "GET")).upper()
        path_params = list(rinfo.get("path_params") or [])
        row_keys = list(collections.get(col, [{}])[0].keys())

        if not t.read_only:
            raw_res = dict(rinfo.get("auto_resolve") or {})
            wired_res = {}
            for alias, rm in raw_res.items():
                lcol = _norm(str(rm.get("collection") or rm.get("lookup_kind") or str(rm.get("lookup_tool", "")).removeprefix("find_").removeprefix("list_").removeprefix("get_")))
                if lcol in collections:
                    wired_res[alias] = {**rm, "collection": lcol}
            hcfg: dict[str, Any] = (
                {"op": "update", "collection": col, "id_arg": path_params[0], "id_field": "id"}
                if method in {"PUT", "PATCH"} and path_params
                else {"op": "create", "collection": col}
            )
            if wired_res:
                hcfg["auto_resolve"] = wired_res
            handlers[t.name] = hcfg
        elif path_params:
            id_arg = path_params[0]
            id_field = id_arg if id_arg in row_keys else "id"
            handlers[t.name] = {"op": "get", "collection": col, "id_arg": id_arg, "id_field": id_field}
        else:
            handlers[t.name] = {"op": "list", "collection": col, "filters": _build_filter_map(arg_props, row_keys)}

    return {"next_id": 9001, "collections": collections, "handlers": handlers}


def generate_benchmark_tasks(polished: PolishResult, fixtures: dict[str, Any]) -> list[TaskItem]:
    """Auto-generate verified tasks covering smart_find, workflows, selectors, and auto-resolved writes."""
    sb = StatefulSandbox(polished.tools, fixtures)
    sib_map: dict[str, list[str]] = defaultdict(list)
    for pair in polished.confusion_pairs:
        sib_map[pair["a"]].append(pair["b"])
        sib_map[pair["b"]].append(pair["a"])

    tasks: list[TaskItem] = []
    idx = 0

    def add_task(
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

    for t in polished.tools:
        h = handlers.get(t.name) or {}

        # Composite workflow tool (e.g. get_forecast_by_location)
        if h.get("op") == "workflow_forecast":
            for split, lat, lon, hr in (("train", 38.8894, -77.0352, False), ("eval", 40.7128, -74.0060, True)):
                kind = "time-for-time værmelding" if hr else "7-dagers værmelding"
                add_task(
                    split,
                    f"Hent {kind} for koordinatene breddegrad {lat}, lengdegrad {lon}.",
                    [t.name],
                    [{"name": t.name, "arguments": {"latitude": lat, "longitude": lon, "hourly": hr}}],
                    expected_args={t.name: {"latitude": lat, "longitude": lon}},
                    forbidden=sib_map.get(t.name, []),
                    category="composite_workflow",
                )
            continue

        # Smart consolidated find_<resource> tools: put BOTH list/search AND by-ID/sub-view tasks in train & eval (disjoint IDs)
        if h.get("op") == "smart_find":
            res_label = t.name.removeprefix("find_").replace("_", " ")
            branches = h.get("branches") or {}
            add_task(
                "train",
                f"Finn og list {res_label} i systemet.",
                [t.name],
                [{"name": t.name, "arguments": {}}],
                forbidden=sib_map.get(t.name, []),
                category="consolidated_find",
            )
            get_branch = next(((bn, bc) for bn, bc in branches.items() if bc.get("op") == "get"), None)
            if get_branch:
                _, bc = get_branch
                rows = cols.get(bc["collection"]) or []
                for ri, split in ((0, "train"), (1, "eval")):
                    if ri >= len(rows):
                        continue
                    val = rows[ri].get(bc["id_field"])
                    if val is not None:
                        add_task(
                            split,
                            f"Hent detaljene for {res_label} med {bc['id_arg']} = {val}.",
                            [t.name],
                            [{"name": t.name, "arguments": {bc["id_arg"]: val}}],
                            expected_args={t.name: {bc["id_arg"]: val}},
                            forbidden=sib_map.get(t.name, []),
                            category="consolidated_find",
                        )
            else:
                alts = [bn for bn in branches if bn not in {"list", "paginert"}]
                if alts:
                    for ai, split in ((0, "train"), (min(1, len(alts) - 1), "eval")):
                        alt = alts[ai]
                        add_task(
                            split,
                            f"Vis {res_label} med visning «{alt}».",
                            [t.name],
                            [{"name": t.name, "arguments": {"view": alt}}],
                            expected_args={t.name: {"view": alt}},
                            forbidden=sib_map.get(t.name, []),
                            category="consolidated_find",
                        )
            continue

        # Explicit selector tools (reference_data, vedlegg_by_parent)
        if t.selector and h.get("op") == "selector":
            for bi, (bval, bcfg) in enumerate((h.get("branches") or {}).items()):
                split = "eval" if bi % 3 == 1 else "train"
                rows = cols.get(bcfg.get("collection", "")) or []
                args: dict[str, Any] = {t.selector: bval}
                if t.selector == "parent" and rows:
                    match = next((r for r in rows if r.get("parent") == bval), rows[0])
                    args["id"] = match.get("parentId", 501)
                    prompt = f"Hvilke {t.name.replace('_by_parent', '')} finnes på {bval} med ID {args['id']}?"
                else:
                    prompt = f"Hvilke {bval} er tilgjengelige i oppslagstabellene?"
                add_task(
                    split, prompt, [t.name], [{"name": t.name, "arguments": args}],
                    expected_args={t.name: args}, forbidden=sib_map.get(t.name, []),
                    category="selector_boundary",
                )
            continue

        # Auto-resolved write tools (single-turn name-to-ID resolution inside server!)
        if not t.read_only and h.get("auto_resolve"):
            col = h.get("collection", "")
            alias, rmeta = next(iter(h["auto_resolve"].items()))
            target_col = rmeta["collection"]
            target_arg = rmeta["target_arg"]
            props = (t.input_schema or {}).get("properties") or {}
            for ri, split in ((0, "train"), (1, "eval")):
                rows = cols.get(target_col) or []
                if ri >= len(rows):
                    continue
                ename = rows[ri].get("navn") or rows[ri].get("name") or str(rows[ri]["id"])
                wargs: dict[str, Any] = {alias: ename}
                if "beskrivelse" in props:
                    wargs["beskrivelse"] = f"Oppgave for {ename}"
                elif "navn" in props:
                    wargs["navn"] = f"Ny {col} for {ename}"
                if h.get("op") == "update" and h.get("id_arg") and cols.get(col):
                    wargs[h["id_arg"]] = cols[col][ri % len(cols[col])]["id"]
                verb = "Oppdater" if h.get("op") == "update" else "Opprett en ny"
                id_txt = f" med ID {wargs[h['id_arg']]}" if h.get("op") == "update" and h.get("id_arg") in wargs else ""
                state_exp: dict[str, Any] = {"op": h.get("op", "create"), "collection": col, "fields": {target_arg: rows[ri]["id"]}}
                if h.get("op") == "update" and h.get("id_arg") in wargs:
                    state_exp["target_id"] = wargs[h["id_arg"]]
                add_task(
                    split,
                    f"{verb} {col}{id_txt} koblet til «{ename}».",
                    [t.name],
                    [{"name": t.name, "arguments": wargs}],
                    forbidden=sib_map.get(t.name, []),
                    read_only=False,
                    state_exp=state_exp,
                    category="auto_resolved_write",
                )
            continue

        # Remaining standalone reads
        if t.read_only and h.get("op") == "list" and not ((t.input_schema or {}).get("required") or []):
            label = t.name.removeprefix("list_").removeprefix("get_").replace("_", " ")
            add_task(
                "eval" if idx % 3 == 0 else "train",
                f"Hvilke {label} finnes i systemet?",
                [t.name],
                [{"name": t.name, "arguments": {}}],
                forbidden=sib_map.get(t.name, []),
                category="routing",
            )

    # Borrowing-word sibling stress tasks (eval): target A while borrowing domain terms from sibling B
    tools_by_name = {t.name: t for t in polished.tools}
    seen_borrowing: set[tuple[str, str]] = set()
    for pair in polished.confusion_pairs:
        if len(seen_borrowing) >= 8:
            break
        a_name, b_name = pair["a"], pair["b"]
        for target_name, sib_name in ((a_name, b_name), (b_name, a_name)):
            if len(seen_borrowing) >= 8 or (target_name, sib_name) in seen_borrowing:
                continue
            target = tools_by_name.get(target_name)
            sib = tools_by_name.get(sib_name)
            if not target or not sib or not target.read_only:
                continue
            h = handlers.get(target_name) or {}
            t_label = target_name.removeprefix("find_").removeprefix("list_").removeprefix("get_").replace("_", " ")
            s_terms = pair.get("shared_terms") or []
            cue = s_terms[0].replace("_", " ") if s_terms else sib_name.replace("_", " ")
            call_args: dict[str, Any] | None = None
            prompt: str = ""
            if h.get("op") == "smart_find":
                call_args = {}
                prompt = f"Vis en oversikt over {t_label} knyttet til {cue}, kun oppslag."
            elif h.get("op") == "list" and not ((target.input_schema or {}).get("required") or []):
                call_args = {}
                prompt = f"Hent hele listen over {t_label} (inkludert felt som {cue}) på tvers av systemet."
            elif h.get("op") == "selector" and target.selector:
                b_items = list((h.get("branches") or {}).items())
                if b_items:
                    bval, bcfg = b_items[0]
                    call_args = {target.selector: bval}
                    if target.selector == "parent":
                        rows = cols.get(bcfg.get("collection", "")) or []
                        match = next((r for r in rows if r.get("parent") == bval), rows[0] if rows else None)
                        if not match:
                            continue
                        call_args["id"] = match.get("parentId", 501)
                        prompt = f"Hent alle {t_label.replace(' by parent', '')} ({cue}) kun for {bval} med ID {call_args['id']}."
                    else:
                        prompt = f"Hent oppslagstabellen for {bval} ({cue}) fra referansedata."
            elif h.get("op") == "get":
                rows = cols.get(h.get("collection", "")) or []
                if rows:
                    id_field = h.get("id_field", "id")
                    id_arg = h.get("id_arg", "id")
                    val = rows[0].get(id_field)
                    if val is not None:
                        call_args = {id_arg: val}
                        prompt = f"Hent ett enkelt oppslag for {t_label} ({cue}) med {id_arg} = {val}."
            if call_args is None:
                continue
            before = len(tasks)
            add_task(
                "eval",
                prompt,
                [target_name],
                [{"name": target_name, "arguments": call_args}],
                expected_args={target_name: call_args} if call_args else None,
                forbidden=[sib_name] + [x for x in sib_map.get(target_name, []) if x != sib_name],
                category="sibling_borrowing",
            )
            if len(tasks) > before:
                tasks[-1].metadata["borrowing_sibling"] = sib_name
                tasks[-1].metadata["confusion_pair"] = sorted([target_name, sib_name])
                seen_borrowing.add((target_name, sib_name))

    return tasks


def _build_grounded_reference(result: Any, tool_name: str, read_only: bool) -> tuple[str, list[str]]:
    if isinstance(result, dict):
        if "periods" in result and result["periods"]:
            fc = result["periods"][0].get("shortForecast", "")
            return f"Værmelding fra {tool_name}: {fc} ({result['periods'][0].get('temperature')} C).", [fc] if fc else []
        if "antall" in result:
            cnt = str(result["antall"])
            return f"Resultatet fra {tool_name} viser {cnt} treff.", [cnt]
        if "id" in result and not read_only:
            rid = str(result["id"])
            return f"Handlingen via {tool_name} ble utført med ID {rid}.", [rid]
        if "navn" in result:
            return f"Fant {result['navn']} (ID {result.get('id', '')}) via {tool_name}.", [str(result["navn"])]
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict):
            label = first.get("navn") or first.get("filnavn") or first.get("beskrivelse") or str(first.get("id", ""))
            if label:
                return f"Fant {len(result)} treff via {tool_name}, inkludert {label}.", [str(label)]
        return f"Fant {len(result)} treff via {tool_name}: {json.dumps(result[:3], ensure_ascii=False)}.", []
    return f"Forespørselen ble besvart ved hjelp av {tool_name}.", []
