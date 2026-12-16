from __future__ import annotations

import json
import os
import re
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .schema import RawOperation, ToolSpec

EXCLUDE_ROUTE_RE = re.compile(
    r"/(download|file|blob|stream|webhook|oauth|token|login|logout|health|ping|metrics|"
    r"ekstern|external|partner|internal|backoffice|icons|thumbnails|schema|openapi|"
    r"queues|profilers|glossary|debug|telemetry)(?:/|$)",
    re.I,
)
LOW_VALUE_SUFFIX_RE = re.compile(r"/(types|locations|codes|categories)$", re.I)
PATH_ONLY_RE = re.compile(r"^\s*(Executes\s+)?(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/[\w{}\-./:]*\s*$", re.I)
GENERIC_TOKENS = frozenset({
    "api", "get", "list", "find", "create", "update", "delete", "by", "id",
    "view", "data", "all", "my", "v1", "v2", "mode", "parent", "kind", "me",
})
GENERIC_SCHEMA_KEYS = frozenset({
    "id", "navn", "name", "title", "tittel", "beskrivelse", "description",
    "status", "eraktiv", "erhistorisk", "active", "enabled", "type", "kode", "code",
})
VERB_PREFIXES = ("find_", "get_", "list_", "create_", "update_", "delete_")


@dataclass(frozen=True)
class PolishResult:
    tools: list[ToolSpec]
    plan: dict[str, Any]
    confusion_pairs: list[dict[str, Any]]
    excluded: dict[str, str]
    workflows: dict[str, Any]
    merged_count: int
    raw_count: int


def _snake(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return re.sub(r"_+", "_", s).lower()


def _human(s: str) -> str:
    return _snake(s).replace("_", " ").strip()


def _route_segments(route: str) -> list[str]:
    return [s for s in route.strip("/").split("/") if s and s.lower() not in {"api", "v1", "v2", "v3"}]


def _is_param_seg(seg: str) -> bool:
    return "{" in seg and "}" in seg


def _singular_root(w: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", w.lower())
    if len(w) > 5 and w.endswith("ene"):
        return w[:-3]
    if len(w) > 5 and w.endswith("er"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("e"):
        return w[:-1]
    if len(w) >= 5 and w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


def _split_verb(name: str) -> tuple[str, str]:
    for vp in VERB_PREFIXES:
        if name.startswith(vp):
            return vp[:-1], name[len(vp):]
    return "", name


def _extract_leaf_keys(schema: dict[str, Any], depth: int = 0) -> list[str]:
    if not isinstance(schema, dict) or depth > 3:
        return []
    if schema.get("type") == "array":
        return _extract_leaf_keys(schema.get("items") or {}, depth + 1)
    props = schema.get("properties")
    if not isinstance(props, dict) or not props:
        return []
    if len(props) <= 2:
        for v in props.values():
            if isinstance(v, dict) and v.get("type") == "array":
                inner = _extract_leaf_keys(v.get("items") or {}, depth + 1)
                if inner:
                    return inner
    return list(props.keys())


def _returns_sentence(schema: dict[str, Any], limit: int = 5) -> str:
    keys = _extract_leaf_keys(schema)[:limit]
    return f" Returns {', '.join(keys)}." if keys else ""


def _describe_param(pname: str, pschema: dict[str, Any], path_params: set[str]) -> str:
    existing = str(pschema.get("description") or "").strip()
    if existing:
        return existing
    ptype = str(pschema.get("type") or "string")
    enum_vals = pschema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return f"Allowed values: {', '.join(str(x) for x in enum_vals[:8])}."
    pl = pname.lower()
    hname = _human(pname)
    if pname in path_params or pl == "id":
        return "Target record identifier." if pl == "id" else f"Identifier for {hname}."
    if pl.endswith("id"):
        return f"Foreign-key identifier for {_human(pname[:-2])}."
    if any(k in pl for k in ("page", "side", "continuation", "cursor", "sort", "limit", "offset")):
        return f"Pagination or sorting option ({hname})."
    if any(k in pl for k in ("dato", "date", "tid", "time", "fra", "til", "from", "until", "since")):
        return f"Date or time filter bound ({hname})."
    if ptype == "array":
        item_t = str((pschema.get("items") or {}).get("type") or "string")
        return f"Optional list of {hname} IDs to filter by." if item_t == "integer" else f"Optional list of {hname} values."
    if ptype == "boolean":
        return f"Boolean flag for {hname}."
    if ptype in {"integer", "number"}:
        return f"Numeric value for {hname}."
    if ptype == "object":
        return f"Structured payload for {hname}."
    return f"Value for {hname}."


def _fill_param_descriptions(tool: ToolSpec) -> ToolSpec:
    props = dict((tool.input_schema or {}).get("properties") or {})
    if not props:
        return tool
    path_params: set[str] = set()
    for rinfo in (tool.routes or {}).values():
        if isinstance(rinfo, dict):
            path_params.update(rinfo.get("path_params") or [])
    new_props: dict[str, Any] = {}
    for pname, pschema in props.items():
        if isinstance(pschema, dict):
            updated = dict(pschema)
            updated["description"] = _describe_param(pname, updated, path_params)
            new_props[pname] = updated
        else:
            new_props[pname] = pschema
    return ToolSpec(
        name=tool.name,
        description=tool.description,
        input_schema={**tool.input_schema, "properties": new_props},
        output_schema=tool.output_schema,
        read_only=tool.read_only,
        destructive=tool.destructive,
        idempotent=tool.idempotent,
        selector=tool.selector,
        routes=tool.routes,
    )


def _exclusion_reason(op: RawOperation, keep_resources: set[str] | None = None) -> str | None:
    if op.deprecated:
        return "deprecated operation"
    if op.is_binary_response:
        return "binary file download (not JSON agent payload)"
    if op.is_multipart_upload:
        return "multipart file upload (binary stream)"
    if EXCLUDE_ROUTE_RE.search(op.route):
        return "non-core system/binary/telemetry/schema endpoint excluded by default"
    if op.method == "DELETE":
        return "destructive DELETE excluded by default (re-enable in catalog_plan.yaml if needed)"
    segs = _route_segments(op.route)
    if len(segs) >= 2 and LOW_VALUE_SUFFIX_RE.search(op.route) and op.method == "GET" and not op.path_params:
        return "low-level enum/type helper excluded by default"
    if keep_resources and segs:
        root = _snake(segs[0])
        if root not in keep_resources and not any(k in root for k in keep_resources):
            return f"outside --keep scope ({', '.join(sorted(keep_resources))})"
    return None


def _is_reference_table_op(op: RawOperation) -> bool:
    if op.method != "GET" or op.path_params:
        return False
    segs = _route_segments(op.route)
    if len(segs) != 1:
        return False
    req = (op.input_schema or {}).get("required") or []
    props = (op.input_schema or {}).get("properties") or {}
    if req or len(props) > 3:
        return False
    out = op.output_schema or {}
    if out.get("type") == "array":
        item_props = (out.get("items") or {}).get("properties") or {}
        if 0 < len(item_props) <= 10 and any(k.lower() in {"navn", "name", "tittel", "title", "kode", "code"} for k in item_props):
            return True
    return False


def _route_variant_key(op: RawOperation, root: str) -> str:
    segs = _route_segments(op.route)
    tail = segs[1:]
    if not tail:
        return "list"
    if len(tail) == 1 and _is_param_seg(tail[0]):
        return "get_by_id"
    non_param = [_snake(s) for s in tail if not _is_param_seg(s)]
    if non_param and _is_param_seg(tail[0]):
        return "_".join(non_param)
    parts = [
        ("by_" + _snake(s.replace("{", "").replace("}", ""))) if _is_param_seg(s) else _snake(s)
        for s in tail
    ]
    return "_".join(parts) or "list"


def _consolidate_resource_reads(root: str, ops: list[RawOperation]) -> tuple[ToolSpec, dict[str, Any]]:
    tname = f"find_{root}"
    props: dict[str, Any] = {}
    routes: dict[str, dict[str, Any]] = {}
    variant_names: list[str] = []
    used_keys: set[str] = set()

    specific_ids = [
        p for op in ops for p in op.path_params
        if p.lower() != "id" and p.lower().endswith("id")
    ]
    canonical_id = specific_ids[0] if len(set(specific_ids)) == 1 else None

    for op in ops:
        vkey = _route_variant_key(op, root)
        if vkey in used_keys:
            vkey = f"{vkey}_{len(used_keys)}"
        used_keys.add(vkey)
        variant_names.append(vkey)

        renames: dict[str, str] = {}
        mapped_path_params: list[str] = []
        for pp in op.path_params:
            if canonical_id and pp == "id":
                renames[canonical_id] = "id"
                mapped_path_params.append(canonical_id)
            else:
                mapped_path_params.append(pp)

        op_props = (op.input_schema or {}).get("properties") or {}
        for pname, pschema in op_props.items():
            exposed = canonical_id if (canonical_id and pname == "id" and "id" in op.path_params) else pname
            if exposed not in props:
                props[exposed] = dict(pschema)

        routes[vkey] = {
            "method": op.method,
            "route": op.route,
            "op_id": op.op_id,
            "arg_renames": renames,
            "path_params": mapped_path_params,
            "query_params": list(op.query_params),
            "has_body": op.has_body,
            "required_params": [canonical_id if (canonical_id and r == "id") else r for r in ((op.input_schema or {}).get("required") or [])],
        }

    view_list = ", ".join(variant_names[:6]) + (", ..." if len(variant_names) > 6 else "")
    merged_props: dict[str, Any] = {
        "view": {
            "type": "string",
            "enum": variant_names,
            "description": f"Optional sub-view ({view_list}). Omit to route from supplied ID or filter fields.",
        },
        **props,
    }
    label = root.replace("_", " ")
    out_schemas = [op.output_schema for op in ops if op.output_schema]
    best_out = out_schemas[0] if out_schemas else {}
    desc = f"Searches or fetches {label} ({view_list}).{_returns_sentence(best_out)}"
    spec = ToolSpec(
        name=tname,
        description=desc,
        input_schema={"type": "object", "properties": merged_props, "required": []},
        output_schema=best_out,
        read_only=True,
        destructive=False,
        idempotent=True,
        selector="view",
        routes=routes,
    )
    plan_entry = {"selector": "view", "mode": "smart_find", "operations": {k: routes[k]["op_id"] for k in variant_names}}
    return spec, plan_entry


def _merge_selector_tool(
    name: str,
    selector: str,
    title: str,
    branches: list[tuple[str, RawOperation, dict[str, str]]],
) -> ToolSpec:
    props: dict[str, Any] = {}
    needs: dict[str, list[str]] = defaultdict(list)
    routes: dict[str, dict[str, Any]] = {}

    for val, op, renames in branches:
        back = {old: new for new, old in renames.items()}
        op_props = (op.input_schema or {}).get("properties") or {}
        op_req = set((op.input_schema or {}).get("required") or [])
        for pname, pschema in op_props.items():
            key = back.get(pname, pname)
            props.setdefault(key, dict(pschema))
            if pname in op_req:
                needs[key].append(val)
        routes[val] = {
            "method": op.method,
            "route": op.route,
            "op_id": op.op_id,
            "arg_renames": renames,
            "path_params": list(op.path_params),
            "query_params": list(op.query_params),
            "has_body": op.has_body,
        }

    vals = [v for v, _, _ in branches]
    merged_props = {
        selector: {"type": "string", "enum": vals, "description": f"Select target: {', '.join(vals)}."},
        **props,
    }
    required = [selector, *[k for k, nlist in needs.items() if len(nlist) == len(vals)]]
    out_schemas = [op.output_schema for _, op, _ in branches if op.output_schema]
    best_out = out_schemas[0] if out_schemas else {}
    desc = f"{title} ({', '.join(vals)}).{_returns_sentence(best_out)}"
    return ToolSpec(
        name=name,
        description=desc,
        input_schema={"type": "object", "properties": merged_props, "required": required},
        output_schema=best_out,
        read_only=all(op.is_read_only for _, op, _ in branches),
        destructive=any(op.method in {"PUT", "PATCH", "DELETE"} for _, op, _ in branches),
        idempotent=all(op.method in {"GET", "PUT", "DELETE"} for _, op, _ in branches),
        selector=selector,
        routes=routes,
    )


def _disambiguate_long_prefixes(
    tools: list[ToolSpec],
    plan_tools: dict[str, Any],
) -> tuple[list[ToolSpec], dict[str, Any]]:
    by_verb: dict[str, list[ToolSpec]] = defaultdict(list)
    for t in tools:
        verb, _ = _split_verb(t.name)
        if verb:
            by_verb[verb].append(t)

    existing_names = {t.name for t in tools}
    renames: dict[str, str] = {}

    for verb, group in by_verb.items():
        roots = [(_split_verb(t.name)[1], t) for t in group]
        roots.sort(key=lambda x: len(x[0]))
        for short_root, short_t in roots:
            stem = _singular_root(short_root)
            if len(stem) < 4:
                continue
            for long_root, long_t in roots:
                if long_t.name == short_t.name or long_t.name in renames:
                    continue
                parts = long_root.split("_")
                if len(parts) >= 2 and _singular_root(parts[0]) == stem:
                    tail = "_".join(parts[1:])
                    if len(tail) >= 5:
                        candidate = f"{verb}_{tail}"
                        if candidate not in existing_names:
                            renames[long_t.name] = candidate
                            existing_names.add(candidate)

    if not renames:
        return tools, plan_tools

    new_tools = [
        ToolSpec(
            name=renames.get(t.name, t.name),
            description=t.description,
            input_schema=t.input_schema,
            output_schema=t.output_schema,
            read_only=t.read_only,
            destructive=t.destructive,
            idempotent=t.idempotent,
            selector=t.selector,
            routes=t.routes,
        )
        for t in tools
    ]
    new_plan = {renames.get(k, k): v for k, v in plan_tools.items()}
    return new_tools, new_plan


def _tool_route_root(tool: ToolSpec) -> str:
    if tool.name == "reference_data" or tool.name.endswith("_by_parent") or "workflow" in (tool.routes or {}):
        return tool.name
    for rinfo in (tool.routes or {}).values():
        if isinstance(rinfo, dict) and rinfo.get("route"):
            segs = _route_segments(str(rinfo["route"]))
            if segs:
                return _snake(segs[0])
    _, rest = _split_verb(tool.name)
    return rest


def _detect_auto_workflows(ops: list[RawOperation], tools: list[ToolSpec]) -> tuple[list[ToolSpec], dict[str, Any]]:
    workflows: dict[str, Any] = {}
    extra_tools: list[ToolSpec] = []

    has_points = next((o for o in ops if "/points/" in o.route.lower() and o.method == "GET"), None)
    has_grid_fc = next((o for o in ops if "/gridpoints/" in o.route.lower() and o.route.lower().endswith("/forecast")), None)
    has_grid_hr = next((o for o in ops if "/gridpoints/" in o.route.lower() and o.route.lower().endswith("/forecast/hourly")), None)
    if has_points and has_grid_fc:
        steps = [
            {"op_id": has_points.op_id, "method": "GET", "route": has_points.route, "bind": {"point": "{latitude},{longitude}"}},
            {"op_id": has_grid_fc.op_id, "method": "GET", "route": has_grid_fc.route, "from_prev": ["wfo", "gridX", "gridY"]},
        ]
        if has_grid_hr:
            steps.append({"op_id": has_grid_hr.op_id, "method": "GET", "route": has_grid_hr.route, "when": "hourly=true"})
        wf_tool = ToolSpec(
            name="get_forecast_by_location",
            description="Fetches a 7-day or hourly weather forecast directly from latitude and longitude.",
            input_schema={
                "type": "object",
                "properties": {
                    "latitude": {"type": "number", "description": "Latitude."},
                    "longitude": {"type": "number", "description": "Longitude."},
                    "hourly": {"type": "boolean", "description": "Set true for hourly forecast."},
                },
                "required": ["latitude", "longitude"],
            },
            output_schema=has_grid_fc.output_schema,
            read_only=True,
            destructive=False,
            idempotent=True,
            routes={"workflow": {"kind": "chain", "steps": steps}},
        )
        extra_tools.append(wf_tool)
        workflows["get_forecast_by_location"] = {"kind": "chain", "steps": [s["route"] for s in steps]}

    lookup_roots: dict[str, tuple[str, str | None, str]] = {}
    for t in tools:
        if t.name == "reference_data":
            for k in (t.input_schema.get("properties") or {}).get("kind", {}).get("enum") or []:
                lookup_roots[k] = ("reference_data", k, k)
        elif t.read_only and t.name.startswith(("find_", "list_", "get_")):
            route_root = _tool_route_root(t)
            lookup_roots[route_root] = (t.name, None, route_root)

    root_entries = [(_singular_root(lr), lr, ltriple) for lr, ltriple in lookup_roots.items()]
    root_entries.sort(key=lambda x: -len(x[0]))

    def _match_lookup(stem: str) -> tuple[str, str | None, str] | None:
        if len(stem) < 4:
            return None
        for sroot, _lroot, ltriple in root_entries:
            if len(sroot) >= 4 and (stem == sroot or stem.endswith(sroot)):
                return ltriple
        return None

    enriched_tools: list[ToolSpec] = []
    for t in tools:
        props = dict((t.input_schema or {}).get("properties") or {})
        resolvers: dict[str, dict[str, Any]] = {}

        if not t.read_only:
            own_path_params = set((t.routes.get("default") or {}).get("path_params") or [])
            for pname, pschema in list(props.items()):
                if pname in own_path_params:
                    continue
                if pschema.get("type") == "integer" and pname.lower().endswith("id"):
                    matched = _match_lookup(_singular_root(pname[:-2]))
                    if matched is not None:
                        ltool, lkind, lcol = matched
                        alias = f"{_snake(pname[:-2])}_name"
                        if alias not in props:
                            props[alias] = {
                                "type": "string",
                                "description": f"Optional name auto-resolved server-side to {pname}.",
                            }
                            resolvers[alias] = {
                                "target_arg": pname,
                                "lookup_tool": ltool,
                                "lookup_kind": lkind,
                                "collection": re.sub(r"[^a-z0-9]", "", lcol.lower()),
                                "is_list": False,
                            }
        elif t.name.startswith("find_"):
            own_stem = _singular_root(_tool_route_root(t))
            for pname, pschema in list(props.items()):
                if pschema.get("type") == "array" and (pschema.get("items") or {}).get("type") == "integer":
                    stem = _singular_root(pname)
                    if stem == own_stem:
                        continue
                    matched = _match_lookup(stem)
                    if matched is not None:
                        ltool, lkind, lcol = matched
                        alias = f"{_snake(pname)}_names"
                        if alias not in props:
                            props[alias] = {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": f"Optional names auto-resolved server-side to {pname} IDs.",
                            }
                            resolvers[alias] = {
                                "target_arg": pname,
                                "lookup_tool": ltool,
                                "lookup_kind": lkind,
                                "collection": re.sub(r"[^a-z0-9]", "", lcol.lower()),
                                "is_list": True,
                            }

        if resolvers:
            routes = dict(t.routes)
            if not t.read_only:
                default_r = dict(routes.get("default") or {})
                default_r["auto_resolve"] = resolvers
                routes["default"] = default_r
                desc = f"{t.description} Accepts *_name fields resolved server-side."
            else:
                routes = {k: ({**v, "auto_resolve": resolvers} if isinstance(v, dict) else v) for k, v in routes.items()}
                desc = f"{t.description} Accepts *_names filter arrays resolved server-side."
            workflows[t.name] = {"kind": "auto_resolve_fks", "resolvers": resolvers}
            enriched_tools.append(
                ToolSpec(
                    name=t.name,
                    description=desc,
                    input_schema={**t.input_schema, "properties": props},
                    output_schema=t.output_schema,
                    read_only=t.read_only,
                    destructive=t.destructive,
                    idempotent=t.idempotent,
                    selector=t.selector,
                    routes=routes,
                )
            )
        else:
            enriched_tools.append(t)

    return enriched_tools + extra_tools, workflows


def _plain_description(name: str, op: RawOperation) -> str:
    raw = (op.summary or op.description or "").strip()
    ret = _returns_sentence(op.output_schema)
    if raw and not PATH_ONLY_RE.match(raw) and len(raw.split()) >= 4:
        first = re.split(r"(?<=[.!?])\s+", " ".join(raw.split()))[0]
        base = first if first.endswith((".", "!", "?")) else f"{first}."
        return f"{base}{ret}" if (op.is_read_only and ret and "return" not in base.lower()) else base

    segs = _route_segments(op.route)
    resource = _snake(segs[0]).replace("_", " ") if segs else name.replace("_", " ")

    if op.method == "POST" and not op.is_read_only:
        return f"Creates a new {resource} record."
    if op.method in {"PUT", "PATCH"}:
        key_txt = f" by {op.path_params[0]}" if op.path_params else ""
        return f"Updates an existing {resource} record{key_txt}."
    if op.path_params:
        return f"Fetches a single {resource} record by {', '.join(op.path_params)}.{ret}"
    return f"Lists {resource} records.{ret}"


def _single_tool(name: str, op: RawOperation) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=_plain_description(name, op),
        input_schema=op.input_schema,
        output_schema=op.output_schema,
        read_only=op.is_read_only,
        destructive=op.method in {"PUT", "PATCH", "DELETE"},
        idempotent=op.method in {"GET", "PUT", "DELETE"},
        routes={
            "default": {
                "method": op.method,
                "route": op.route,
                "op_id": op.op_id,
                "path_params": list(op.path_params),
                "query_params": list(op.query_params),
                "has_body": op.has_body,
            }
        },
    )


def _stemmed_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for w in re.split(r"[^a-z0-9]+", text.lower()):
        if len(w) >= 3 and w not in GENERIC_TOKENS:
            out.add(_singular_root(w))
    return out


def _selector_enums(tool: ToolSpec) -> list[str]:
    if not tool.selector:
        return []
    prop = ((tool.input_schema or {}).get("properties") or {}).get(tool.selector) or {}
    return [str(x) for x in (prop.get("enum") or [])]


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def detect_confusion_pairs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    name_stems: dict[str, set[str]] = {}
    root_stems: dict[str, str] = {}
    enum_vals: dict[str, list[str]] = {}
    leaf_keys: dict[str, set[str]] = {}
    fk_targets: dict[str, set[str]] = {}

    for t in tools:
        rroot = _tool_route_root(t)
        name_stems[t.name] = _stemmed_tokens(t.name) | _stemmed_tokens(rroot)
        root_stems[t.name] = _singular_root(rroot)
        enum_vals[t.name] = _selector_enums(t)
        raw_leaves = _extract_leaf_keys(t.output_schema)
        leaf_keys[t.name] = {
            re.sub(r"[^a-z0-9]", "", k.lower())
            for k in raw_leaves
            if re.sub(r"[^a-z0-9]", "", k.lower()) not in GENERIC_SCHEMA_KEYS and len(k) >= 3
        }
        fk_targets[t.name] = {
            _singular_root(k[:-2])
            for k in raw_leaves
            if k.lower().endswith("id") and len(k) > 4
        }

    for i, a in enumerate(tools):
        for b in tools[i + 1 :]:
            reasons: list[str] = []
            shared_terms: set[str] = set()
            score = 0.0

            sa, sb = name_stems[a.name], name_stems[b.name]
            common_stems = sa & sb
            union_stems = sa | sb
            jacc = len(common_stems) / max(len(union_stems), 1)
            if root_stems[a.name] and root_stems[a.name] == root_stems[b.name]:
                reasons.append("crud_sibling")
                shared_terms.update(common_stems or {root_stems[a.name]})
                score = max(score, 1.0)
            elif common_stems and jacc >= 0.33:
                reasons.append("stem_overlap")
                shared_terms.update(common_stems)
                score = max(score, round(jacc, 3))

            va, rest_a = _split_verb(a.name)
            vb, rest_b = _split_verb(b.name)
            if va and va == vb:
                p_len = _common_prefix_len(_singular_root(rest_a), _singular_root(rest_b))
                if p_len >= 6:
                    reasons.append("shared_prefix")
                    shared_terms.add(_singular_root(rest_a)[:p_len])
                    score = max(score, 0.85)

            if a.read_only and b.read_only:
                for holder, target in ((a, b), (b, a)):
                    if holder.name.endswith("_by_parent"):
                        continue
                    t_root = root_stems[target.name]
                    t_stems = name_stems[target.name]
                    for ev in enum_vals[holder.name]:
                        ev_norm = _singular_root(ev)
                        ev_stems = _stemmed_tokens(ev)
                        if (ev_stems & t_stems) or (len(t_root) >= 6 and _common_prefix_len(ev_norm, t_root) >= 6):
                            reasons.append("enum_overlap")
                            shared_terms.add(ev)
                            score = max(score, 0.72)
                            break
                    if "enum_overlap" in reasons:
                        break

                shared_leaves = leaf_keys[a.name] & leaf_keys[b.name]
                if len(shared_leaves) >= 2:
                    reasons.append("schema_overlap")
                    shared_terms.update(sorted(shared_leaves)[:4])
                    score = max(score, 0.75)

                if root_stems[b.name] in fk_targets[a.name] or root_stems[a.name] in fk_targets[b.name]:
                    if not a.name.endswith("_by_parent") and not b.name.endswith("_by_parent") and a.name != "reference_data" and b.name != "reference_data":
                        reasons.append("fk_parent_child")
                        shared_terms.add(root_stems[b.name] if root_stems[b.name] in fk_targets[a.name] else root_stems[a.name])
                        score = max(score, 0.65)

            if reasons:
                pairs.append({
                    "a": a.name,
                    "b": b.name,
                    "score": round(score, 3),
                    "reasons": sorted(set(reasons)),
                    "shared_terms": sorted(shared_terms),
                    "involves_write": (not a.read_only) or (not b.read_only),
                })

    pairs.sort(key=lambda x: (-x["score"], x["a"], x["b"]))
    return pairs


def _boundary_clause(
    tool: ToolSpec,
    relations: list[tuple[ToolSpec, list[str]]],
) -> str:
    if tool.name == "reference_data":
        return "Covers static reference lookup tables only; does not return operational records or modify data."
    if tool.name.endswith("_by_parent"):
        return "Returns child items for one specific parent ID only; does not return parent details or global listings."
    if "workflow" in tool.routes:
        return "Use for coordinate-based forecast queries; does not return raw grid metadata or alerts."
    if not relations:
        return ""

    all_reasons = {r for _, rlist in relations for r in rlist}
    label = _human(_tool_route_root(tool))

    if not tool.read_only:
        if tool.destructive:
            return f"Modifies an existing {label} record by ID only; does not create new records or search."
        if {"stem_overlap", "shared_prefix"} & all_reasons:
            return f"Creates a new {label} record only; does not modify existing records, search, or create other record types."
        return f"Creates a new {label} record only; does not modify existing records or search."

    if "schema_overlap" in all_reasons and any(o.name.endswith("_by_parent") for o, rs in relations if "schema_overlap" in rs):
        return "Returns global paginated listings across all records; does not filter by a single parent record ID."

    exclusions: list[str] = []
    if any(not o.read_only and ("crud_sibling" in rs or "stem_overlap" in rs) for o, rs in relations):
        exclusions.append("create or modify records")
    if any(o.name == "reference_data" for o, _ in relations):
        exclusions.append("return static reference lookup tables")
    if "stem_overlap" in all_reasons or "shared_prefix" in all_reasons:
        exclusions.append("return other related record types")
    if "enum_overlap" in all_reasons and not any(o.name == "reference_data" for o, rs in relations if "enum_overlap" in rs):
        if tool.selector and any(v not in {"list", "get_by_id", "paginert", "count", "geo_json", "detailed"} for v in _selector_enums(tool)):
            exclusions.append("manage standalone group collections")
        else:
            exclusions.append("return per-entity membership sub-views")
    if "fk_parent_child" in all_reasons:
        fk_stems = {
            _singular_root(k[:-2])
            for k in _extract_leaf_keys(tool.output_schema)
            if k.lower().endswith("id") and len(k) > 4
        }
        is_child = any(_singular_root(_tool_route_root(o)) in fk_stems for o, rs in relations if "fk_parent_child" in rs)
        if is_child:
            exclusions.append("return parent grouping records")
        else:
            exclusions.append("fetch individual child records")

    if not exclusions:
        if tool.routes.get("default", {}).get("path_params"):
            return "Fetches one record by exact identifier only; does not list collections or modify records."
        return "Read-only listing; does not modify records."

    deduped = list(dict.fromkeys(exclusions))[:3]
    scope = (
        f"Fetches one {label} record by exact key only"
        if tool.routes.get("default", {}).get("path_params")
        else f"Read-only {label} lookup"
    )
    if len(deduped) == 1:
        tail = deduped[0]
    else:
        tail = ", ".join(deduped[:-1]) + ", or " + deduped[-1]
    return f"{scope}; does not {tail}."


def strip_boundary_clause(description: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", description.strip())
    kept = [s for s in sentences if "does not " not in s.lower()]
    return " ".join(kept).strip() or description.strip()


def llm_polish_descriptions(
    tools: list[ToolSpec],
    confusion_pairs: list[dict[str, Any]],
    model: str,
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
) -> list[ToolSpec]:
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        return tools
    all_names = {t.name for t in tools}
    payload_tools = [
        {"name": t.name, "description": t.description, "read_only": t.read_only, "params": list((t.input_schema.get("properties") or {}).keys())[:10]}
        for t in tools
    ]
    prompt = (
        "Rewrite each MCP tool description into crisp plain English (max 2 sentences). "
        "Keep returned field names when present, and keep a clear scope boundary clause for confused pairs. "
        "CRITICAL RULES: NEVER mention any other tool's name inside a tool's description. NEVER use raw HTTP method+path strings. "
        "Return strict JSON mapping tool name -> new description string.\n\n"
        f"TOOLS:\n{json.dumps(payload_tools, ensure_ascii=False)}\n\n"
        f"CONFUSION_PAIRS:\n{json.dumps(confusion_pairs, ensure_ascii=False)}"
    )
    req_body = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"].get("content") or "{}")
    rewritten = json.loads(raw)
    if not isinstance(rewritten, dict):
        return tools

    out: list[ToolSpec] = []
    for t in tools:
        cand = str(rewritten.get(t.name) or "").strip()
        leaks_rival = any(other in cand for other in (all_names - {t.name}))
        if cand and not PATH_ONLY_RE.match(cand) and not leaks_rival and len(cand.split()) >= 4:
            desc = cand
        else:
            desc = t.description
        out.append(
            ToolSpec(
                name=t.name,
                description=desc,
                input_schema=t.input_schema,
                output_schema=t.output_schema,
                read_only=t.read_only,
                destructive=t.destructive,
                idempotent=t.idempotent,
                selector=t.selector,
                routes=t.routes,
            )
        )
    return out


def polish_openapi(ops: list[RawOperation], keep_resources: list[str] | None = None) -> PolishResult:
    keep_set = {_snake(r) for r in keep_resources} if keep_resources else None
    excluded: dict[str, str] = {}
    kept: list[RawOperation] = []
    for op in ops:
        reason = _exclusion_reason(op, keep_resources=keep_set)
        if reason:
            excluded[op.op_id] = f"{reason} ({op.method} {op.route})"
        else:
            kept.append(op)

    claimed: set[str] = set()
    merged_tools: list[ToolSpec] = []
    plan_tools: dict[str, Any] = {}

    by_child: dict[str, list[tuple[str, RawOperation]]] = defaultdict(list)
    for op in kept:
        segs = _route_segments(op.route)
        if op.is_read_only and len(segs) == 3 and not _is_param_seg(segs[0]) and _is_param_seg(segs[1]) and not _is_param_seg(segs[2]):
            by_child[_snake(segs[2])].append((_snake(segs[0]), op))
    for child, items in sorted(by_child.items()):
        if len(items) < 2:
            continue
        tname = f"{child}_by_parent"
        branches = []
        for parent, op in items:
            claimed.add(op.op_id)
            renames = {"id": op.path_params[0]} if op.path_params else {}
            branches.append((parent, op, renames))
        merged_tools.append(_merge_selector_tool(tname, "parent", f"Lists {child} attached to a parent record", branches))
        plan_tools[tname] = {"selector": "parent", "operations": {p: op.op_id for p, op, _ in branches}}

    roots_with_subroutes = {
        _snake(_route_segments(op.route)[0])
        for op in kept
        if len(_route_segments(op.route)) >= 2
    }
    ref_ops = [
        op for op in kept
        if op.op_id not in claimed and _is_reference_table_op(op) and _snake(_route_segments(op.route)[0]) not in roots_with_subroutes
    ]
    if len(ref_ops) >= 3:
        branches = []
        for op in sorted(ref_ops, key=lambda o: _snake(_route_segments(o.route)[0])):
            kind = _snake(_route_segments(op.route)[0])
            claimed.add(op.op_id)
            branches.append((kind, op, {}))
        merged_tools.append(_merge_selector_tool("reference_data", "kind", "Lists static reference lookup tables", branches))
        plan_tools["reference_data"] = {"selector": "kind", "operations": {k: op.op_id for k, op, _ in branches}}

    reads_by_root: dict[str, list[RawOperation]] = defaultdict(list)
    for op in kept:
        if op.op_id in claimed or not op.is_read_only:
            continue
        segs = _route_segments(op.route)
        if segs:
            reads_by_root[_snake(segs[0])].append(op)

    for root, rops in sorted(reads_by_root.items()):
        if len(rops) < 2:
            continue
        for op in rops:
            claimed.add(op.op_id)
        spec, pentry = _consolidate_resource_reads(root, rops)
        merged_tools.append(spec)
        plan_tools[spec.name] = pentry

    singles: list[ToolSpec] = []
    used_names = {t.name for t in merged_tools}
    for op in kept:
        if op.op_id in claimed:
            continue
        segs = _route_segments(op.route)
        root = _snake(segs[0]) if segs else _snake(op.op_id)
        if op.is_read_only:
            base = f"get_{root}" if op.path_params else f"list_{root}"
        elif op.method == "POST":
            base = f"create_{root}"
        elif op.method in {"PUT", "PATCH"}:
            base = f"update_{root}"
        else:
            base = _snake(op.op_id)
        name = base if base not in used_names else _snake(op.op_id)
        if name in used_names:
            name = f"{name}_{op.method.lower()}"
        used_names.add(name)
        singles.append(_single_tool(name, op))

    all_tools, plan_tools = _disambiguate_long_prefixes(merged_tools + singles, plan_tools)
    all_tools, workflows = _detect_auto_workflows(kept, all_tools)

    confusion = detect_confusion_pairs(all_tools)
    by_name = {t.name: t for t in all_tools}
    relations: dict[str, list[tuple[ToolSpec, list[str]]]] = defaultdict(list)
    for pair in confusion:
        relations[pair["a"]].append((by_name[pair["b"]], pair["reasons"]))
        relations[pair["b"]].append((by_name[pair["a"]], pair["reasons"]))

    polished = []
    for t in all_tools:
        clause = _boundary_clause(t, relations.get(t.name, []))
        desc = f"{t.description} {clause}".strip() if clause else t.description
        filled = _fill_param_descriptions(
            ToolSpec(
                name=t.name,
                description=desc,
                input_schema=t.input_schema,
                output_schema=t.output_schema,
                read_only=t.read_only,
                destructive=t.destructive,
                idempotent=t.idempotent,
                selector=t.selector,
                routes=t.routes,
            )
        )
        polished.append(filled)

    plan = {"exclude": excluded, "tools": plan_tools, "workflows": workflows}
    return PolishResult(
        tools=polished,
        plan=plan,
        confusion_pairs=confusion,
        excluded=excluded,
        workflows=workflows,
        merged_count=len(claimed),
        raw_count=len(ops),
    )
