from __future__ import annotations

import re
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
    "view", "data", "all", "my", "v1", "v2", "mode", "parent", "kind",
})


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


def _route_segments(route: str) -> list[str]:
    return [s for s in route.strip("/").split("/") if s and s.lower() not in {"api", "v1", "v2", "v3"}]


def _is_param_seg(seg: str) -> bool:
    return "{" in seg and "}" in seg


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
    desc = f"Searches or fetches {label} ({view_list})."
    out_schemas = [op.output_schema for op in ops if op.output_schema]
    spec = ToolSpec(
        name=tname,
        description=desc,
        input_schema={"type": "object", "properties": merged_props, "required": []},
        output_schema=out_schemas[0] if out_schemas else {},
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
    desc = f"{title} ({', '.join(vals)})."
    out_schemas = [op.output_schema for _, op, _ in branches if op.output_schema]
    return ToolSpec(
        name=name,
        description=desc,
        input_schema={"type": "object", "properties": merged_props, "required": required},
        output_schema=out_schemas[0] if out_schemas else {},
        read_only=all(op.is_read_only for _, op, _ in branches),
        destructive=any(op.method in {"PUT", "PATCH", "DELETE"} for _, op, _ in branches),
        idempotent=all(op.method in {"GET", "PUT", "DELETE"} for _, op, _ in branches),
        selector=selector,
        routes=routes,
    )


def _singular_root(w: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", w.lower())
    if len(w) > 5 and w.endswith("er"):
        return w[:-2]
    if len(w) > 5 and w.endswith("e"):
        return w[:-1]
    if len(w) > 5 and w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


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

    lookup_roots: dict[str, tuple[str, str | None]] = {}
    for t in tools:
        if t.name == "reference_data":
            for k in (t.input_schema.get("properties") or {}).get("kind", {}).get("enum") or []:
                lookup_roots[k] = ("reference_data", k)
        elif t.read_only and t.name.startswith(("find_", "list_")):
            root = t.name.removeprefix("find_").removeprefix("list_")
            lookup_roots[root] = (t.name, None)

    root_entries = [(_singular_root(lr), lr, lpair) for lr, lpair in lookup_roots.items()]
    root_entries.sort(key=lambda x: -len(x[0]))

    enriched_tools: list[ToolSpec] = []
    for t in tools:
        if t.read_only:
            enriched_tools.append(t)
            continue
        props = dict((t.input_schema or {}).get("properties") or {})
        own_path_params = set((t.routes.get("default") or {}).get("path_params") or [])
        resolvers: dict[str, dict[str, Any]] = {}

        for pname, pschema in list(props.items()):
            if pname in own_path_params:
                continue
            if pschema.get("type") == "integer" and pname.lower().endswith("id"):
                stem = _singular_root(pname[:-2])
                matched = None
                for sroot, _lroot, lpair in root_entries:
                    if len(sroot) >= 4 and (stem == sroot or stem.endswith(sroot)):
                        matched = lpair
                        break
                if matched is not None:
                    ltool, lkind = matched
                    alias = f"{_snake(pname[:-2])}_name"
                    if alias not in props:
                        props[alias] = {
                            "type": "string",
                            "description": f"Optional name auto-resolved server-side to {pname}.",
                        }
                        resolvers[alias] = {"target_arg": pname, "lookup_tool": ltool, "lookup_kind": lkind}
        if resolvers:
            routes = dict(t.routes)
            default_r = dict(routes.get("default") or {})
            default_r["auto_resolve"] = resolvers
            routes["default"] = default_r
            workflows[t.name] = {"kind": "auto_resolve_fks", "resolvers": resolvers}
            desc = f"{t.description} Accepts *_name fields resolved server-side."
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
    if raw and not PATH_ONLY_RE.match(raw) and len(raw.split()) >= 4:
        first = re.split(r"(?<=[.!?])\s+", " ".join(raw.split()))[0]
        return first if first.endswith((".", "!", "?")) else f"{first}."

    segs = _route_segments(op.route)
    resource = _snake(segs[0]).replace("_", " ") if segs else name.replace("_", " ")
    out_props = list(((op.output_schema.get("items") or op.output_schema).get("properties") or {}).keys())[:5]
    returns_txt = f" Returns {', '.join(out_props)}." if out_props else ""

    if op.method == "POST" and not op.is_read_only:
        return f"Creates a new {resource} record."
    if op.method in {"PUT", "PATCH"}:
        key_txt = f" by {op.path_params[0]}" if op.path_params else ""
        return f"Updates an existing {resource} record{key_txt}."
    if op.path_params:
        return f"Fetches a single {resource} record by {', '.join(op.path_params)}.{returns_txt}"
    return f"Lists {resource} records.{returns_txt}"


def _boundary_clause(tool: ToolSpec, sibling_tools: list[ToolSpec]) -> str:
    if tool.name == "reference_data":
        return "Covers static lookup tables only; does not return operational records or modify data."
    if tool.name.endswith("_by_parent"):
        return "Returns child attachments for one specific parent ID only; does not return parent details or global lists."
    if "workflow" in tool.routes:
        return "Use for coordinate-based forecast queries; does not return raw grid metadata or alerts."
    if not sibling_tools:
        return ""
    if not tool.read_only:
        if tool.destructive:
            return "Modifies an existing record by ID only; does not create new records or search."
        return "Creates a new record only; does not modify existing records or search."
    has_write_sib = any(not s.read_only for s in sibling_tools)
    if has_write_sib:
        return "Read-only lookup and search; does not create or modify records."
    if tool.routes.get("default", {}).get("path_params"):
        return "Fetches one record by exact identifier only; does not list collections or modify records."
    return "Read-only listing; does not modify records."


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


def detect_confusion_pairs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    tok_sets = {
        t.name: {w for w in re.split(r"[^a-z0-9]+", t.name.lower()) if len(w) >= 3 and w not in GENERIC_TOKENS}
        for t in tools
    }
    for i, a in enumerate(tools):
        for b in tools[i + 1 :]:
            shared = sorted(tok_sets[a.name] & tok_sets[b.name])
            union = tok_sets[a.name] | tok_sets[b.name]
            jacc = len(shared) / max(len(union), 1)
            if shared and jacc >= 0.40:
                pairs.append({
                    "a": a.name,
                    "b": b.name,
                    "score": round(jacc, 3),
                    "shared_terms": shared,
                    "involves_write": (not a.read_only) or (not b.read_only),
                })
    pairs.sort(key=lambda x: (-x["score"], x["a"], x["b"]))
    return pairs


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

    all_tools = merged_tools + singles
    all_tools, workflows = _detect_auto_workflows(kept, all_tools)

    confusion = detect_confusion_pairs(all_tools)
    by_name = {t.name: t for t in all_tools}
    neighbors: dict[str, list[ToolSpec]] = defaultdict(list)
    for pair in confusion:
        neighbors[pair["a"]].append(by_name[pair["b"]])
        neighbors[pair["b"]].append(by_name[pair["a"]])

    polished = []
    for t in all_tools:
        clause = _boundary_clause(t, neighbors.get(t.name, []))
        desc = f"{t.description} {clause}".strip() if clause else t.description
        polished.append(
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
