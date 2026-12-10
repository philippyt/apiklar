from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .schema import RawOperation, ToolSpec

EXCLUDE_ROUTE_RE = re.compile(
    r"/(download|file|blob|stream|webhook|oauth|token|login|logout|health|ping|metrics|ekstern|external|partner|internal|backoffice)(?:/|$)",
    re.I,
)
VIEW_SUFFIXES = frozenset({"paginert", "paginated", "count", "geojson", "geo_json", "detailed", "detaljert", "summary", "list", "search"})
GENERIC_TOKENS = frozenset({"api", "get", "list", "create", "update", "delete", "by", "id", "view", "data", "all", "my", "v1", "v2"})


@dataclass(frozen=True)
class PolishResult:
    tools: list[ToolSpec]
    plan: dict[str, Any]
    confusion_pairs: list[dict[str, Any]]
    excluded: dict[str, str]
    merged_count: int
    raw_count: int


def _snake(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return re.sub(r"_+", "_", s).lower()


def _route_segments(route: str) -> list[str]:
    segs = [s for s in route.strip("/").split("/") if s and s.lower() not in {"api", "v1", "v2", "v3"}]
    return segs


def _is_param_seg(seg: str) -> bool:
    return seg.startswith("{") and seg.endswith("}")


def _clean_tool_name(op: RawOperation) -> str:
    segs = _route_segments(op.route)
    non_param = [_snake(s) for s in segs if not _is_param_seg(s)]
    params = [s.strip("{}") for s in segs if _is_param_seg(s)]
    m = op.method.upper()

    if m == "GET":
        if len(non_param) == 1 and not params:
            return f"list_{non_param[0]}"
        if len(non_param) == 1 and len(params) == 1:
            return f"get_{non_param[0]}"
        if len(non_param) >= 2 and params:
            return f"get_{'_'.join(non_param)}"
        return f"get_{'_'.join(non_param)}" if non_param else _snake(op.op_id)
    if m == "POST":
        if op.is_read_only:
            return f"list_{'_'.join(non_param)}"
        return f"create_{'_'.join(non_param)}" if non_param else _snake(op.op_id)
    if m in {"PUT", "PATCH"}:
        return f"update_{'_'.join(non_param)}" if non_param else _snake(op.op_id)
    if m == "DELETE":
        return f"delete_{'_'.join(non_param)}" if non_param else _snake(op.op_id)
    return _snake(op.op_id)


def _exclusion_reason(op: RawOperation) -> str | None:
    if op.deprecated:
        return "deprecated operation"
    if op.is_binary_response:
        return "binary file download (not JSON agent payload)"
    if op.is_multipart_upload:
        return "multipart file upload (binary stream)"
    if EXCLUDE_ROUTE_RE.search(op.route):
        return "binary/auth/system endpoint excluded by default"
    if op.method == "DELETE":
        return "destructive DELETE excluded by default (re-enable in catalog_plan.yaml if needed)"
    return None


def _is_reference_table_op(op: RawOperation) -> bool:
    if op.method != "GET" or op.path_params:
        return False
    segs = _route_segments(op.route)
    if len(segs) != 1:
        return False
    # Simple lookup tables have <= 3 optional query filters and return an array of small objects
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


def _merge_selector_tool(
    name: str,
    selector: str,
    title: str,
    branches: list[tuple[str, RawOperation, dict[str, str]]],
) -> ToolSpec:
    props: dict[str, Any] = {}
    takes: dict[str, list[str]] = defaultdict(list)
    needs: dict[str, list[str]] = defaultdict(list)
    routes: dict[str, dict[str, Any]] = {}

    for val, op, renames in branches:
        back = {old: new for new, old in renames.items()}
        op_props = (op.input_schema or {}).get("properties") or {}
        op_req = set((op.input_schema or {}).get("required") or [])
        for pname, pschema in op_props.items():
            key = back.get(pname, pname)
            props.setdefault(key, dict(pschema))
            takes[key].append(val)
            if pname in op_req:
                needs[key].append(val)
        routes[val] = {
            "method": op.method,
            "route": op.route,
            "op_id": op.op_id,
            "arg_renames": renames,
            "path_params": op.path_params,
            "query_params": op.query_params,
            "has_body": op.has_body,
        }

    vals = [v for v, _, _ in branches]
    picker_desc = "; ".join(f"{v}: {op.method} {op.route}" for v, op, _ in branches)
    merged_props: dict[str, Any] = {
        selector: {"type": "string", "enum": vals, "description": f"Which option to run. {picker_desc}"},
        **props,
    }
    required = [selector, *[k for k, nlist in needs.items() if len(nlist) == len(vals)]]
    desc = f"{title}. Set `{selector}` to choose: {', '.join(vals)}."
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


def _single_tool(name: str, op: RawOperation) -> ToolSpec:
    desc = op.summary or op.description or f"{op.method} {op.route}"
    out_props = list(((op.output_schema.get("items") or op.output_schema).get("properties") or {}).keys())[:6]
    if out_props:
        desc = f"{desc.rstrip('.')}. Returns: {', '.join(out_props)}."
    return ToolSpec(
        name=name,
        description=desc,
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
                "path_params": op.path_params,
                "query_params": op.query_params,
                "has_body": op.has_body,
            }
        },
    )


def detect_confusion_pairs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Detect high-risk sibling tool boundaries from shared domain tokens and parameters."""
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
                score = round(jacc, 3)
                pairs.append(
                    {
                        "a": a.name,
                        "b": b.name,
                        "score": score,
                        "shared_terms": shared,
                        "involves_write": (not a.read_only) or (not b.read_only),
                    }
                )
    pairs.sort(key=lambda x: (-x["score"], x["a"], x["b"]))
    return pairs


def polish_openapi(ops: list[RawOperation]) -> PolishResult:
    """Turn raw OpenAPI operations into a clean, compact MCP catalog with exclusions, merges, and confusion map."""
    excluded: dict[str, str] = {}
    kept: list[RawOperation] = []
    for op in ops:
        reason = _exclusion_reason(op)
        if reason:
            excluded[op.op_id] = f"{reason} ({op.method} {op.route})"
        else:
            kept.append(op)

    claimed: set[str] = set()
    merged_tools: list[ToolSpec] = []
    plan_tools: dict[str, Any] = {}

    # 1. Merge parent-scoped sub-resources: /{Parent}/{id}/{Child} (2+ parents sharing same Child)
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
        merged_tools.append(_merge_selector_tool(tname, "parent", f"{child.title()} by parent", branches))
        plan_tools[tname] = {"selector": "parent", "operations": {p: op.op_id for p, op, _ in branches}}

    # 2. Merge view variants: /{Resource}/{ViewSuffix} or /{Resource} + /{Resource}/Detailed
    by_root: dict[str, list[tuple[str, RawOperation]]] = defaultdict(list)
    for op in kept:
        if op.op_id in claimed or not op.is_read_only:
            continue
        segs = _route_segments(op.route)
        if len(segs) == 2 and not _is_param_seg(segs[0]) and _snake(segs[1]) in VIEW_SUFFIXES:
            by_root[_snake(segs[0])].append((_snake(segs[1]), op))

    # Also attach bare GET /{Resource} if a /{Resource}/Detailed exists
    for op in kept:
        if op.op_id in claimed or not op.is_read_only:
            continue
        segs = _route_segments(op.route)
        if len(segs) == 1 and _snake(segs[0]) in by_root:
            by_root[_snake(segs[0])].insert(0, ("list", op))

    for root, items in sorted(by_root.items()):
        if len(items) < 2:
            continue
        tname = f"{root}_view"
        branches = []
        for vname, op in items:
            claimed.add(op.op_id)
            branches.append((vname, op, {}))
        merged_tools.append(_merge_selector_tool(tname, "view", f"{root.title()} view", branches))
        plan_tools[tname] = {"selector": "view", "operations": {v: op.op_id for v, op, _ in branches}}

    # 3. Merge reference lookup tables (3+ simple GET lookup tables without sub-routes -> reference_data)
    roots_with_subroutes = {
        _snake(_route_segments(op.route)[0])
        for op in kept
        if len(_route_segments(op.route)) >= 2 and not _route_segments(op.route)[1].startswith("{")
    } | {
        _snake(_route_segments(op.route)[0])
        for op in kept
        if len(_route_segments(op.route)) >= 3
    }
    ref_ops = [
        op for op in kept
        if op.op_id not in claimed
        and _is_reference_table_op(op)
        and _snake(_route_segments(op.route)[0]) not in roots_with_subroutes
    ]
    if len(ref_ops) >= 3:
        branches = []
        for op in sorted(ref_ops, key=lambda o: _snake(_route_segments(o.route)[0])):
            kind = _snake(_route_segments(op.route)[0])
            claimed.add(op.op_id)
            branches.append((kind, op, {}))
        merged_tools.append(_merge_selector_tool("reference_data", "kind", "Reference data lookup tables", branches))
        plan_tools["reference_data"] = {"selector": "kind", "operations": {k: op.op_id for k, op, _ in branches}}

    # 4. Remaining kept operations become individual tools (deduplicating names)
    tools: list[ToolSpec] = []
    used_names: set[str] = {t.name for t in merged_tools}
    for op in kept:
        if op.op_id in claimed:
            continue
        base_name = _clean_tool_name(op)
        name = base_name
        if name in used_names:
            name = _snake(op.op_id)
        if name in used_names:
            name = f"{name}_{op.method.lower()}"
        used_names.add(name)
        tools.append(_single_tool(name, op))
    tools.extend(merged_tools)

    # 5. Detect confusion pairs and inject short disambiguation notes
    confusion = detect_confusion_pairs(tools)
    neighbors: dict[str, list[str]] = defaultdict(list)
    for pair in confusion:
        neighbors[pair["a"]].append(pair["b"])
        neighbors[pair["b"]].append(pair["a"])

    polished: list[ToolSpec] = []
    for t in tools:
        sibs = neighbors.get(t.name, [])[:2]
        desc = t.description
        if sibs:
            desc = f"{desc} Related siblings (do not confuse): {', '.join(f'`{s}`' for s in sibs)}."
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

    plan = {"exclude": excluded, "tools": plan_tools}
    return PolishResult(
        tools=polished,
        plan=plan,
        confusion_pairs=confusion,
        excluded=excluded,
        merged_count=len(claimed),
        raw_count=len(ops),
    )
