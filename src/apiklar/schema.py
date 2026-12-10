from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

READ_POST_SUFFIXES = ("/paginert", "/count", "/geojson", "/search", "/query", "/filter", "/list")
BINARY_CONTENT_RE = re.compile(r"^(application/octet-stream|image/|audio/|video/|application/pdf)", re.I)


@dataclass(frozen=True)
class RawOperation:
    """Single HTTP operation parsed from an OpenAPI 3.x spec."""

    op_id: str
    method: str
    route: str
    summary: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    path_params: list[str]
    query_params: list[str]
    has_body: bool
    is_read_only: bool
    is_binary_response: bool
    is_multipart_upload: bool
    deprecated: bool
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolSpec:
    """Normalized MCP tool definition with routing metadata for sandbox + FastMCP export."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}, "required": []})
    output_schema: dict[str, Any] = field(default_factory=dict)
    read_only: bool = True
    destructive: bool = False
    idempotent: bool = False
    selector: str | None = None
    routes: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "outputSchema": self.output_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "idempotentHint": self.idempotent,
            },
        }
        if self.selector:
            out["x_selector"] = self.selector
        if self.routes:
            out["x_routes"] = self.routes
        return out

    def to_chat_tool(self, compact: bool = True) -> dict[str, Any]:
        params = compact_schema(self.input_schema) if compact else self.input_schema
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolSpec:
        ann = raw.get("annotations") or {}
        name = str(raw["name"])
        default_ro = not name.startswith(("create_", "update_", "delete_", "post_", "put_", "patch_"))
        return cls(
            name=name,
            description=str(raw.get("description", "")),
            input_schema=dict(raw.get("inputSchema") or raw.get("parameters") or {"type": "object", "properties": {}, "required": []}),
            output_schema=dict(raw.get("outputSchema") or {}),
            read_only=bool(ann.get("readOnlyHint", default_ro)),
            destructive=bool(ann.get("destructiveHint", name.startswith(("update_", "delete_")))),
            idempotent=bool(ann.get("idempotentHint", name.startswith(("update_", "put_")))),
            selector=raw.get("x_selector"),
            routes=dict(raw.get("x_routes") or {}),
        )


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw_text: str = ""


@dataclass(frozen=True)
class ToolStep:
    turn: int
    name: str
    arguments: dict[str, Any]
    ok: bool
    result: Any
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "name": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "result": self.result,
            "error": self.error,
        }


@dataclass(frozen=True)
class TaskItem:
    id: str
    prompt: str
    split: str = "train"
    reference: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_schema(schema: Any, components: dict[str, Any], depth: int = 0) -> dict[str, Any]:
    """Recursively resolve $ref, oneOf, and allOf in OpenAPI 3.x schemas."""
    if depth > 6 or not isinstance(schema, dict):
        return {}
    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref = schema["$ref"]
        if ref.startswith("#/components/schemas/"):
            target = components.get(ref.split("/")[-1])
            if isinstance(target, dict):
                return resolve_schema(target, components, depth + 1)
    if "allOf" in schema and isinstance(schema["allOf"], list):
        merged: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
        for part in schema["allOf"]:
            rp = resolve_schema(part, components, depth + 1)
            merged["properties"].update(rp.get("properties") or {})
            for r in rp.get("required") or []:
                if r not in merged["required"]:
                    merged["required"].append(r)
            if "type" in rp and rp["type"] != "object":
                merged["type"] = rp["type"]
        return merged
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        for opt in schema["oneOf"]:
            ro = resolve_schema(opt, components, depth + 1)
            if ro.get("type") != "null":
                return ro
    out = dict(schema)
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {
            k: resolve_schema(v, components, depth + 1) for k, v in out["properties"].items()
        }
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = resolve_schema(out["items"], components, depth + 1)
    return out


def parse_openapi(spec_path: str | Path) -> tuple[dict[str, Any], list[RawOperation]]:
    """Parse an OpenAPI 3.x JSON/YAML file into spec info and RawOperations."""
    p = Path(spec_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in {".yaml", ".yml"} else json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "paths" not in raw:
        raise ValueError(f"Not a valid OpenAPI 3.x document (missing 'paths'): {p}")

    components = (raw.get("components") or {}).get("schemas") or {}
    comp_params = (raw.get("components") or {}).get("parameters") or {}
    ops: list[RawOperation] = []

    for route, path_item in (raw.get("paths") or {}).items():
        if not isinstance(path_item, dict):
            continue
        shared_params = list(path_item.get("parameters") or [])
        for method in ("get", "post", "put", "patch", "delete"):
            op = path_item.get(method)
            if not isinstance(op, dict):
                continue

            op_id = str(op.get("operationId") or f"{method}_{route}")
            props: dict[str, Any] = {}
            required: list[str] = []
            path_params: list[str] = []
            query_params: list[str] = []

            for raw_param in shared_params + list(op.get("parameters") or []):
                if not isinstance(raw_param, dict):
                    continue
                param = raw_param
                if "$ref" in raw_param and isinstance(raw_param["$ref"], str) and raw_param["$ref"].startswith("#/components/parameters/"):
                    param = comp_params.get(raw_param["$ref"].split("/")[-1], {})
                if not isinstance(param, dict) or "name" not in param:
                    continue
                pname = str(param["name"])
                loc = str(param.get("in", "query"))
                if loc == "path":
                    path_params.append(pname)
                elif loc == "query":
                    query_params.append(pname)
                pschema = resolve_schema(param.get("schema") or {"type": "string"}, components)
                prop = compact_schema(pschema)
                if param.get("description"):
                    prop["description"] = str(param["description"]).strip()
                props[pname] = prop
                if param.get("required") and pname not in required:
                    required.append(pname)

            req_content = (op.get("requestBody") or {}).get("content") or {}
            is_multipart = "multipart/form-data" in req_content and "application/json" not in req_content
            body_schema_raw = (req_content.get("application/json") or {}).get("schema")
            has_body = isinstance(body_schema_raw, dict)
            if has_body:
                bschema = resolve_schema(body_schema_raw, components)
                for k, v in (bschema.get("properties") or {}).items():
                    props[k] = compact_schema(v)
                for k in bschema.get("required") or []:
                    if k not in required:
                        required.append(k)

            # Inspect 200/201 response schema & binary content types
            out_schema: dict[str, Any] = {}
            is_binary = False
            for code in ("200", "201", "202"):
                resp = (op.get("responses") or {}).get(code)
                if not isinstance(resp, dict):
                    continue
                rc = resp.get("content") or {}
                if rc:
                    if method == "get" and any(BINARY_CONTENT_RE.match(ct) for ct in rc) and not any("json" in ct.lower() for ct in rc):
                        is_binary = True
                    for ct, media in rc.items():
                        if "json" in ct.lower() and isinstance(media, dict) and isinstance(media.get("schema"), dict):
                            out_schema = compact_schema(resolve_schema(media["schema"], components))
                            break
                break

            is_ro = method == "get" or (method == "post" and route.lower().endswith(READ_POST_SUFFIXES))
            ops.append(
                RawOperation(
                    op_id=op_id,
                    method=method.upper(),
                    route=route,
                    summary=str(op.get("summary") or "").strip(),
                    description=str(op.get("description") or "").strip(),
                    input_schema={"type": "object", "properties": props, "required": required},
                    output_schema=out_schema,
                    path_params=path_params,
                    query_params=query_params,
                    has_body=has_body,
                    is_read_only=is_ro,
                    is_binary_response=is_binary,
                    is_multipart_upload=is_multipart,
                    deprecated=bool(op.get("deprecated", False)),
                    tags=[str(t) for t in (op.get("tags") or [])],
                )
            )
    return raw, ops


def compact_schema(schema: dict[str, Any], depth: int = 0) -> dict[str, Any]:
    """Strip noisy JSON Schema metadata while keeping types, enums, items, and descriptions."""
    if depth > 5 or not isinstance(schema, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in {"format", "nullable", "additionalProperties", "readOnly", "writeOnly"}:
            continue
        if k == "description" and (v is None or str(v).strip() == ""):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: compact_schema(pv, depth + 1) for pk, pv in v.items() if isinstance(pv, dict)}
        elif k == "items" and isinstance(v, dict):
            out[k] = compact_schema(v, depth + 1)
        else:
            out[k] = v
    return out


def strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return re.sub(r"^\s*<think>\s*", "", cleaned).strip()


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Parse native <tool_call>{...}</tool_call> XML tags or standalone JSON tool calls."""
    cleaned = strip_thinking(text)
    calls: list[ToolCall] = []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", cleaned, flags=re.DOTALL):
        c = _parse_tool_json(m.group(1).strip())
        if c is not None:
            calls.append(c)
    if calls:
        return calls
    stripped = cleaned.strip()
    if stripped.startswith("```"):
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
        if m:
            stripped = m.group(1).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        c = _parse_tool_json(stripped)
        if c is not None:
            calls.append(c)
    return calls


def _parse_tool_json(raw: str) -> ToolCall | None:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return ToolCall(name=obj["name"].strip(), arguments=args, raw_text=raw)


def validate_tool_args(spec: ToolSpec, args: dict[str, Any]) -> list[str]:
    """Validate tool call arguments against required keys, enums, and primitive types."""
    errs: list[str] = []
    props = (spec.input_schema or {}).get("properties") or {}
    for req in (spec.input_schema or {}).get("required") or []:
        if req not in args or args[req] is None or args[req] == "":
            errs.append(f"missing_required:{req}")
    for key, val in args.items():
        if key not in props:
            errs.append(f"unknown_arg:{key}")
            continue
        if val is None:
            continue
        prop = props[key]
        if "enum" in prop and val not in prop["enum"]:
            errs.append(f"bad_enum:{key}={val!r}")
        ptype = prop.get("type")
        if ptype == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            errs.append(f"bad_type:{key}:expected_integer")
        elif ptype == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            errs.append(f"bad_type:{key}:expected_number")
        elif ptype == "string" and not isinstance(val, str):
            errs.append(f"bad_type:{key}:expected_string")
        elif ptype == "boolean" and not isinstance(val, bool):
            errs.append(f"bad_type:{key}:expected_boolean")
        elif ptype == "array" and not isinstance(val, list):
            errs.append(f"bad_type:{key}:expected_array")
        elif ptype == "object" and not isinstance(val, dict):
            errs.append(f"bad_type:{key}:expected_object")
    return errs
