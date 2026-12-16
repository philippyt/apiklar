from __future__ import annotations

import copy
import json
from typing import Any

from .schema import ToolCall, ToolSpec, ToolStep, validate_tool_args


def _synthesize_fallback(schema: dict[str, Any], name: str, args: dict[str, Any]) -> Any:
    stype = schema.get("type")
    if stype == "array":
        item = _synthesize_fallback(schema.get("items") or {}, name, args)
        return [item] if item is not None else []
    if stype == "object":
        out: dict[str, Any] = {}
        for k, prop in list((schema.get("properties") or {}).items())[:8]:
            if k in args:
                out[k] = args[k]
            elif prop.get("type") == "integer":
                out[k] = 101
            elif prop.get("type") == "number":
                out[k] = 1.0
            elif prop.get("type") == "boolean":
                out[k] = True
            elif prop.get("type") == "array":
                out[k] = []
            else:
                out[k] = f"{name}_{k}"
        return out
    return {"ok": True, "tool": name, "echo": args}


class StatefulSandbox:
    """Deterministic fake-API sandbox supporting smart find dispatch, FK auto-resolution, workflows, and DB mutations."""

    def __init__(self, tools: list[ToolSpec], fixtures: dict[str, Any] | None = None) -> None:
        self.tools = {t.name: t for t in tools}
        self._base_fixtures = copy.deepcopy(fixtures or {})
        self.reset()

    def reset(self) -> None:
        self.db: dict[str, Any] = copy.deepcopy(self._base_fixtures.get("collections", {}))
        self.handlers: dict[str, dict[str, Any]] = copy.deepcopy(self._base_fixtures.get("handlers", {}))
        self.next_id: int = int(self._base_fixtures.get("next_id", 9001))
        self.trace: list[ToolStep] = []
        self.mutations: list[dict[str, Any]] = []
        self._seen_writes: set[tuple[str, str]] = set()
        self.duplicate_writes: int = 0

    def execute(self, call: ToolCall, turn: int = 1) -> ToolStep:
        spec = self.tools.get(call.name)
        if spec is None:
            step = ToolStep(turn, call.name, call.arguments, False, {"error": f"Unknown tool: {call.name}"}, f"unknown_tool:{call.name}")
            self.trace.append(step)
            return step

        errs = validate_tool_args(spec, call.arguments)
        if errs:
            step = ToolStep(turn, call.name, call.arguments, False, {"error": "Invalid arguments", "details": errs}, ";".join(errs))
            self.trace.append(step)
            return step

        if not spec.read_only:
            sig = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
            if sig in self._seen_writes:
                self.duplicate_writes += 1
            self._seen_writes.add(sig)

        result, err = self._dispatch(spec, call.arguments)
        step = ToolStep(turn, call.name, call.arguments, err is None, result, err)
        self.trace.append(step)
        return step

    def snapshot(self) -> dict[str, Any]:
        return {
            "mutations": copy.deepcopy(self.mutations),
            "duplicate_writes": self.duplicate_writes,
            "call_count": len(self.trace),
        }

    def _resolve_fk_names(self, cfg: dict[str, Any], args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        resolvers = cfg.get("auto_resolve") or {}
        if not resolvers:
            return args, None
        out = dict(args)
        for alias, rmeta in resolvers.items():
            if alias not in out or out[alias] is None:
                continue
            raw_val = out.pop(alias)
            target_arg = str(rmeta["target_arg"])
            if target_arg in out and out[target_arg] is not None:
                continue
            col = str(rmeta.get("collection", ""))
            rows = self.db.get(col) or []
            if rmeta.get("is_list") or isinstance(raw_val, list):
                needles = raw_val if isinstance(raw_val, list) else [raw_val]
                resolved_ids: list[Any] = []
                for item in needles:
                    needle = str(item).strip().lower()
                    if not needle:
                        continue
                    matches = [
                        r for r in rows
                        if needle in str(r.get("navn") or r.get("name") or "").lower()
                    ]
                    if not matches:
                        return out, f"resolve_not_found:{alias}={needle}"
                    resolved_ids.append(matches[0]["id"])
                out[target_arg] = resolved_ids
            else:
                needle = str(raw_val).strip().lower()
                matches = [
                    r for r in rows
                    if needle in str(r.get("navn") or r.get("name") or "").lower()
                ]
                if not matches:
                    return out, f"resolve_not_found:{alias}={needle}"
                out[target_arg] = matches[0]["id"]
        return out, None

    def _pick_smart_branch(self, cfg: dict[str, Any], args: dict[str, Any]) -> dict[str, Any] | None:
        branches: dict[str, dict[str, Any]] = cfg.get("branches") or {}
        key = cfg.get("arg", "view")
        if key in args and args[key]:
            return branches.get(str(args[key]))
        # Parameter-driven routing: prefer the branch whose required path params are all supplied
        supplied = {k for k, v in args.items() if k != key and v is not None}
        best_branch: dict[str, Any] | None = None
        best_score = -1
        for bname, bcfg in branches.items():
            req = set(bcfg.get("match_params") or [])
            if req and req.issubset(supplied) and len(req) > best_score:
                best_branch = bcfg
                best_score = len(req)
        if best_branch is not None:
            return best_branch
        # Fallback to base list / first parameterless branch
        for bname in ("list", "paginert", "active"):
            if bname in branches:
                return branches[bname]
        for bcfg in branches.values():
            if not (bcfg.get("match_params") or []):
                return bcfg
        return next(iter(branches.values()), None)

    def _dispatch(self, spec: ToolSpec, args: dict[str, Any]) -> tuple[Any, str | None]:
        cfg = self.handlers.get(spec.name)
        if cfg is None:
            return _synthesize_fallback(spec.output_schema, spec.name, args), None
        op = cfg.get("op", "static")
        if op == "static":
            return copy.deepcopy(cfg.get("value")), None
        if op == "workflow_forecast":
            lat = args.get("latitude", 0.0)
            lon = args.get("longitude", 0.0)
            hourly = bool(args.get("hourly", False))
            return {
                "location": {"latitude": lat, "longitude": lon, "wfo": "LWX", "gridX": 97, "gridY": 71},
                "mode": "hourly" if hourly else "7day",
                "periods": [
                    {"name": "Today", "temperature": 18, "unit": "C", "shortForecast": "Partly Cloudy"},
                    {"name": "Tonight", "temperature": 11, "unit": "C", "shortForecast": "Clear"},
                ],
            }, None
        if op == "smart_find":
            branch = self._pick_smart_branch(cfg, args)
            if branch is None:
                return {"error": f"No matching route for args={list(args.keys())}"}, "no_matching_route"
            resolved_args, rerr = self._resolve_fk_names(branch, args)
            if rerr:
                return {"error": rerr}, rerr
            return self._run_op(branch, resolved_args)
        if op == "selector":
            key = cfg["arg"]
            val = str(args.get(key, ""))
            branch = (cfg.get("branches") or {}).get(val)
            if branch is None:
                return {"error": f"Unsupported {key}={val!r}"}, f"bad_selector:{key}={val}"
            return self._run_op(branch, args)
        resolved_args, rerr = self._resolve_fk_names(cfg, args)
        if rerr:
            return {"error": rerr}, rerr
        return self._run_op(cfg, resolved_args)

    def _run_op(self, cfg: dict[str, Any], args: dict[str, Any]) -> tuple[Any, str | None]:
        op = cfg.get("op", "list")
        col = cfg.get("collection", "")
        rows: list[dict[str, Any]] = self.db.get(col, [])

        if op == "static":
            return copy.deepcopy(cfg.get("value")), None

        if op == "list":
            filtered = _filter_rows(rows, args, cfg.get("filters") or {})
            if cfg.get("wrap_paginated"):
                return {"antall": len(filtered), "elementer": copy.deepcopy(filtered)}, None
            if cfg.get("count_only"):
                return {"antall": len(filtered)}, None
            if cfg.get("geojson"):
                feats = [{"type": "Feature", "properties": {"id": r.get("id"), "navn": r.get("navn") or r.get("beskrivelse", "")}} for r in filtered]
                return {"type": "FeatureCollection", "features": feats}, None
            if cfg.get("extract_field"):
                fld = cfg["extract_field"]
                return [r.get(fld) for r in filtered if fld in r], None
            if cfg.get("project_fields"):
                flds = list(cfg["project_fields"])
                return [{k: r.get(k) for k in flds if k in r} for r in filtered], None
            return copy.deepcopy(filtered), None

        if op == "get":
            id_arg = cfg.get("id_arg", "id")
            id_field = cfg.get("id_field", "id")
            target = args.get(id_arg)
            for row in rows:
                if row.get(id_field) == target or str(row.get(id_field)) == str(target):
                    return copy.deepcopy(row), None
            return {"error": f"Not found in {col} for {id_field}={target}"}, f"not_found:{col}:{target}"

        if op == "create":
            new_id = self.next_id
            self.next_id += 1
            rec = {"id": new_id, **copy.deepcopy(args)}
            self.db.setdefault(col, []).append(rec)
            self.mutations.append({"op": "create", "collection": col, "id": new_id, "record": copy.deepcopy(rec)})
            return {"id": new_id, "status": "created", "record": rec}, None

        if op == "update":
            id_arg = cfg.get("id_arg", "id")
            id_field = cfg.get("id_field", "id")
            target = args.get(id_arg)
            for row in rows:
                if row.get(id_field) == target or str(row.get(id_field)) == str(target):
                    patch = {k: v for k, v in args.items() if k != id_arg and v is not None}
                    row.update(copy.deepcopy(patch))
                    self.mutations.append({"op": "update", "collection": col, "id": row.get(id_field), "patch": copy.deepcopy(patch)})
                    return {"id": row.get(id_field), "status": "updated", "record": copy.deepcopy(row)}, None
            return {"error": f"Not found in {col} for {id_field}={target}"}, f"not_found:{col}:{target}"

        return {"error": f"Unknown op: {op}"}, f"unknown_op:{op}"


def _filter_rows(rows: list[dict[str, Any]], args: dict[str, Any], filter_map: dict[str, str]) -> list[dict[str, Any]]:
    out = list(rows)
    for arg_name, row_field in filter_map.items():
        if arg_name not in args or args[arg_name] is None:
            continue
        val = args[arg_name]
        if isinstance(val, list):
            if not val:
                continue
            val_set = set(val)
            out = [
                r for r in out
                if (bool(set(r.get(row_field, [])) & val_set) if isinstance(r.get(row_field), list) else r.get(row_field) in val_set)
            ]
        elif isinstance(val, bool):
            out = [r for r in out if bool(r.get(row_field)) is val]
        elif isinstance(val, str) and arg_name.lower().endswith(("fra", "from", "since", "start")):
            out = [r for r in out if str(r.get(row_field, "")) >= val]
        elif isinstance(val, str) and arg_name.lower().endswith(("til", "to", "until", "end")):
            out = [r for r in out if str(r.get(row_field, "")) <= val]
        else:
            out = [
                r for r in out
                if (val in r.get(row_field, []) if isinstance(r.get(row_field), list) else (r.get(row_field) == val or str(r.get(row_field)) == str(val)))
            ]
    return out
