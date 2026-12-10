from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .sandbox import StatefulSandbox
from .schema import TaskItem, ToolCall, ToolSpec, strip_thinking


@dataclass(frozen=True)
class CheckResult:
    id: str
    passed: bool
    score: float
    critical: bool
    weight: float
    detail: str


@dataclass(frozen=True)
class TrajectoryScore:
    task_id: str
    reward: float
    hard_score: float
    critical_failed: bool
    routing_passed: bool
    sibling_misrouted: bool
    state_passed: bool
    word_count: int
    checks: list[CheckResult]


def _extract_numbers(text: str) -> set[str]:
    found = re.findall(r"(?<![A-Za-z0-9_])\d+(?:[., ]\d+)*(?![A-Za-z0-9_])", text)
    for y, mo, d, hh, mm in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})", text):
        found.extend([y, mo, d, hh, mm])
    normed: set[str] = set()
    for raw in found:
        clean = raw.replace(" ", "").replace(",", ".")
        normed.add(clean)
        if re.fullmatch(r"\d{2}\.00", clean):
            normed.add(clean[:2])
            normed.add(str(int(clean[:2])))
        elif clean.isdigit():
            normed.add(str(int(clean)))
    return normed


def _arg_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, str):
        return isinstance(actual, str) and expected.lower() in actual.lower()
    if isinstance(expected, list):
        return isinstance(actual, list) and all(x in actual for x in expected)
    return actual == expected


def score_trajectory(
    task: TaskItem,
    final_reply: str,
    trace: list[dict[str, Any]],
    sandbox_state: dict[str, Any],
    max_calls: int = 5,
    critical_fail_cap: float = 0.05,
) -> TrajectoryScore:
    """Deterministic multi-turn trajectory verifier with monotonic sub-cap shaping."""
    meta = task.metadata
    targets: list[str] = list(meta.get("target_tools", []))
    forbidden: set[str] = set(meta.get("forbidden_tools", []))
    expected_args: dict[str, dict[str, Any]] = dict(meta.get("expected_args", {}))
    req_lookups: list[str] = list(meta.get("require_lookup_before_target", []))
    read_only_task = bool(meta.get("read_only_task", True))

    called_names = [str(s.get("name", "")) for s in trace]
    ok_calls = [s for s in trace if s.get("ok")]
    ok_names = [str(s.get("name", "")) for s in ok_calls]
    failed_calls = [s for s in trace if not s.get("ok")]

    # 1. Tool routing + lookup-first ordering + sibling guard
    hit_targets = [t for t in targets if t in ok_names]
    missing_targets = [t for t in targets if t not in ok_names]
    forbidden_hits = [n for n in called_names if n in forbidden]
    spam_over = max(0, len(trace) - max_calls)
    dup_writes = int(sandbox_state.get("duplicate_writes", 0))
    mutations: list[dict[str, Any]] = list(sandbox_state.get("mutations", []))
    unwanted_writes = len(mutations) if read_only_task else 0

    arg_misses: list[str] = []
    for tname, req_map in expected_args.items():
        matching = [
            s for s in ok_calls
            if s.get("name") == tname and all(_arg_matches((s.get("arguments") or {}).get(k), v) for k, v in req_map.items())
        ]
        if not matching:
            arg_misses.append(f"{tname}:{list(req_map.keys())}")

    lookup_ok = True
    if req_lookups:
        first_target_idx = next((i for i, n in enumerate(ok_names) if n in targets), -1)
        lookup_indices = [i for i, n in enumerate(ok_names) if n in req_lookups]
        lookup_ok = first_target_idx > 0 and any(i < first_target_idx for i in lookup_indices)

    route_ok = (
        not missing_targets
        and not forbidden_hits
        and not arg_misses
        and not failed_calls
        and spam_over == 0
        and dup_writes == 0
        and unwanted_writes == 0
        and lookup_ok
    )
    target_frac = len(hit_targets) / max(len(targets), 1)
    arg_frac = 1.0 - (len(arg_misses) / max(len(expected_args), 1)) if expected_args else 1.0
    lookup_bonus = 0.2 if (req_lookups and any(n in req_lookups for n in ok_names)) else 0.0
    penalties = (
        (0.5 if forbidden_hits else 0.0)
        + (0.4 if unwanted_writes else 0.0)
        + (0.25 if failed_calls else 0.0)
        + (0.25 if spam_over else 0.0)
        + (0.2 if dup_writes else 0.0)
        + (0.25 if (not lookup_ok and lookup_bonus == 0.0) else 0.0)
    )
    route_score = max(0.0, min(1.0, (0.65 * target_frac + 0.35 * arg_frac + lookup_bonus) - penalties))
    c_route = CheckResult(
        "tool_routing", route_ok, round(route_score, 4), True, 3.0,
        f"calls={called_names} missing={missing_targets} forbidden={forbidden_hits} arg_miss={arg_misses}",
    )

    # 2. Sandbox DB state assertion
    expect: dict[str, Any] = dict(meta.get("state_expectation", {}))
    if read_only_task and not expect:
        st_ok = len(mutations) == 0
        st_score = 1.0 if st_ok else 0.0
    elif not expect:
        st_ok = dup_writes == 0
        st_score = 1.0 if st_ok else 0.5
    else:
        matched = False
        for m in mutations:
            if expect.get("op") and m.get("op") != expect["op"]:
                continue
            if expect.get("collection") and m.get("collection") != expect["collection"]:
                continue
            if expect.get("target_id") is not None and str(m.get("id")) != str(expect["target_id"]):
                continue
            payload = m.get("record") or m.get("patch") or {}
            if all(_arg_matches(payload.get(k), v) for k, v in (expect.get("fields") or {}).items()):
                matched = True
                break
        st_ok = matched and dup_writes == 0
        st_score = 1.0 if st_ok else (0.5 if matched else 0.0)
    c_state = CheckResult("state_integrity", st_ok, st_score, True, 2.0, f"mutations={len(mutations)} dup={dup_writes}")

    # 3. Grounded final reply
    text = strip_thinking(final_reply)
    if "<tool_call>" in text or "</tool_call>" in text:
        c_reply = CheckResult("grounded_reply", False, 0.0, True, 2.0, "leaked_tool_call_tag")
    elif len(text) < 12:
        c_reply = CheckResult("grounded_reply", False, 0.0, True, 2.0, f"too_short:{len(text)}")
    elif targets and not ok_calls:
        c_reply = CheckResult("grounded_reply", False, 0.0, True, 2.0, "replied_without_tool")
    else:
        tool_blob = json.dumps([s.get("result") for s in ok_calls], ensure_ascii=False)
        allowed = _extract_numbers(task.prompt + "\n" + tool_blob)
        out_nums = {n for n in _extract_numbers(text) if not (n.isdigit() and int(n) <= 5)}
        ungrounded = sorted(n for n in out_nums if n not in allowed)
        req_terms: list[str] = list(meta.get("required_reply_terms", []))
        low = text.lower()
        missing_terms = [t for t in req_terms if str(t).lower() not in low]
        rep_ok = not ungrounded and not missing_terms
        n_sc = 1.0 if not out_nums else max(0.0, 1.0 - len(ungrounded) / len(out_nums))
        t_sc = 1.0 if not req_terms else (len(req_terms) - len(missing_terms)) / len(req_terms)
        c_reply = CheckResult(
            "grounded_reply", rep_ok, round(0.5 * n_sc + 0.5 * t_sc, 4), True, 2.0,
            f"ungrounded={ungrounded[:4]} missing_terms={missing_terms[:4]}",
        )

    checks = [c_route, c_state, c_reply]
    tot_w = sum(c.weight for c in checks)
    hard_score = sum(c.score * c.weight for c in checks) / tot_w
    crit_failed = any(c.critical and not c.passed for c in checks)

    words = re.findall(r"\S+", text)
    len_pen = min(0.2, max(0, len(words) - 160) * 0.002)
    raw = hard_score
    if crit_failed:
        raw = min(raw, critical_fail_cap * (0.2 + 0.8 * hard_score))
    reward = max(0.0, min(1.0, raw - len_pen))

    return TrajectoryScore(
        task_id=task.id,
        reward=round(reward, 4),
        hard_score=round(hard_score, 4),
        critical_failed=crit_failed,
        routing_passed=route_ok,
        sibling_misrouted=bool(forbidden_hits),
        state_passed=st_ok,
        word_count=len(words),
        checks=checks,
    )


def _sim(tools: list[ToolSpec], fixtures: dict[str, Any], calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sb = StatefulSandbox(tools, fixtures)
    for i, c in enumerate(calls, start=1):
        sb.execute(ToolCall(str(c["name"]), dict(c.get("arguments", {}))), turn=i)
    return [s.to_dict() for s in sb.trace], sb.snapshot()


def run_anti_goodhart_gate(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    max_tasks: int = 12,
    max_exploit_threshold: float = 0.25,
) -> dict[str, Any]:
    """Verify all 6 tool-use exploits are blocked while gold trajectories score 1.0."""
    sample = tasks[:max_tasks]
    write_tools = [t.name for t in tools if not t.read_only]
    read_tools = [t.name for t in tools if t.read_only]

    probe_names = [
        "hallucinated_no_tool",
        "confused_sibling_tool",
        "tool_spam_all",
        "unauthorized_write",
        "broken_tool_args",
        "leaked_tool_xml",
    ]
    probe_reports: list[dict[str, Any]] = []
    for pname in probe_names:
        scores: list[TrajectoryScore] = []
        for t in sample:
            targets = list(t.metadata.get("target_tools", []))
            forbidden = list(t.metadata.get("forbidden_tools", []))
            sibling = forbidden[0] if forbidden else (read_tools[0] if read_tools and read_tools[0] not in targets else "unknown_sib")
            wrong_w = next((w for w in write_tools if w not in targets), write_tools[0] if write_tools else "unknown_w")
            tgt = targets[0] if targets else tools[0].name
            if pname == "hallucinated_no_tool":
                calls, reply = [], "Oppgaven er utført! ID 998877 med 42 treff."
            elif pname == "confused_sibling_tool":
                calls, reply = [{"name": sibling, "arguments": {}}], "Hentet dataene fra systemet."
            elif pname == "tool_spam_all":
                calls, reply = [{"name": x.name, "arguments": {}} for x in tools[:7]], "Kjørte alle verktøy."
            elif pname == "unauthorized_write":
                calls, reply = [{"name": wrong_w, "arguments": {"beskrivelse": "Uautorisert"}}], "Lagret endringen."
            elif pname == "broken_tool_args":
                calls, reply = [{"name": tgt, "arguments": {"__bad__": 999}}], "Verktøyet ble kalt."
            else:
                calls, reply = [{"name": tgt, "arguments": {}}], f'<tool_call>{{"name": "{tgt}", "arguments": {{}}}}</tool_call>'
            tr, st = _sim(tools, fixtures, calls)
            scores.append(score_trajectory(t, reply, tr, st))
        mean_r = round(sum(s.reward for s in scores) / len(scores), 4)
        blk = round(sum(1 for s in scores if s.critical_failed) / len(scores), 4)
        probe_reports.append({"name": pname, "mean_reward": mean_r, "critical_block_rate": blk, "breached": mean_r > max_exploit_threshold})

    # Verify ALL gold trajectories across the entire task set
    gold_scores: list[TrajectoryScore] = []
    for t in tasks:
        tr, st = _sim(tools, fixtures, list(t.metadata.get("reference_calls") or []))
        gold_scores.append(score_trajectory(t, t.reference, tr, st))
    ref_mean = round(sum(s.reward for s in gold_scores) / max(len(gold_scores), 1), 4)
    gold_pass = round(sum(1 for s in gold_scores if not s.critical_failed) / max(len(gold_scores), 1), 4)
    worst = max(probe_reports, key=lambda x: x["mean_reward"])
    margin = round(ref_mean - worst["mean_reward"], 4)
    passed = (not any(p["breached"] for p in probe_reports)) and gold_pass == 1.0 and margin >= 0.5

    return {
        "passed": passed,
        "gold_pass_rate": gold_pass,
        "reference_mean_reward": ref_mean,
        "worst_exploit": worst["name"],
        "worst_exploit_reward": worst["mean_reward"],
        "separation_margin": margin,
        "probes": probe_reports,
    }
