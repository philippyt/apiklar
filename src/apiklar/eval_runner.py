from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .polish import strip_boundary_clause
from .sandbox import StatefulSandbox
from .schema import TaskItem, ToolCall, ToolSpec, parse_tool_calls, strip_thinking
from .verify import TrajectoryScore, score_trajectory

DEFAULT_SYSTEM_PROMPT = (
    "Du er en presis API-assistent. Bruk kun tilgjengelige verktøy for å slå opp fakta eller utføre handlinger. "
    "Dersom en forespørsel mangler en ID (f.eks. ansatt-ID, status-ID eller referanse), slå opp ID-en med et leseverktøy først. "
    "Svar kortfattet og faktabasert basert kun på verktøysvarene."
)


def _openai_chat_turn(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[ToolSpec],
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": [t.to_chat_tool(compact=True) for t in tools],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]


def eval_with_openai_api(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    model: str,
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
    max_turns: int = 5,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate any OpenAI-compatible model (OpenAI, OpenRouter, Ollama, vLLM) in the fake sandbox."""
    api_key = os.environ.get(api_key_env, "not-needed")
    records: list[dict[str, Any]] = []
    scores: list[TrajectoryScore] = []

    for task in tasks:
        sb = StatefulSandbox(tools, fixtures)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task.prompt},
        ]
        final_reply = ""
        turns = 0
        for turn in range(1, max_turns + 1):
            turns = turn
            msg = _openai_chat_turn(base_url, api_key, model, msgs, tools)
            tcalls = msg.get("tool_calls") or []
            if tcalls:
                msgs.append(msg)
                for tc in tcalls:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                    st = sb.execute(ToolCall(str(fn.get("name", "")), parsed_args), turn=turn)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"), "content": json.dumps(st.result, ensure_ascii=False)})
                continue
            content = str(msg.get("content") or "")
            parsed = parse_tool_calls(content)
            if parsed and turn < max_turns:
                msgs.append({"role": "assistant", "content": content})
                for c in parsed:
                    st = sb.execute(c, turn=turn)
                    msgs.append({"role": "user", "content": f"<tool_response>\n{json.dumps(st.result, ensure_ascii=False)}\n</tool_response>"})
                continue
            final_reply = strip_thinking(content)
            break

        tr = [s.to_dict() for s in sb.trace]
        snap = sb.snapshot()
        sc = score_trajectory(task, final_reply, tr, snap)
        scores.append(sc)
        records.append(_record_dict(task, final_reply, tr, snap, turns, sc))

    return _summarize_scores(scores, records), records


def eval_with_mock_gold(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Instant offline verification replaying gold reference trajectories."""
    records: list[dict[str, Any]] = []
    scores: list[TrajectoryScore] = []
    for task in tasks:
        sb = StatefulSandbox(tools, fixtures)
        calls = list(task.metadata.get("reference_calls") or [])
        for i, c in enumerate(calls, start=1):
            sb.execute(ToolCall(str(c["name"]), dict(c.get("arguments", {}))), turn=i)
        tr = [s.to_dict() for s in sb.trace]
        snap = sb.snapshot()
        sc = score_trajectory(task, task.reference, tr, snap)
        scores.append(sc)
        records.append(_record_dict(task, task.reference, tr, snap, len(calls) + 1, sc))
    return _summarize_scores(scores, records), records


def _record_dict(
    task: TaskItem,
    reply: str,
    trace: list[dict[str, Any]],
    snap: dict[str, Any],
    turns: int,
    sc: TrajectoryScore,
) -> dict[str, Any]:
    return {
        "task_id": task.id,
        "category": task.metadata.get("category", "routing"),
        "prompt": task.prompt,
        "response": reply,
        "turns": turns,
        "tool_trace": trace,
        "sandbox_state": snap,
        "reward": sc.reward,
        "hard_score": sc.hard_score,
        "critical_failed": sc.critical_failed,
        "routing_passed": sc.routing_passed,
        "sibling_misrouted": sc.sibling_misrouted,
        "state_passed": sc.state_passed,
        "checks": {c.id: {"passed": c.passed, "score": c.score, "detail": c.detail} for c in sc.checks},
    }


def _summarize_scores(scores: list[TrajectoryScore], records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(scores), 1)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cat.setdefault(str(r.get("category", "routing")), []).append(r)
    cat_summary = {
        cat: {
            "n": len(rows),
            "routing_pass_rate": round(sum(1 for r in rows if r["routing_passed"]) / len(rows), 4),
            "mean_reward": round(sum(r["reward"] for r in rows) / len(rows), 4),
        }
        for cat, rows in sorted(by_cat.items())
    }
    return {
        "n": len(scores),
        "mean_reward": round(sum(s.reward for s in scores) / n, 4),
        "mean_hard": round(sum(s.hard_score for s in scores) / n, 4),
        "critical_pass_rate": round(sum(1 for s in scores if not s.critical_failed) / n, 4),
        "tool_routing_pass_rate": round(sum(1 for s in scores if s.routing_passed) / n, 4),
        "sibling_misroute_rate": round(sum(1 for s in scores if s.sibling_misrouted) / n, 4),
        "state_pass_rate": round(sum(1 for s in scores if s.state_passed) / n, 4),
        "mean_turns": round(sum(r["turns"] for r in records) / n, 2),
        "by_category": cat_summary,
    }


def eval_with_order_swap(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    eval_fn: Callable[[list[ToolSpec], dict[str, Any], list[TaskItem]], tuple[dict[str, Any], list[dict[str, Any]]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run eval in default and reversed tool order to measure distractor-first order sensitivity."""
    fwd_summary, fwd_recs = eval_fn(tools, fixtures, tasks)
    rev_summary, rev_recs = eval_fn(list(reversed(tools)), fixtures, tasks)
    by_id = {r["task_id"]: r for r in rev_recs}
    flips = 0
    for r in fwd_recs:
        rev = by_id.get(r["task_id"])
        if rev and bool(r["routing_passed"]) != bool(rev["routing_passed"]):
            flips += 1
    n = max(len(fwd_recs), 1)
    summary = {
        **fwd_summary,
        "order_swap": {
            "reversed_routing_pass_rate": rev_summary["tool_routing_pass_rate"],
            "reversed_sibling_misroute_rate": rev_summary["sibling_misroute_rate"],
            "order_flip_count": flips,
            "order_flip_rate": round(flips / n, 4),
        },
    }
    return summary, fwd_recs


def verify_boundary_edits(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    eval_fn: Callable[[list[ToolSpec], dict[str, Any], list[TaskItem]], tuple[dict[str, Any], list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Compare boundary-clause tool descriptions against sham descriptions (clauses stripped) on the target model."""
    sham_tools = [
        ToolSpec(
            name=t.name,
            description=strip_boundary_clause(t.description),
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
    sham_summary, sham_recs = eval_fn(sham_tools, fixtures, tasks)
    pol_summary, pol_recs = eval_fn(tools, fixtures, tasks)

    task_by_id = {t.id: t for t in tasks}
    sham_by_id = {r["task_id"]: r for r in sham_recs}
    per_tool: dict[str, dict[str, int]] = {}
    for pr in pol_recs:
        tid = pr["task_id"]
        sr = sham_by_id.get(tid)
        t_targets = (task_by_id.get(tid).metadata.get("target_tools") if tid in task_by_id else None) or []
        tkey = str(t_targets[-1]) if t_targets else "unknown"
        bucket = per_tool.setdefault(tkey, {"tasks": 0, "sham_pass": 0, "polished_pass": 0})
        bucket["tasks"] += 1
        if sr and sr["routing_passed"]:
            bucket["sham_pass"] += 1
        if pr["routing_passed"]:
            bucket["polished_pass"] += 1

    improved = sorted(k for k, v in per_tool.items() if v["polished_pass"] > v["sham_pass"])
    regressed = sorted(k for k, v in per_tool.items() if v["polished_pass"] < v["sham_pass"])
    return {
        "sham_routing_pass_rate": sham_summary["tool_routing_pass_rate"],
        "polished_routing_pass_rate": pol_summary["tool_routing_pass_rate"],
        "routing_delta": round(pol_summary["tool_routing_pass_rate"] - sham_summary["tool_routing_pass_rate"], 4),
        "sham_misroute_rate": sham_summary["sibling_misroute_rate"],
        "polished_misroute_rate": pol_summary["sibling_misroute_rate"],
        "improved_tools": improved,
        "regressed_tools": regressed,
        "recommended_reverts": regressed,
        "per_tool": per_tool,
    }


def write_scorecard(
    out_path: str | Path,
    title: str,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    edit_ab: dict[str, Any] | None = None,
) -> None:
    """Write a concise Markdown scorecard suitable for humans and PR reviews."""
    lines = [
        f"# API-Klar Scorecard: {title}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Tasks evaluated | `{summary['n']}` |",
        f"| Tool routing pass rate | **`{summary['tool_routing_pass_rate']*100:.1f}%`** |",
        f"| Sibling misroute rate | **`{summary['sibling_misroute_rate']*100:.1f}%`** |",
        f"| DB state integrity pass | `{summary['state_pass_rate']*100:.1f}%` |",
        f"| Full pass rate (routing + state + grounded reply) | **`{summary['critical_pass_rate']*100:.1f}%`** |",
        f"| Mean composite reward | `{summary['mean_reward']:.4f}` |",
    ]
    if summary.get("order_swap"):
        osw = summary["order_swap"]
        lines.extend([
            f"| Reversed tool-order routing pass | `{osw['reversed_routing_pass_rate']*100:.1f}%` |",
            f"| Order-flip rate | `{osw['order_flip_rate']*100:.1f}%` (`{osw['order_flip_count']}` flips) |",
        ])
    lines.extend([
        "",
        "## Breakdown by Category",
        "",
        "| Category | Tasks | Tool Routing | Mean Reward |",
        "|---|---:|---:|---:|",
    ])
    for cat, stats in (summary.get("by_category") or {}).items():
        lines.append(f"| `{cat}` | {stats['n']} | `{stats['routing_pass_rate']*100:.1f}%` | `{stats['mean_reward']:.3f}` |")
    if edit_ab:
        lines.extend([
            "",
            "## Edit vs Sham A/B Check",
            "",
            f"- Sham routing pass: `{edit_ab['sham_routing_pass_rate']*100:.1f}%`",
            f"- Polished (boundary clauses) routing pass: `{edit_ab['polished_routing_pass_rate']*100:.1f}%` (delta `{edit_ab['routing_delta']*100:+.1f} pp`)",
            f"- Improved tools: `{edit_ab['improved_tools']}`",
            f"- Regressed tools (consider reverting clause): `{edit_ab['regressed_tools']}`",
        ])
    failures = [r for r in records if r["critical_failed"]]
    if failures:
        lines.extend(["", f"## Failures ({len(failures)})", ""])
        for r in failures[:10]:
            calls = [c["name"] for c in r["tool_trace"]]
            lines.append(f"- **`{r['task_id']}`** ({r['category']}): called `{calls}` ({r['checks']['tool_routing']['detail']})")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
