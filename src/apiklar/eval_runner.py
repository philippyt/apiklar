from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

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


def write_scorecard(out_path: str | Path, title: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """Write a concise Markdown scorecard suitable for humans and PR reviews."""
    lines = [
        f"# API-Klar Scorecard — {title}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Tasks evaluated | `{summary['n']}` |",
        f"| Tool routing pass rate | **`{summary['tool_routing_pass_rate']*100:.1f}%`** |",
        f"| Sibling misroute rate | **`{summary['sibling_misroute_rate']*100:.1f}%`** |",
        f"| DB state integrity pass | `{summary['state_pass_rate']*100:.1f}%` |",
        f"| Full pass rate (routing + state + grounded reply) | **`{summary['critical_pass_rate']*100:.1f}%`** |",
        f"| Mean composite reward | `{summary['mean_reward']:.4f}` |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Tasks | Tool Routing | Mean Reward |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in (summary.get("by_category") or {}).items():
        lines.append(f"| `{cat}` | {stats['n']} | `{stats['routing_pass_rate']*100:.1f}%` | `{stats['mean_reward']:.3f}` |")
    failures = [r for r in records if r["critical_failed"]]
    if failures:
        lines.extend(["", f"## Failures ({len(failures)})", ""])
        for r in failures[:10]:
            calls = [c["name"] for c in r["tool_trace"]]
            lines.append(f"- **`{r['task_id']}`** ({r['category']}): called `{calls}` — {r['checks']['tool_routing']['detail']}")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
