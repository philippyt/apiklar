from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .schema import TaskItem


def _format_candidate(rec: dict[str, Any]) -> str:
    lines = ["TOOL CALLS:"]
    for s in rec.get("tool_trace") or []:
        res_preview = json.dumps(s.get("result"), ensure_ascii=False)[:220]
        lines.append(f"  - T{s['turn']} {s['name']}({json.dumps(s['arguments'], ensure_ascii=False)}) -> ok={s['ok']} {res_preview}")
    if len(lines) == 1:
        lines.append("  (none)")
    lines.append(f"FINAL REPLY:\n{rec.get('response', '')}")
    return "\n".join(lines)


def _build_audit_prompt(task: TaskItem, cand_a: str, cand_b: str) -> str:
    return (
        "You are a strict independent evaluator. Compare Candidate A and Candidate B against the task and expected tool spec. "
        "Penalize wrong tools, wrong arguments, unauthorized writes, missing lookups, hallucinations, or robotic/incomplete replies.\n\n"
        f"TASK: {task.prompt}\n"
        f"EXPECTED TOOLS: {task.metadata.get('target_tools')}\n"
        f"EXPECTED ARGS: {task.metadata.get('expected_args')}\n"
        f"FORBIDDEN CONFUSED SIBLINGS: {task.metadata.get('forbidden_tools')}\n\n"
        f"CANDIDATE A:\n{cand_a}\n\n"
        f"CANDIDATE B:\n{cand_b}\n\n"
        "Which candidate is better overall? Answer with exactly one word: A, B, or TIE."
    )


def _parse_verdict(raw: str) -> str:
    m = re.search(r"\b(TIE|A|B)\b", raw.strip().upper())
    return m.group(1) if m else "TIE"


def _openai_judge(base_url: str, api_key: str, model: str) -> Callable[[str], str]:
    def _call(prompt: str) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 16,
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _parse_verdict(str(data["choices"][0]["message"].get("content") or ""))

    return _call


def _local_judge(auditor_model: str) -> Callable[[str], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(auditor_model)
    model = AutoModelForCausalLM.from_pretrained(auditor_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    model.eval()

    def _call(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(s, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        return _parse_verdict(tok.decode(gen[0][enc.input_ids.shape[1] :], skip_special_tokens=True))

    return _call


def run_pairwise_audit(
    tasks: list[TaskItem],
    base_eval_path: str | Path,
    trained_eval_path: str | Path,
    auditor_model: str,
    *,
    backend: str = "openai",
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
    out_path: str | Path | None = None,
    judge_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Position-debiased AB/BA independent audit comparing any two eval JSON files."""
    b_by = {r["task_id"]: r for r in json.loads(Path(base_eval_path).read_text(encoding="utf-8"))["records"]}
    t_by = {r["task_id"]: r for r in json.loads(Path(trained_eval_path).read_text(encoding="utf-8"))["records"]}
    task_by = {t.id: t for t in tasks}

    if judge_fn is None:
        if backend == "openai":
            judge_fn = _openai_judge(base_url, os.environ.get(api_key_env, "not-needed"), auditor_model)
        elif backend == "local":
            judge_fn = _local_judge(auditor_model)
        else:
            raise ValueError(f"Unsupported audit backend: {backend!r}")

    w_b = w_a = ties = 0
    items: list[dict[str, Any]] = []
    for tid, rec_b in t_by.items():
        if tid not in b_by or tid not in task_by:
            continue
        fa, fb = _format_candidate(b_by[tid]), _format_candidate(rec_b)
        ab = judge_fn(_build_audit_prompt(task_by[tid], fa, fb))
        ba = judge_fn(_build_audit_prompt(task_by[tid], fb, fa))
        if ab == "B" and ba == "A":
            v, w_b = "candidate_b", w_b + 1
        elif ab == "A" and ba == "B":
            v, w_a = "candidate_a", w_a + 1
        else:
            v, ties = "tie", ties + 1
        items.append({"task_id": tid, "ab": ab, "ba": ba, "verdict": v})

    res = {
        "auditor_model": auditor_model,
        "backend": backend,
        "n": len(items),
        "trained_wins": w_b,
        "base_wins": w_a,
        "ties": ties,
        "trained_win_rate_excl_ties": round(w_b / max(w_b + w_a, 1), 4),
        "goodhart_warning": w_a > w_b,
        "items": items,
    }
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
