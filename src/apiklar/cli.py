from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from .audit import run_pairwise_audit
from .autogen import generate_benchmark_tasks, generate_sandbox_fixtures
from .eval_runner import (
    eval_with_mock_gold,
    eval_with_openai_api,
    eval_with_order_swap,
    verify_boundary_edits,
    write_scorecard,
)
from .polish import PolishResult, llm_polish_descriptions, polish_openapi
from .schema import TaskItem, ToolSpec, parse_openapi
from .server_gen import write_mcp_server
from .verify import run_anti_goodhart_gate


def _load_workspace(ws_dir: str | Path) -> tuple[list[ToolSpec], dict[str, Any], list[TaskItem]]:
    ws = Path(ws_dir)
    tools = [ToolSpec.from_dict(t) for t in json.loads((ws / "tools.json").read_text(encoding="utf-8"))]
    fixtures = json.loads((ws / "fixtures.json").read_text(encoding="utf-8"))
    tasks = [
        TaskItem(
            id=row["id"],
            prompt=row["prompt"],
            split=row.get("split", "train"),
            reference=row.get("reference", ""),
            metadata=dict(row.get("metadata") or {}),
        )
        for line in (ws / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    ]
    return tools, fixtures, tasks


def init_workspace(
    spec_path: str | Path,
    out_dir: str | Path,
    keep_resources: list[str] | None = None,
    polish_llm: str | None = None,
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
) -> dict[str, Any]:
    """5-minute single command: OpenAPI -> polished MCP + server.py + fake sandbox + tasks + gate."""
    raw_spec, raw_ops = parse_openapi(spec_path)
    title = str((raw_spec.get("info") or {}).get("title") or Path(spec_path).stem)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    polished = polish_openapi(raw_ops, keep_resources=keep_resources)
    if polish_llm:
        rewritten = llm_polish_descriptions(
            polished.tools,
            polished.confusion_pairs,
            model=polish_llm,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        polished = PolishResult(
            tools=rewritten,
            plan=polished.plan,
            confusion_pairs=polished.confusion_pairs,
            excluded=polished.excluded,
            workflows=polished.workflows,
            merged_count=polished.merged_count,
            raw_count=polished.raw_count,
        )
    fixtures = generate_sandbox_fixtures(polished)
    tasks = generate_benchmark_tasks(polished, fixtures)
    gate = run_anti_goodhart_gate(polished.tools, fixtures, tasks)

    (out / "tools.json").write_text(json.dumps([t.to_dict() for t in polished.tools], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "catalog_plan.yaml").write_text(yaml.safe_dump(polished.plan, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out / "confusion_pairs.json").write_text(json.dumps(polished.confusion_pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "fixtures.json").write_text(json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps({"id": t.id, "split": t.split, "prompt": t.prompt, "reference": t.reference, "metadata": t.metadata}, ensure_ascii=False) + "\n")
    (out / "gate_report.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    write_mcp_server(out / "server.py", title, polished.tools)

    n_train = sum(1 for t in tasks if t.split == "train")
    n_eval = sum(1 for t in tasks if t.split == "eval")
    n_mt = sum(1 for t in tasks if t.metadata.get("require_lookup_before_target"))
    summary_md = "\n".join([
        f"# {title}: AI-Ready Workspace (`apiklar`)",
        "",
        f"- **Raw OpenAPI operations:** `{polished.raw_count}` -> **`{len(polished.tools)}` polished MCP tools** (`{len(polished.excluded)}` excluded, `{polished.merged_count}` merged into `{len(polished.plan['tools'])}` selector tools)",
        f"- **Detected confusion boundaries:** `{len(polished.confusion_pairs)}` sibling pairs",
        f"- **Auto-generated fake sandbox:** `{len(fixtures['collections'])}` relational tables, zero real customer data",
        f"- **Auto-generated benchmark:** `{len(tasks)}` verified tasks (`{n_train}` train / `{n_eval}` eval, `{n_mt}` multi-turn lookup-first)",
        f"- **Anti-Goodharting Gate:** `{'PASS' if gate['passed'] else 'FAIL'}` (gold `{gate['reference_mean_reward']}` vs worst exploit `{gate['worst_exploit_reward']}`)",
        "",
        "## Next Commands",
        "```bash",
        "# 1. Run the offline MCP server right now (no API keys needed)",
        f"uv run {out / 'server.py'}",
        "",
        "# 2. Score any model (OpenAI, OpenRouter, Ollama, vLLM, or local HF)",
        f"apiklar eval {out} --backend mock",
        f"apiklar eval {out} --backend openai --model gpt-5.6-luna --order-swap --verify-edits",
        "",
        "# 3. Optional: train a private local open-weights LoRA adapter (1 GPU)",
        f"apiklar train {out} --policy-model /path/to/model --output-dir {out / 'runs' / 'local'}",
        "```",
    ])
    (out / "SUMMARY.md").write_text(summary_md + "\n", encoding="utf-8")

    return {
        "title": title,
        "workspace": str(out),
        "raw_operations": polished.raw_count,
        "polished_tools": len(polished.tools),
        "excluded": len(polished.excluded),
        "merged_operations": polished.merged_count,
        "workflows": len(polished.workflows),
        "confusion_pairs": len(polished.confusion_pairs),
        "sandbox_tables": len(fixtures["collections"]),
        "tasks_total": len(tasks),
        "tasks_train": n_train,
        "tasks_eval": n_eval,
        "tasks_multiturn": n_mt,
        "gate_passed": gate["passed"],
        "gate_margin": gate["separation_margin"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="apiklar", description="Turn any OpenAPI/Swagger spec into an AI-ready MCP server, sandbox, eval, and local model.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Swagger/OpenAPI -> clean MCP + server.py + fake sandbox + tasks + gate")
    p_init.add_argument("spec", help="Path to OpenAPI 3.x JSON or YAML file")
    p_init.add_argument("--out", required=True, help="Output workspace directory")
    p_init.add_argument("--keep", default=None, help="Optional comma-separated resource roots to keep (drop everything else)")
    p_init.add_argument("--polish-llm", default=None, help="Optional OpenAI-compatible model to rewrite descriptions into plain English")
    p_init.add_argument("--base-url", default="https://api.openai.com/v1")
    p_init.add_argument("--api-key-env", default="OPENAI_API_KEY")

    p_eval = sub.add_parser("eval", help="Evaluate any model against the workspace fake sandbox")
    p_eval.add_argument("workspace")
    p_eval.add_argument("--backend", choices=["mock", "openai", "local"], default="mock")
    p_eval.add_argument("--model", default="gpt-5.6-luna")
    p_eval.add_argument("--base-url", default="https://api.openai.com/v1")
    p_eval.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_eval.add_argument("--adapter", default=None, help="Optional LoRA adapter dir for --backend local")
    p_eval.add_argument("--split", default="eval")
    p_eval.add_argument("--order-swap", action="store_true", help="Also run with reversed tool order to measure distractor-first sensitivity")
    p_eval.add_argument("--verify-edits", action="store_true", help="Run sham vs boundary-clause A/B check per tool")
    p_eval.add_argument("--out", default=None)

    p_train = sub.add_parser("train", help="Optional Stage 4: SFT warm-start + multi-turn LoRA GRPO on 1 GPU")
    p_train.add_argument("workspace")
    p_train.add_argument("--policy-model", required=True)
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--sft-epochs", type=int, default=1)
    p_train.add_argument("--grpo-steps", type=int, default=12)
    p_train.add_argument("--group-size", type=int, default=4)
    p_train.add_argument("--prompts-per-step", type=int, default=2)
    p_train.add_argument("--sft-lr", type=float, default=5e-5)
    p_train.add_argument("--grpo-lr", type=float, default=2e-5)

    p_audit = sub.add_parser("audit", help="Independent AB/BA pairwise audit comparing any two eval JSON files")
    p_audit.add_argument("workspace")
    p_audit.add_argument("--base-eval", required=True, help="First eval JSON (Candidate A)")
    p_audit.add_argument("--trained-eval", required=True, help="Second eval JSON (Candidate B)")
    p_audit.add_argument("--backend", choices=["openai", "local"], default="openai")
    p_audit.add_argument("--auditor-model", required=True)
    p_audit.add_argument("--base-url", default="https://api.openai.com/v1")
    p_audit.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_audit.add_argument("--out", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "init":
        keep = [x.strip() for x in args.keep.split(",") if x.strip()] if args.keep else None
        res = init_workspace(
            args.spec,
            args.out,
            keep_resources=keep,
            polish_llm=args.polish_llm,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["gate_passed"]:
            raise SystemExit(2)
        return

    tools, fixtures, tasks = _load_workspace(args.workspace)
    ws = Path(args.workspace)

    if args.cmd == "eval":
        split_tasks = [t for t in tasks if t.split == args.split] or tasks
        if args.backend == "mock":
            def _run_eval(ts: list[ToolSpec], fx: dict[str, Any], tks: list[TaskItem]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                return eval_with_mock_gold(ts, fx, tks)
        elif args.backend == "openai":
            def _run_eval(ts: list[ToolSpec], fx: dict[str, Any], tks: list[TaskItem]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                return eval_with_openai_api(ts, fx, tks, model=args.model, base_url=args.base_url, api_key_env=args.api_key_env)
        else:
            from .train_local import eval_local_checkpoint

            def _run_eval(ts: list[ToolSpec], fx: dict[str, Any], tks: list[TaskItem]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                return eval_local_checkpoint(ts, fx, tks, model_path=args.model, adapter_dir=args.adapter)

        if args.order_swap:
            summary, recs = eval_with_order_swap(tools, fixtures, split_tasks, _run_eval)
        else:
            summary, recs = _run_eval(tools, fixtures, split_tasks)

        edit_ab = None
        if args.verify_edits:
            edit_ab = verify_boundary_edits(tools, fixtures, split_tasks, _run_eval)
            (ws / "edit_ab_report.json").write_text(json.dumps(edit_ab, indent=2, ensure_ascii=False), encoding="utf-8")
            summary = {**summary, "edit_ab": edit_ab}

        out_json = Path(args.out) if args.out else (ws / f"eval_{args.backend}.json")
        out_json.write_text(json.dumps({"summary": summary, "records": recs}, indent=2, ensure_ascii=False), encoding="utf-8")
        write_scorecard(ws / "scorecard.md", f"{ws.name} ({args.backend}:{args.model})", summary, recs, edit_ab=edit_ab)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.cmd == "train":
        from .train_local import LocalTrainConfig, run_sft_then_grpo

        cfg = LocalTrainConfig(
            policy_model=args.policy_model,
            output_dir=args.output_dir,
            sft_epochs=args.sft_epochs,
            grpo_steps=args.grpo_steps,
            group_size=args.group_size,
            prompts_per_step=args.prompts_per_step,
            sft_lr=args.sft_lr,
            grpo_lr=args.grpo_lr,
        )
        run_sft_then_grpo(tools, fixtures, tasks, cfg)
        return

    if args.cmd == "audit":
        res = run_pairwise_audit(
            tasks,
            args.base_eval,
            args.trained_eval,
            args.auditor_model,
            backend=args.backend,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            out_path=args.out,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
