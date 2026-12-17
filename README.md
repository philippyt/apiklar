# apiklar

CLI tool that takes an OpenAPI 3.x (Swagger) file and outputs:

1. A cleaned MCP tool catalog (`tools.json`) and runnable FastMCP server (`server.py`).
2. An auto-generated in-memory fake database (`fixtures.json`) and test tasks (`tasks.jsonl`).
3. A multi-turn evaluator (`eval`) and safety gate (`gate_report.json`).
4. Optional single-GPU LoRA training (`train`) and pairwise auditing (`audit`).

No GPU or PyTorch is needed for stages 1 to 3.

## Models

You are not tied to any specific model:

- **MCP server (`server.py`):** Standard FastMCP. Works with Claude, ChatGPT, Copilot, Cursor, or any MCP client.
- **Evaluation and auditing (`apiklar eval`, `apiklar audit`):** Works with any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, OpenRouter, Ollama, vLLM) or any local Hugging Face model. Use `audit` to compare any two eval files blindly (for example two black-box models, or before/after editing tool descriptions).
- **Optional local training (`apiklar train`):** Deterministic Python reward checking, no external judge model required. Pass any local Hugging Face checkpoint via `--policy-model` (tested with Qwen and Prelude ChatML tool-calling templates).

## Quickstart

```bash
uv sync --extra dev

# 1. Build MCP catalog, server.py, fake sandbox, tasks, and run safety gate
uv run apiklar init path/to/swagger.json --out ./my-api
# Optional: rewrite tool descriptions into plain English with an OpenAI-compatible model
uv run apiklar init path/to/swagger.json --out ./my-api --polish-llm gpt-5.6-luna

# 2. Run the generated MCP server against the offline fake sandbox
uv run ./my-api/server.py

# 3. Point server.py at a real API instead
API_BASE_URL=https://api.example.com API_HEADERS='{"Authorization":"Bearer ..."}' uv run ./my-api/server.py

# 4. Evaluate a model (with optional order-swap and edit-vs-sham checks) or compare two runs
uv run apiklar eval ./my-api --backend mock
uv run apiklar eval ./my-api --backend openai --model gpt-5.6-luna --base-url https://api.openai.com/v1 --order-swap --verify-edits
uv run apiklar audit ./my-api --base-eval ./my-api/eval_a.json --trained-eval ./my-api/eval_b.json --backend openai --auditor-model gpt-5.6-luna

# 5. Optional: train a local LoRA adapter on 1 GPU and run a local audit
pip install -e ".[train]"
apiklar train ./my-api --policy-model /path/to/model --output-dir ./my-api/runs/local
apiklar audit ./my-api \
  --base-eval ./my-api/runs/local/eval_base.json \
  --trained-eval ./my-api/runs/local/eval_trained.json \
  --backend local \
  --auditor-model /path/to/auditor-model
```

See `AGENTS.md` if you want a coding agent to run these steps for you.

## Stages

- **Stage 1 (`init` / polish):** Parses OpenAPI 3.x, drops binary downloads, multipart uploads, external/system routes, and `DELETE` by default (`catalog_plan.yaml`), merges read routes per resource into `find_*` tools, merges lookup tables (`reference_data`) and parent sub-resources (`*_by_parent`), adds server-side `*_name` / `*_names` foreign-key resolvers, disambiguates long shared prefixes, flags overlapping pairs (`confusion_pairs.json`) with symmetric rival-free boundary clauses, and writes `server.py` with secret redaction and response size capping.
- **Stage 2 (`init` / sandbox):** Infers tables and foreign keys from the schemas, creates synthetic rows in `fixtures.json`, and generates single-turn, auto-resolved write, and sibling-borrowing tasks in `tasks.jsonl`.
- **Stage 3 (`eval`):** Runs a pre-flight gate against 6 tool-use exploits (`hallucinated_no_tool`, `confused_sibling_tool`, `tool_spam_all`, `unauthorized_write`, `broken_tool_args`, `leaked_tool_xml`), evaluates any model in the sandbox (with optional `--order-swap` sensitivity and `--verify-edits` sham-vs-clause A/B checks), and writes `scorecard.md`.
- **Stage 4 (`train` / `audit`):** Optional 1-epoch tool-call-only SFT warm-start followed by assistant-masked multi-turn LoRA GRPO and AB/BA pairwise auditing with a second model.

## Example run

- `apiklar init` (`0.25 s` on CPU): 47 raw operations reduced to 17 tools (11 excluded, 28 merged into consolidated `find_*` and selector tools), 16 synthetic tables, gate passed (`1.0` gold vs `0.027` worst exploit).
- `apiklar eval` + `train` + `audit` on 1x H100 (`Prelude-9B DPO`, audited by `Qwen3.5-9B`, 15 unseen eval tasks): full pass rate `33.3%` (bare 47-op spec) -> `46.7%` (polished 17-tool MCP, zero training) -> `66.7%` (after 1 ep SFT + 12 GRPO steps), DB state pass `73.3% -> 86.7%`, sibling misroutes `0.0%`, audit `4W / 3L / 8T` (`goodhart_warning=false`).

## Layout

- `src/apiklar/schema.py`: OpenAPI parser, schema resolver, tool-call parser, argument validator
- `src/apiklar/polish.py`: Exclusions, selector merges, confusion pair detection
- `src/apiklar/sandbox.py`: In-memory fake API runner
- `src/apiklar/autogen.py`: Synthetic fixture and task generator
- `src/apiklar/server_gen.py`: FastMCP `server.py` generator
- `src/apiklar/verify.py`: Trajectory scorer and pre-flight exploit gate
- `src/apiklar/eval_runner.py`: Mock, OpenAI-compatible, and local evaluators plus `scorecard.md`
- `src/apiklar/lora.py`, `src/apiklar/train_local.py`: Optional GPU training and audit
- `src/apiklar/cli.py`: `apiklar init | eval | train | audit`
