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

# 2. Run the generated MCP server against the offline fake sandbox
uv run ./my-api/server.py

# 3. Point server.py at a real API instead
API_BASE_URL=https://api.example.com API_HEADERS='{"Authorization":"Bearer ..."}' uv run ./my-api/server.py

# 4. Evaluate a model (or compare any two eval runs with a cloud or local judge)
uv run apiklar eval ./my-api --backend mock
uv run apiklar eval ./my-api --backend openai --model gpt-4o-mini --base-url https://api.openai.com/v1
uv run apiklar audit ./my-api --base-eval ./my-api/eval_a.json --trained-eval ./my-api/eval_b.json --backend openai --auditor-model gpt-4o-mini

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

- **Stage 1 (`init` / polish):** Parses OpenAPI 3.x, drops binary downloads, multipart uploads, external/system routes, and `DELETE` by default (`catalog_plan.yaml`), merges lookup tables (`reference_data`), view variants (`*_view`), and parent sub-resources (`*_by_parent`), flags similar tool pairs (`confusion_pairs.json`), and writes `server.py` with secret redaction and response size capping.
- **Stage 2 (`init` / sandbox):** Infers tables and foreign keys from the schemas, creates synthetic rows in `fixtures.json`, and generates single-turn and multi-turn lookup-first tasks in `tasks.jsonl`.
- **Stage 3 (`eval`):** Runs a pre-flight gate against 6 tool-use exploits (`hallucinated_no_tool`, `confused_sibling_tool`, `tool_spam_all`, `unauthorized_write`, `broken_tool_args`, `leaked_tool_xml`), evaluates any model in the sandbox, and writes `scorecard.md`.
- **Stage 4 (`train` / `audit`):** Optional 1-epoch tool-call-only SFT warm-start followed by assistant-masked multi-turn LoRA GRPO and AB/BA pairwise auditing with a second model.

## Example Run (47-Endpoint KDV OpenAPI Spec)

- `apiklar init` (`0.25 s` on CPU): 47 raw operations reduced to 24 tools (11 excluded, 16 merged into 4 selector tools), 16 synthetic tables, 42 tasks (25 train / 17 eval), gate passed (`1.0` gold vs `0.0286` worst exploit).
- `apiklar train` + `audit` on 1x H100 (`Prelude-9B DPO`, audited by `Qwen3.5-9B`, 17 unseen eval tasks): tool routing `76.5% -> 82.4%`, sibling confusion `85.7% -> 100.0%`, sibling misroutes `5.9% -> 0.0%`, DB state pass `82.4% -> 94.1%`, audit `5W / 3L / 9T` (`goodhart_warning=false`).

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
