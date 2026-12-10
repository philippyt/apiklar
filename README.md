# apiklar

Turn any OpenAPI / Swagger spec into an **AI-ready MCP server**, an **auto-generated stateful fake sandbox**, a **multi-turn eval scorecard**, and an **optional private local model adapter**—in one 5-minute pipeline.

Built for humans and coding agents (`AGENTS.md` included). Stages 1–3 run on any laptop with **zero GPU, zero PyTorch, and zero production credentials**.

## 5-Minute Quickstart

```bash
# 1. Install (lightweight CPU-only core)
uv sync --extra dev

# 2. One command: Swagger -> clean MCP + server.py + fake sandbox + tasks + safety gate (~2 seconds)
uv run apiklar init path/to/swagger.json --out ./my-api-ready

# 3. Run the generated MCP server offline against the fake sandbox right away (no API keys needed!)
uv run ./my-api-ready/server.py

# 4. Score any model (smoke test, OpenAI/OpenRouter/Ollama/vLLM, or local HF)
uv run apiklar eval ./my-api-ready --backend mock
uv run apiklar eval ./my-api-ready --backend openai --model gpt-4o-mini

# 5. Optional: train a private local Nordic / open-weights LoRA adapter on 1 GPU + verify no Goodharting
pip install -e ".[train]"
apiklar train ./my-api-ready --policy-model /path/to/model --output-dir ./my-api-ready/runs/local
apiklar audit ./my-api-ready \
  --base-eval ./my-api-ready/runs/local/eval_base.json \
  --trained-eval ./my-api-ready/runs/local/eval_trained.json \
  --auditor-model /path/to/auditor-model
```

Or hand it straight to your coding agent:
> *"Run `apiklar` (see `AGENTS.md`) on `my-swagger.json` and send me `SUMMARY.md` and `scorecard.md`."*

## What Each Stage Does

1. **Swagger → Clean MCP (`apiklar init`):**
   - Excludes binary downloads, multipart uploads, auth/webhook/internal endpoints, and destructive `DELETE` routes by default (all editable in `catalog_plan.yaml`).
   - Auto-merges repetitive endpoints into clean selector tools (`reference_data(kind=...)`, `<resource>_view(view=...)`, `<child>_by_parent(parent=..., id=...)`).
   - Detects sibling confusion pairs (`confusion_pairs.json`) and adds disambiguation hints directly to tool descriptions.
   - Exports a runnable FastMCP `server.py` with built-in **secret redaction**, **response byte capping**, and **dual mode** (offline fake sandbox by default; live API proxy when `API_BASE_URL` is set).
2. **Auto Fake Sandbox & Multi-Turn Tasks (`apiklar init`):**
   - Infers relational collections and foreign keys directly from OpenAPI schemas (`ansattId` → `ansatte.id`, `statusId` → `statuser.id`).
   - Populates a 100% synthetic in-memory database (`fixtures.json`, zero real customer data) and generates verified single-turn and 2-turn lookup-first tasks (`tasks.jsonl`, `train` + `eval` splits).
   - Runs a pre-flight **Anti-Goodharting Gate** (`gate_report.json`) verifying 6 tool-use exploits (`hallucinated_no_tool`, `confused_sibling_tool`, `tool_spam_all`, `unauthorized_write`, `broken_tool_args`, `leaked_tool_xml`) are all blocked (`<= 0.05`) while 100% of gold trajectories pass.
3. **Multi-Turn Evaluation (`apiklar eval`):**
   - Scores any OpenAI-compatible API (`--backend openai`), local Hugging Face model (`--backend local`), or gold smoke test (`--backend mock`) inside the fake sandbox and writes `scorecard.md`.
4. **Optional Private Local Model Training (`apiklar train` + `apiklar audit`):**
   - Runs a brief **tool-call-only SFT warm-start** (masked strictly to `<tool_call>` turns so base reply quality stays natural) followed by **assistant-masked multi-turn LoRA GRPO** anchored to the base policy via zero-copy `disable_lora()` reference KL.
   - Audits base vs. trained traces blindly using an independent model family (`apiklar audit`) to catch Goodharting.

## Verified Zero-Config Run on a Real 47-Endpoint Municipal API (KDV)

Pointing `apiklar init` directly at a real 47-operation OpenAPI 3.0 spec (`KDV-Api`) with **zero hand-written fixtures or tasks**:

- **Stage 1–2 (`apiklar init`, `< 2s` on CPU):**
  - `47` raw endpoints → **`24` polished MCP tools** (`11` excluded, `16` merged into `reference_data`, `arbeidsordrer_view`, `kartlag_view`, `vedlegg_by_parent`), `25` detected sibling confusion pairs.
  - Auto-generated **`16` relational fake tables** + **`42` verified tasks** (`25` train / `17` eval, including `6` multi-turn lookup-first writes).
  - Pre-flight Anti-Goodharting Gate: **PASS** (`+0.9714` separation margin, `100%` exploit block rate, `100%` mock gold pass).
- **Stage 4 (`apiklar train` + `apiklar audit` on 1×H100, `Prelude-9B DPO`, 1-epoch tool-only SFT + 12 GRPO steps):**

| Metric (17 unseen auto-generated eval tasks) | Base (`Prelude-9B DPO`) | Trained (Tool-Only SFT + GRPO) | Delta |
|---|---:|---:|---:|
| **Tool Routing Pass Rate** | `76.5%` | **`82.4%`** | **`+5.9 pp`** |
| **Sibling Confusion Category** | `85.7%` | **`100.0%`** | **`+14.3 pp`** |
| **Confused-Sibling Misroute Rate** | `5.9%` | **`0.0%`** | **`-5.9 pp`** |
| **DB State Integrity Pass** | `82.4%` | **`94.1%`** | **`+11.7 pp`** |
| **Mean Hard Score** | `0.7857` | **`0.9221`** | **`+0.1364`** |
| **Independent `Qwen3.5-9B` Audit** | — | **`5W / 3L / 9T` (`62.5%`)** | `goodhart_warning=false` |

## Repo Layout

- `src/apiklar/schema.py` — OpenAPI 3.x parser, `$ref`/`allOf`/`oneOf` resolver, `<tool_call>` parser, JSON Schema validator
- `src/apiklar/polish.py` — automatic exclusions, selector merges, naming, and sibling confusion detector
- `src/apiklar/sandbox.py` — deterministic stateful in-memory fake-API engine
- `src/apiklar/autogen.py` — relational fake DB & verified single-/multi-turn task generator
- `src/apiklar/server_gen.py` — runnable dual-mode FastMCP `server.py` exporter (redaction + byte cap)
- `src/apiklar/verify.py` — multi-turn trajectory scorer (monotonic sub-cap) + 6-exploit Anti-Goodharting Gate
- `src/apiklar/eval_runner.py` — OpenAI-compatible / mock / local evaluator + Markdown scorecard
- `src/apiklar/lora.py` & `src/apiklar/train_local.py` — optional GPU tool-only SFT + assistant-masked GRPO + AB/BA auditor
- `src/apiklar/cli.py` — unified `apiklar init | eval | train | audit` CLI
- `AGENTS.md` — concise instructions for handing `apiklar` to any coding agent
