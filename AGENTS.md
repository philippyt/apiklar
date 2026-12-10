# AGENTS.md — How Coding Agents Should Run `apiklar`

When asked to make any OpenAPI / Swagger API "AI-ready", follow these 4 steps in order:

1. **Bootstrap the entire workspace (5 seconds, zero GPU, zero credentials):**
   ```bash
   uv run apiklar init path/to/swagger.json --out ./api-ready
   ```
   Verify `gate_passed: true` in the JSON output and inspect `./api-ready/SUMMARY.md`.

2. **Review and (optionally) refine domain realism:**
   - Check `./api-ready/catalog_plan.yaml` (excluded routes and merged selector tools).
   - Check `./api-ready/fixtures.json` and `./api-ready/tasks.jsonl` — add domain-specific Norwegian/English tasks if the user provided extra examples.
   - Re-verify with `uv run apiklar eval ./api-ready --backend mock` (must score `100%`).

3. **Benchmark a model (cloud API or local GPU):**
   - OpenAI-compatible API (OpenAI, OpenRouter, Ollama, vLLM):
     ```bash
     uv run apiklar eval ./api-ready --backend openai --model <model-name> --base-url <url>
     ```
   - Local HF model:
     ```bash
     apiklar eval ./api-ready --backend local --model /path/to/model
     ```
   Inspect `./api-ready/scorecard.md` for routing pass rate, sibling misroute rate, and failure breakdown.

4. **Optional: Train a private local LoRA adapter (single GPU, `pip install -e .[train]`):**
   ```bash
   apiklar train ./api-ready --policy-model /path/to/model --output-dir ./api-ready/runs/local --sft-epochs 2 --grpo-steps 20
   apiklar audit ./api-ready --base-eval ./api-ready/runs/local/eval_base.json --trained-eval ./api-ready/runs/local/eval_trained.json --auditor-model /path/to/auditor
   ```

**Safety rule:** Never commit customer `.env` files, real API tokens, or production data dumps. `fixtures.json` must remain 100% synthetic.
