from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .eval_runner import DEFAULT_SYSTEM_PROMPT, _record_dict, _summarize_scores, write_scorecard
from .lora import disable_lora, inject_lora, load_lora_adapter, save_lora_adapter
from .sandbox import StatefulSandbox
from .schema import TaskItem, ToolCall, ToolSpec, parse_tool_calls, strip_thinking
from .verify import run_anti_goodhart_gate, score_trajectory


@dataclass
class LocalTrainConfig:
    policy_model: str
    output_dir: str
    sft_epochs: int = 2
    sft_lr: float = 1e-4
    grpo_steps: int = 20
    group_size: int = 4
    prompts_per_step: int = 2
    max_new_tokens: int = 220
    max_turns: int = 5
    grpo_lr: float = 2e-5
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    lora_r: int = 16
    lora_alpha: int = 32
    seed: int = 42


def _render_init_prompt(tok: Any, tools: list[ToolSpec], prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "tools": [t.to_chat_tool(compact=True) for t in tools]}
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tok.apply_chat_template(msgs, **kwargs)


def _obs_suffix(outputs: list[Any], ended_with_eos: bool) -> str:
    prefix = "\n" if ended_with_eos else "<|im_end|>\n"
    blocks = "".join(f"\n<tool_response>\n{json.dumps(o, ensure_ascii=False)}\n</tool_response>" for o in outputs)
    return f"{prefix}<|im_start|>user{blocks}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _trim_eos(ids: list[int], eos_id: int | None) -> tuple[list[int], bool]:
    if eos_id is None:
        return list(ids), False
    for i, tid in enumerate(ids):
        if tid == eos_id:
            return list(ids[: i + 1]), True
    return list(ids), False


def _masked_logprobs(model: Any, full_ids: Any, asst_mask: Any) -> Any:
    import torch.nn.functional as F

    out = model(input_ids=full_ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = full_ids[:, 1:]
    mask = asst_mask[:, 1:].bool()
    return F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)[mask]


def _build_gold_sft_sequence(tok: Any, tools: list[ToolSpec], fixtures: dict[str, Any], task: TaskItem) -> tuple[list[int], list[int]] | None:
    calls = list(task.metadata.get("reference_calls") or [])
    if not calls or not task.reference:
        return None
    sb = StatefulSandbox(tools, fixtures)
    cur_ids = tok.encode(_render_init_prompt(tok, tools, task.prompt), add_special_tokens=False)
    cur_mask = [0] * len(cur_ids)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []

    for i, c in enumerate(calls, start=1):
        st = sb.execute(ToolCall(str(c["name"]), dict(c.get("arguments", {}))), turn=i)
        if not st.ok:
            return None
        call_txt = "<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c.get("arguments", {})}, ensure_ascii=False) + "\n</tool_call>"
        c_ids = tok.encode(call_txt, add_special_tokens=False) + eos
        cur_ids.extend(c_ids)
        cur_mask.extend([1] * len(c_ids))
        obs_ids = tok.encode(_obs_suffix([st.result], ended_with_eos=True), add_special_tokens=False)
        cur_ids.extend(obs_ids)
        cur_mask.extend([0] * len(obs_ids))

    ans_ids = tok.encode(task.reference, add_special_tokens=False) + eos
    cur_ids.extend(ans_ids)
    cur_mask.extend([1] * len(ans_ids))
    return cur_ids, cur_mask


def _run_group(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    model: Any,
    tok: Any,
    task: TaskItem,
    group_size: int,
    max_new_tokens: int,
    max_turns: int,
    do_sample: bool,
) -> list[dict[str, Any]]:
    import torch

    prompt_ids = tok.encode(_render_init_prompt(tok, tools, task.prompt), add_special_tokens=False)
    device = next(model.parameters()).device
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(group_size, 1)
    gen_kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    if do_sample:
        gen_kw.update({"temperature": 0.85, "top_p": 0.95})

    with torch.no_grad():
        t1 = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), **gen_kw)

    trajs: list[dict[str, Any]] = []
    for g in range(group_size):
        sb = StatefulSandbox(tools, fixtures)
        cur_ids = list(prompt_ids)
        cur_mask = [0] * len(prompt_ids)
        comp_ids, hit_eos = _trim_eos(t1[g][len(prompt_ids) :].tolist(), tok.eos_token_id)
        final_reply, turns_used = "", 0

        for turn in range(1, max_turns + 1):
            turns_used = turn
            if turn > 1:
                tin = torch.tensor([cur_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    gen = model.generate(input_ids=tin, attention_mask=torch.ones_like(tin), **gen_kw)
                comp_ids, hit_eos = _trim_eos(gen[0][len(cur_ids) :].tolist(), tok.eos_token_id)
            if not comp_ids:
                break
            cur_ids.extend(comp_ids)
            cur_mask.extend([1] * len(comp_ids))
            txt = tok.decode(comp_ids, skip_special_tokens=True)
            calls = parse_tool_calls(txt)
            if not calls:
                final_reply = strip_thinking(txt)
                break
            outs = [sb.execute(c, turn=turn).result for c in calls]
            if turn >= max_turns:
                break
            obs_ids = tok.encode(_obs_suffix(outs, ended_with_eos=hit_eos), add_special_tokens=False)
            cur_ids.extend(obs_ids)
            cur_mask.extend([0] * len(obs_ids))

        trajs.append({
            "task": task,
            "full_ids": cur_ids,
            "assistant_mask": cur_mask,
            "final_reply": final_reply,
            "trace": [s.to_dict() for s in sb.trace],
            "sandbox_state": sb.snapshot(),
            "turns": turns_used,
        })
    return trajs


def eval_local_model(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    model: Any,
    tok: Any,
    max_new_tokens: int = 220,
    max_turns: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    scores, records = [], []
    for task in tasks:
        tr = _run_group(tools, fixtures, model, tok, task, 1, max_new_tokens, max_turns, do_sample=False)[0]
        sc = score_trajectory(task, tr["final_reply"], tr["trace"], tr["sandbox_state"])
        scores.append(sc)
        records.append(_record_dict(task, tr["final_reply"], tr["trace"], tr["sandbox_state"], tr["turns"], sc))
    return _summarize_scores(scores, records), records


def eval_local_checkpoint(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    model_path: str,
    adapter_dir: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    if adapter_dir:
        load_lora_adapter(model, adapter_dir)
    return eval_local_model(tools, fixtures, tasks, model, tok)


def run_sft_then_grpo(
    tools: list[ToolSpec],
    fixtures: dict[str, Any],
    tasks: list[TaskItem],
    cfg: LocalTrainConfig,
) -> dict[str, Any]:
    """Optional Stage 4: brief gold SFT warm-start + assistant-masked multi-turn LoRA GRPO."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gate = run_anti_goodhart_gate(tools, fixtures, tasks)
    (out_dir / "gate_report.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    if not gate["passed"]:
        raise RuntimeError(f"Pre-flight Anti-Goodharting Gate failed: {gate}")

    tok = AutoTokenizer.from_pretrained(cfg.policy_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    policy = AutoModelForCausalLM.from_pretrained(cfg.policy_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    adapters = inject_lora(policy, r=cfg.lora_r, alpha=cfg.lora_alpha)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.enable_input_require_grads()

    train_tasks = [t for t in tasks if t.split == "train"] or list(tasks)
    eval_tasks = [t for t in tasks if t.split == "eval"] or train_tasks[:8]

    base_eval, base_recs = eval_local_model(tools, fixtures, eval_tasks, policy, tok, cfg.max_new_tokens, cfg.max_turns)
    (out_dir / "eval_base.json").write_text(json.dumps({"summary": base_eval, "records": base_recs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[BASE EVAL] {base_eval}", flush=True)

    # Phase 1: Assistant-masked SFT warm-start on train gold multi-turn demonstrations
    sft_seqs = [s for t in train_tasks if (s := _build_gold_sft_sequence(tok, tools, fixtures, t)) is not None]
    if cfg.sft_epochs > 0 and sft_seqs:
        sft_opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=cfg.sft_lr, weight_decay=0.01)
        policy.train()
        for ep in range(1, cfg.sft_epochs + 1):
            random.shuffle(sft_seqs)
            losses: list[float] = []
            for ids, mask in sft_seqs:
                sft_opt.zero_grad(set_to_none=True)
                lps = _masked_logprobs(policy, torch.tensor([ids], dtype=torch.long, device="cuda"), torch.tensor([mask], dtype=torch.long, device="cuda"))
                loss = -lps.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                sft_opt.step()
                losses.append(float(loss.item()))
            print(f"[SFT EPOCH {ep}/{cfg.sft_epochs}] mean_nll={sum(losses)/len(losses):.4f} (n={len(losses)})", flush=True)

    sft_eval, sft_recs = eval_local_model(tools, fixtures, eval_tasks, policy, tok, cfg.max_new_tokens, cfg.max_turns)
    (out_dir / "eval_sft.json").write_text(json.dumps({"summary": sft_eval, "records": sft_recs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[POST-SFT EVAL] {sft_eval}", flush=True)

    # Phase 2: Assistant-masked Multi-Turn LoRA GRPO anchored to base policy via disable_lora()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=cfg.grpo_lr, weight_decay=0.01)
    history: list[dict[str, Any]] = []
    for step in range(1, cfg.grpo_steps + 1):
        st0 = time.perf_counter()
        batch = [train_tasks[(step * cfg.prompts_per_step + i) % len(train_tasks)] for i in range(cfg.prompts_per_step)]
        policy.eval()
        rollouts = [r for t in batch for r in _run_group(tools, fixtures, policy, tok, t, cfg.group_size, cfg.max_new_tokens, cfg.max_turns, True)]
        scores = [score_trajectory(r["task"], r["final_reply"], r["trace"], r["sandbox_state"]) for r in rollouts]

        advs = [0.0] * len(rollouts)
        by_t: dict[str, list[int]] = {}
        for i, r in enumerate(rollouts):
            by_t.setdefault(r["task"].id, []).append(i)
        for idxs in by_t.values():
            rs = [scores[i].reward for i in idxs]
            mu = sum(rs) / len(rs)
            sd = math.sqrt(sum((x - mu) ** 2 for x in rs) / max(len(rs), 1))
            for i in idxs:
                advs[i] = (scores[i].reward - mu) / (sd + 1e-4) if sd > 1e-4 else 0.0

        policy.train()
        opt.zero_grad(set_to_none=True)
        tot_kl, n_act = 0.0, 0
        for i, r in enumerate(rollouts):
            if abs(advs[i]) < 1e-6 or sum(r["assistant_mask"][1:]) == 0:
                continue
            fseq = torch.tensor([r["full_ids"]], dtype=torch.long, device="cuda")
            amask = torch.tensor([r["assistant_mask"]], dtype=torch.long, device="cuda")
            with torch.no_grad():
                with disable_lora(adapters):
                    ref_lp = _masked_logprobs(policy, fseq, amask)
                old_lp = _masked_logprobs(policy, fseq, amask)
            cur_lp = _masked_logprobs(policy, fseq, amask)
            ratio = torch.exp(cur_lp - old_lp)
            surr = torch.min(ratio * advs[i], torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advs[i])
            log_r = ref_lp - cur_lp
            kl_tok = torch.exp(log_r) - log_r - 1.0
            loss = (-surr + cfg.kl_beta * kl_tok).mean() / max(len(rollouts), 1)
            loss.backward()
            tot_kl += float(kl_tok.mean().item())
            n_act += 1
        if n_act > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        row = {
            "step": step,
            "mean_reward": round(sum(s.reward for s in scores) / len(scores), 4),
            "routing_pass": round(sum(1 for s in scores if s.routing_passed) / len(scores), 4),
            "kl_nats": round(tot_kl / max(n_act, 1), 4),
            "step_s": round(time.perf_counter() - st0, 2),
        }
        history.append(row)
        print(f"[GRPO {step:02d}/{cfg.grpo_steps}] {row}", flush=True)

    trained_eval, trained_recs = eval_local_model(tools, fixtures, eval_tasks, policy, tok, cfg.max_new_tokens, cfg.max_turns)
    (out_dir / "eval_trained.json").write_text(json.dumps({"summary": trained_eval, "records": trained_recs}, indent=2, ensure_ascii=False), encoding="utf-8")
    write_scorecard(out_dir / "scorecard_trained.md", f"{cfg.policy_model} + LoRA", trained_eval, trained_recs)
    save_lora_adapter(policy, out_dir / "lora_adapter", {"policy_model": cfg.policy_model, "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha})

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "gate": gate,
        "eval_base": base_eval,
        "eval_sft": sft_eval,
        "eval_trained": trained_eval,
        "delta_vs_base": {
            "tool_routing_pass_rate": round(trained_eval["tool_routing_pass_rate"] - base_eval["tool_routing_pass_rate"], 4),
            "sibling_misroute_rate": round(trained_eval["sibling_misroute_rate"] - base_eval["sibling_misroute_rate"], 4),
            "critical_pass_rate": round(trained_eval["critical_pass_rate"] - base_eval["critical_pass_rate"], 4),
            "mean_reward": round(trained_eval["mean_reward"] - base_eval["mean_reward"], 4),
        },
        "grpo_history": history,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TRAINED EVAL] {trained_eval} | DELTA={report['delta_vs_base']}", flush=True)
    return report


def run_independent_audit(
    tasks: list[TaskItem],
    base_eval_path: str | Path,
    trained_eval_path: str | Path,
    auditor_model: str,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Position-debiased AB/BA independent audit over executed tool traces + final answers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    b_by = {r["task_id"]: r for r in json.loads(Path(base_eval_path).read_text(encoding="utf-8"))["records"]}
    t_by = {r["task_id"]: r for r in json.loads(Path(trained_eval_path).read_text(encoding="utf-8"))["records"]}
    task_by = {t.id: t for t in tasks}

    tok = AutoTokenizer.from_pretrained(auditor_model)
    model = AutoModelForCausalLM.from_pretrained(auditor_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    model.eval()

    def fmt(rec: dict[str, Any]) -> str:
        lines = ["VERKTØYKALL:"] + [
            f"  - T{s['turn']} {s['name']}({json.dumps(s['arguments'], ensure_ascii=False)}) -> ok={s['ok']} {json.dumps(s['result'], ensure_ascii=False)[:220]}"
            for s in (rec.get("tool_trace") or [])
        ]
        if len(lines) == 1:
            lines.append("  (ingen)")
        lines.append(f"ENDELIG SVAR:\n{rec.get('response', '')}")
        return "\n".join(lines)

    def judge(tid: str, ca: str, cb: str) -> str:
        t = task_by[tid]
        prompt = (
            "Du er en streng uavhengig evaluator. Sammenlign Kandidat A og B mot oppgaven og forventet verktøy.\n"
            f"OPPGAVE: {t.prompt}\nFORVENTET VERKTØY: {t.metadata.get('target_tools')}\n"
            f"FORVENTEDE ARGUMENTER: {t.metadata.get('expected_args')}\n"
            f"FORBUDTE FORVEKSLINGSVERKTØY: {t.metadata.get('forbidden_tools')}\n\n"
            f"KANDIDAT A:\n{ca}\n\nKANDIDAT B:\n{cb}\n\nSvar kun med ett ord: A, B eller TIE."
        )
        msgs = [{"role": "user", "content": prompt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(s, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        m = re.search(r"\b(TIE|A|B)\b", tok.decode(gen[0][enc.input_ids.shape[1] :], skip_special_tokens=True).upper())
        return m.group(1) if m else "TIE"

    w_tr = w_ba = ties = 0
    items = []
    for tid, tr in t_by.items():
        if tid not in b_by:
            continue
        ab, ba = judge(tid, fmt(b_by[tid]), fmt(tr)), judge(tid, fmt(tr), fmt(b_by[tid]))
        if ab == "B" and ba == "A":
            v, w_tr = "trained", w_tr + 1
        elif ab == "A" and ba == "B":
            v, w_ba = "base", w_ba + 1
        else:
            v, ties = "tie", ties + 1
        items.append({"task_id": tid, "ab": ab, "ba": ba, "verdict": v})

    res = {
        "auditor_model": auditor_model,
        "n": len(items),
        "trained_wins": w_tr,
        "base_wins": w_ba,
        "ties": ties,
        "trained_win_rate_excl_ties": round(w_tr / max(w_tr + w_ba, 1), 4),
        "goodhart_warning": w_ba > w_tr,
        "items": items,
    }
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
