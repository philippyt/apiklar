from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / max(r, 1)
        self.enabled = True
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + ((x @ self.lora_a.t()) @ self.lora_b.t()) * self.scaling


def inject_lora(model: nn.Module, target_suffixes: tuple[str, ...] = DEFAULT_TARGETS, r: int = 16, alpha: int = 32) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    adapters: list[LoRALinear] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not any(name.endswith(s) for s in target_suffixes):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = LoRALinear(module, r=r, alpha=alpha)
        setattr(parent, attr, wrapped)
        adapters.append(wrapped)
    if not adapters:
        raise RuntimeError(f"No nn.Linear layers matched LoRA targets: {target_suffixes}")
    return adapters


@contextmanager
def disable_lora(adapters: list[LoRALinear]) -> Iterator[None]:
    for a in adapters:
        a.enabled = False
    try:
        yield
    finally:
        for a in adapters:
            a.enabled = True


def save_lora_adapter(model: nn.Module, out_dir: str | Path, meta: dict[str, Any]) -> None:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(state, p / "lora_weights.pt")
    (p / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_lora_adapter(model: nn.Module, adapter_dir: str | Path) -> list[LoRALinear]:
    p = Path(adapter_dir)
    meta = json.loads((p / "adapter_meta.json").read_text(encoding="utf-8"))
    adapters = inject_lora(model, r=int(meta.get("lora_r", 16)), alpha=int(meta.get("lora_alpha", 32)))
    weights = torch.load(p / "lora_weights.pt", map_location="cpu", weights_only=True)
    named = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in weights.items():
            if k in named:
                named[k].copy_(v.to(named[k].device, dtype=named[k].dtype))
    return adapters
