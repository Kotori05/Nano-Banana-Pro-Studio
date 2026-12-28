"""Local cost *estimates* and per-process accounting.

No provider balance is inferred here. Ordinary Gemini / OpenAI model API keys
do not expose a universal remaining-credit endpoint. Estimates come from the
official price sheets pinned in docs/ASYNC-BILLING.md; final bills belong to
the provider consoles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import threading
from typing import Any
from uuid import uuid4

PRICES_VERIFIED = "2026-12-22"
USD = "USD"
BALANCE_TEXT = "余额不可查询：官方未提供通用 API Key 余额接口；以供应商账单为准。"
BILLING_DISCLAIMER = "本地估算，非云端账单；单位 USD。"

# Paid-tier image output equivalents in USD. Input/text/thinking/tools are not
# included in the pre-dispatch base output estimate.
_GEMINI = {
    "gemini-nano-banana-3": {
        "input": 1.50, "text_output": 7.50, "image_rate": 30.0,
        "sizes": {"1K": .0336, "2K": .0504, "4K": .113, "8K": .3402},
        "batch_sizes": {"1K": .0168, "2K": .0252, "4K": .0567, "8K": .1701},
    },
    "gemini-nano-banana-2.1": {
        "input": 1.50, "text_output": 7.50, "image_rate": 30.0,
        "sizes": {"1K": .0336, "2K": .0504, "4K": .113},
        "batch_sizes": {"1K": .0168, "2K": .0252, "4K": .0567},
    },
    "gemini-3.1-flash-image": {
        "input": .50, "text_output": 3.0, "image_rate": 60.0,
        "sizes": {"0.5K": .045, "1K": .067, "2K": .101, "4K": .151},
    },
    "gemini-3.1-flash-lite-image": {
        "input": .25, "text_output": 1.50, "image_rate": 30.0,
        "sizes": {"1K": .0336},
    },
    "gemini-3-pro-image": {
        "input": 2.0, "text_output": 12.0, "image_rate": 120.0,
        "sizes": {"1K": .134, "2K": .134, "4K": .24},
    },
    "gemini-2.5-flash-image": {"sizes": {"1K": .039}},
}
_OPENAI = {
    "gpt-image-2", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst",
    "gpt-image-2.6-flare", "gpt-image-2.6-sunburst",
}
_OPENAI_USAGE_RATES = {
    "standard": {"image_in": 8.0, "image_out": 30.0, "text_in": 5.0},
    "background": {"image_in": 8.0, "image_out": 30.0, "text_in": 5.0},
    "batch": {"image_in": 4.0, "image_out": 15.0, "text_in": 2.5},
}


@dataclass
class CostEstimate:
    amount_usd: float | None
    display: str
    basis: str
    provider: str = ""
    model: str = ""
    mode: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normal_mode(mode: str) -> str:
    value = str(mode or "standard").lower()
    if value in {"batch", "batch api", "批处理"}:
        return "batch"
    if value in {"background", "background mode", "后台", "后台任务"}:
        return "background"
    return "standard"


def estimate_cost(provider: str, model: str, mode: str = "standard",
                  image_size: str = "1K", *, quality: str = "auto") -> CostEstimate:
    mode = normal_mode(mode)
    if model in _OPENAI:
        rates = _OPENAI_USAGE_RATES[mode]
        return CostEstimate(
            None,
            f"按实际用量：图像输出 ${rates['image_out']:.0f}/M tokens（quality={quality} 无固定张数价格）",
            "仅响应 usage 充分时按 token 估算；quality=auto 的 tokens 取决于实际生成结果；"
            "输入图/文本及主线模型费用另计。Batch 的图片输入/输出单价减半。",
            provider, model, mode,
        )
    p = _GEMINI.get(model)
    if p is None:
        return CostEstimate(None, "计价未知：该模型未收录，以供应商账单为准", "不推测未知模型价格", provider, model, mode)
    size = str(image_size or "1K").strip().upper()
    unit = (p.get("batch_sizes") if mode == "batch" else None) or p.get("sizes", {})
    unit = unit.get(size) if isinstance(unit, dict) else unit
    if unit is None:
        return CostEstimate(None, f"计价未知：未收录该模型的 {size} 尺寸基础输出价", "以供应商账单为准", provider, model, mode)
    # Explicit Batch equivalents above retain published rounding (e.g. NB3
    # 4K Batch is $0.0567, not simply 0.113/2). Other models publish 50% off.
    amount = unit if p.get("batch_sizes") and mode == "batch" else unit * (.5 if mode == "batch" else 1.0)
    kind = "Batch 半价" if mode == "batch" else "Standard" if mode == "standard" else "Background · soonest"
    return CostEstimate(
        round(amount, 8), f"≈ ${amount:.4f} USD 基础图像输出（{kind}）",
        "仅按所选分辨率的图像输出等价价估算；不含输入图/文本、文字与思考输出、"
        "Google Search、自定义尺寸及税费。以实际 usage / 账单为准。",
        provider, model, mode,
    )


def estimate_text(provider: str, model: str, mode: str, image_size: str) -> str:
    estimate = estimate_cost(provider, model, mode, image_size)
    return f"**本次预期计价**：{estimate.display}\n\n{estimate.basis}"


def _ints(value: Any, prefix: str = "") -> dict[str, int]:
    """Collect numeric usage fields without trusting arbitrary payload strings."""
    result: dict[str, int] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}_{key}".strip("_").lower()
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                result[name] = int(item)
            elif isinstance(item, dict):
                result.update(_ints(item, name))
    return result


def _tokens(fields: Any, key: str) -> int | None:
    value = fields.get(key) if isinstance(fields, dict) else None
    return value if type(value) is int and value >= 0 else None


def cost_from_usage(provider: str, model: str, mode: str, usage: Any,
                    *, image_count: int = 1) -> tuple[float, str] | None:
    """Best-effort estimate from reported usage. Unknown shapes return None."""
    if not isinstance(usage, dict) or not usage:
        return None
    mode = normal_mode(mode)
    if model in _OPENAI:
        rate = _OPENAI_USAGE_RATES[mode]
        out = _tokens(usage, "output_tokens")
        if out is None:
            out = _tokens(usage.get("output_tokens_details"), "image_tokens")
        if out is None:
            return None
        # For GPT Image output tokens are image output tokens; details, when
        # present, are used to split input modalities rather than guessed.
        amount = out * rate["image_out"] / 1_000_000
        details = usage.get("input_tokens_details")
        text_in = _tokens(details, "text_tokens")
        image_in = _tokens(details, "image_tokens")
        total_in = _tokens(usage, "input_tokens")
        if text_in is not None:
            amount += text_in * rate["text_in"] / 1_000_000
        if image_in is not None:
            amount += image_in * rate["image_in"] / 1_000_000
        if text_in is None and image_in is None and total_in is not None:
            # With no modality breakdown, only add input at the lower text rate
            # as an explicitly labelled estimate (can understate image input).
            amount += total_in * rate["text_in"] / 1_000_000
        return round(amount, 8), f"由用量估算：OpenAI output {out} image tokens（USD）"

    p = _GEMINI.get(model)
    if p is None:
        return None
    nums = _ints(usage)

    def pick(*substrings: str) -> int | None:
        matches = [(len(k), v) for k, v in nums.items() if all(s in k for s in substrings)]
        return min(matches)[1] if matches else None

    image_tokens = pick("output", "image_tokens")
    if image_tokens is None:
        image_tokens = nums.get("image_tokens")  # explicit unprefixed output field only
    if image_tokens is not None and "image_rate" in p:
        multiplier = .5 if mode == "batch" else 1.0
        amount = image_tokens * p["image_rate"] * multiplier / 1_000_000
        detail = f"由用量估算：{image_tokens} 图像输出 tokens（未含文字/思考输出）"
        if "input" in p:
            input_tokens = pick("total_input_tokens") or pick("input_tokens")
            if input_tokens is not None:
                amount += input_tokens * p["input"] * multiplier / 1_000_000
                detail += f" + {input_tokens} 输入 tokens"
        return round(amount, 8), detail + "（usage 估算）"
    # Usage layouts differ by endpoint. Do not turn an unknown total-output
    # count into a dollar amount; keep the clearly labelled pre-dispatch estimate.
    return None


@dataclass
class Charge:
    key: str
    provider: str
    model: str
    mode: str
    amount_usd: float | None
    basis: str
    estimate: bool = True
    timestamp: str = ""


class CostLedger:
    """Thread-safe cumulative estimates for this Python process launch only."""

    def __init__(self) -> None:
        self.started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        self._charges: dict[str, Charge] = {}
        self._lock = threading.RLock()

    def charge(self, *, provider: str, model: str, mode: str, amount: float | None,
               basis: str = "") -> str:
        key = uuid4().hex
        self._put(key, provider, model, mode, amount, basis, estimate=True)
        return key

    def _put(self, key: str, provider: str, model: str, mode: str,
             amount: float | None, basis: str, *, estimate: bool) -> None:
        with self._lock:
            old = self._charges.get(key)
            self._charges[key] = Charge(
                key, provider, model, normal_mode(mode), float(amount) if amount is not None else None, basis,
                estimate, old.timestamp if old else datetime.now().astimezone().isoformat(timespec="seconds"),
            )

    def settle(self, key: str, amount: float, basis: str) -> None:
        with self._lock:
            if key in self._charges:
                old = self._charges[key]
                self._charges[key] = Charge(
                    key, old.provider, old.model, old.mode, float(amount), basis,
                    False, old.timestamp,
                )

    def snapshot(self) -> list[Charge]:
        with self._lock:
            return list(self._charges.values())

    def total_usd(self) -> float:
        with self._lock:
            return round(sum(c.amount_usd or 0.0 for c in self._charges.values()), 8)

    def summary(self) -> str:
        with self._lock:
            charges = list(self._charges.values())
        priced = [c for c in charges if c.amount_usd is not None]
        used = sum(c.amount_usd or 0.0 for c in priced if not c.estimate)
        est = sum(c.amount_usd or 0.0 for c in priced if c.estimate)
        unpriced = sum(c.amount_usd is None for c in charges)
        return (
            f"**本次启动累计**：${self.total_usd():.4f} USD · {len(charges)} 次"
            + (f"（含 usage 估算 ${used:.4f}，其余为预估价 ${est:.4f}）" if priced else "")
            + (f"；另有 {unpriced} 次待核算（按实际 usage / tokens）" if unpriced else "")
            + f"\n\n{BILLING_DISCLAIMER}  \n{BALANCE_TEXT}"
        )


_ledger_lock = threading.Lock()
_ledger: CostLedger | None = None


def get_ledger() -> CostLedger:
    global _ledger
    with _ledger_lock:
        if _ledger is None:
            _ledger = CostLedger()
        return _ledger


def reset_ledger() -> CostLedger:
    global _ledger
    with _ledger_lock:
        _ledger = CostLedger()
        return _ledger


def record_sync_estimate(params: Any, provider: str, mode: str = "standard") -> str:
    """Called once for each synchronous request that is about to be dispatched."""
    estimate = estimate_cost(provider, params.model_name, mode, params.image_size)
    key = get_ledger().charge(provider=provider, model=params.model_name, mode=mode,
                              amount=estimate.amount_usd, basis=estimate.basis)
    return key
