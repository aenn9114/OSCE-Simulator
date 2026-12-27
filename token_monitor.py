from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


# Tarif acuan per 1 juta token (USD); None berarti harga belum terkonfigurasi (tidak dikarang).
DEFAULT_MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.8-flash": {"input": 1.50, "cached_input": 0.15, "output": 7.50},
    "gemini-3.6-flash": {"input": 1.50, "cached_input": 0.15, "output": 7.50},
}


@dataclass
class TokenCallRecord:
    timestamp: str
    provider: str
    model: str
    purpose: str
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None
    is_actual_usage: bool


@dataclass
class TokenMonitor:
    """
    Pencatat penggunaan token aktual dari response.usage_metadata Gemini API.
    Tidak mengarang angka token bila metadata tidak tersedia.
    """

    pricing_usd_per_1m: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MODEL_PRICING_USD_PER_1M.items()}
    )
    records: list[TokenCallRecord] = field(default_factory=list)
    gemini_calls: int = 0
    fallback_calls: int = 0

    def register_model_pricing(self, model: str, *, input_rate: float, output_rate: float, cached_rate: float = 0.0) -> None:
        key = (model or "").removeprefix("models/").strip()
        if key:
            self.pricing_usd_per_1m[key] = {
                "input": float(input_rate),
                "cached_input": float(cached_rate),
                "output": float(output_rate),
            }

    def _estimate_cost(
        self,
        model: str,
        prompt_tokens: int | None,
        cached_tokens: int | None,
        output_tokens: int | None,
    ) -> float | None:
        clean_model = (model or "").removeprefix("models/").strip()
        rates = self.pricing_usd_per_1m.get(clean_model)
        if not rates or prompt_tokens is None or output_tokens is None:
            return None

        cached = max(0, min(cached_tokens or 0, prompt_tokens))
        billable_input = max(0, prompt_tokens - cached)
        out_tok = max(0, output_tokens)

        cost = (
            (billable_input / 1_000_000.0) * rates.get("input", 0.0)
            + (cached / 1_000_000.0) * rates.get("cached_input", 0.0)
            + (out_tok / 1_000_000.0) * rates.get("output", 0.0)
        )
        return round(cost, 8)

    def record_gemini_response(self, *, model: str, purpose: str, response: Any) -> TokenCallRecord:
        self.gemini_calls += 1
        usage = getattr(response, "usage_metadata", None)

        prompt_tok = getattr(usage, "prompt_token_count", None) if usage is not None else None
        cached_tok = getattr(usage, "cached_content_token_count", None) if usage is not None else None
        output_tok = getattr(usage, "candidates_token_count", None) if usage is not None else None
        total_tok = getattr(usage, "total_token_count", None) if usage is not None else None

        is_actual = any(v is not None for v in (prompt_tok, output_tok, total_tok))
        cost_usd = self._estimate_cost(model, prompt_tok, cached_tok, output_tok) if is_actual else None

        rec = TokenCallRecord(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            provider="gemini",
            model=(model or "").removeprefix("models/"),
            purpose=purpose,
            prompt_tokens=int(prompt_tok) if prompt_tok is not None else None,
            cached_tokens=int(cached_tok) if cached_tok is not None else None,
            output_tokens=int(output_tok) if output_tok is not None else None,
            total_tokens=int(total_tok) if total_tok is not None else None,
            estimated_cost_usd=cost_usd,
            is_actual_usage=is_actual,
        )
        self.records.append(rec)
        return rec

    def record_fallback_call(self, *, provider: str, model: str, purpose: str) -> TokenCallRecord:
        self.fallback_calls += 1
        rec = TokenCallRecord(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            provider=provider,
            model=model,
            purpose=purpose,
            prompt_tokens=None,
            cached_tokens=None,
            output_tokens=None,
            total_tokens=None,
            estimated_cost_usd=None,
            is_actual_usage=False,
        )
        self.records.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        actual_records = [r for r in self.records if r.is_actual_usage]
        prompt_sum = sum(r.prompt_tokens or 0 for r in actual_records)
        cached_sum = sum(r.cached_tokens or 0 for r in actual_records)
        output_sum = sum(r.output_tokens or 0 for r in actual_records)
        total_sum = sum(r.total_tokens or 0 for r in actual_records)

        cost_values = [r.estimated_cost_usd for r in actual_records if r.estimated_cost_usd is not None]
        total_cost_usd = round(sum(cost_values), 8) if cost_values else None
        last_rec = self.records[-1] if self.records else None

        return {
            "gemini_calls": self.gemini_calls,
            "fallback_calls": self.fallback_calls,
            "records_with_usage_metadata": len(actual_records),
            "prompt_tokens": prompt_sum if actual_records else None,
            "cached_tokens": cached_sum if actual_records else None,
            "output_tokens": output_sum if actual_records else None,
            "total_tokens": total_sum if actual_records else None,
            "estimated_cost_usd": total_cost_usd,
            "last_call": asdict(last_rec) if last_rec else None,
        }