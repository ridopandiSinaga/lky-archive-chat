"""Provider settings for the chatbot and its DeepEval judge."""

import os
from dataclasses import dataclass, field

from openai import OpenAI


LIVE_PROVIDERS = ("openai", "deepseek")
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")


def response_usage(response):
    usage = response.usage
    if usage is None:
        return dict.fromkeys(TOKEN_FIELDS, 0)
    return {
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": getattr(usage.input_tokens_details, "cached_tokens", 0) or 0,
        "output_tokens": usage.output_tokens,
    }


@dataclass(frozen=True)
class ModelSettings:
    provider: str
    model: str
    api_key: str | None = field(repr=False)
    base_url: str | None
    reasoning_effort: str

    def make_client(self, *, timeout, max_retries):
        if not self.api_key:
            raise ValueError(f"Set {self.provider.upper()}_API_KEY to use {self.provider}.")

        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=max_retries,
        )


def model_settings(*, provider=None, model=None, judge=False):
    selected = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    if not selected:
        selected = (
            "deepseek"
            if os.getenv("DEEPSEEK_API_KEY") and not os.getenv("OPENAI_API_KEY")
            else "openai"
        )
    if selected not in LIVE_PROVIDERS:
        raise ValueError("LLM_PROVIDER must be openai or deepseek.")

    prefix = selected.upper()
    default_model = "deepseek-flash" if selected == "deepseek" else "gpt-5.4-mini"
    judge_model = os.getenv(f"{prefix}_JUDGE_MODEL") if judge else None
    model_name = model or judge_model or os.getenv(f"{prefix}_MODEL") or default_model
    base_url = os.getenv(f"{prefix}_BASE_URL") or (
        "https://api.deepseek.com" if selected == "deepseek" else None
    )

    return ModelSettings(
        provider=selected,
        model=model_name,
        api_key=os.getenv(f"{prefix}_API_KEY"),
        base_url=base_url,
        reasoning_effort="none" if selected == "deepseek" else "low",
    )
