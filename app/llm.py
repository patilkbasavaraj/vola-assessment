"""LLM calls through LangChain's ChatOpenAI (pointed at OpenRouter).

Adds: retries with backoff, a fallback model, a circuit breaker and a token budget.
"""
import json
import time

from langchain_openai import ChatOpenAI  # LangChain chat model; OpenRouter speaks the same API


class LLMUnavailable(Exception):
    """Raised when no model could answer. The graph then uses the rule-based planner."""


class CircuitBreaker:
    """After N failures in a row, stop calling the LLM for a while."""

    def __init__(self, max_failures: int, cooldown: float):
        self.max_failures, self.cooldown = max_failures, cooldown
        self.failures, self.opened_at = 0, None

    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.time() - self.opened_at >= self.cooldown:
            self.opened_at, self.failures = None, 0  # try again
            return False
        return True

    def success(self):
        self.failures, self.opened_at = 0, None

    def failure(self):
        self.failures += 1
        if self.failures >= self.max_failures:
            self.opened_at = time.time()


def estimate_tokens(value) -> int:
    return len(json.dumps(value, default=str)) // 4  # rough rule: 4 characters = 1 token


class OpenRouterLLM:
    def __init__(self, settings, model_factory=None):
        self.s = settings
        self.breaker = CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown)
        self.factory = model_factory  # tests pass a fake model here
        if self.factory is None and settings.api_key:
            self.factory = self._openrouter_model

    def _openrouter_model(self, model: str, max_tokens: int) -> ChatOpenAI:
        return ChatOpenAI(model=model, api_key=self.s.api_key,
                          base_url="https://openrouter.ai/api/v1", temperature=0,
                          timeout=self.s.timeout_seconds, max_retries=0,  # we retry ourselves
                          extra_body={"max_tokens": max_tokens})

    def chat(self, messages: list, budget: dict, tools: list = None, config=None,
             models: tuple = None):
        """Return the model's AIMessage. `budget` = {"left": tokens} for this request."""
        if self.factory is None:
            raise LLMUnavailable("no_api_key")
        if self.breaker.is_open():
            raise LLMUnavailable("circuit_open")

        used = estimate_tokens([m.content for m in messages]) + (estimate_tokens(tools) if tools else 0)
        max_tokens = min(self.s.max_output_tokens, budget["left"] - used)
        if max_tokens < 100:
            raise LLMUnavailable("token_budget_exceeded")

        for model in models or (self.s.model, self.s.fallback_model):
            for attempt in range(self.s.attempts_per_model):
                try:
                    chat_model = self.factory(model, max_tokens)
                    if tools:
                        chat_model = chat_model.bind_tools(tools)
                    reply = chat_model.invoke(messages, config=config)
                    if not (reply.content or reply.tool_calls or reply.invalid_tool_calls):
                        raise ValueError("empty reply")
                    self.breaker.success()
                    self._count(budget, reply, used, model)
                    return reply
                except Exception as error:  # rate limit, timeout, model removed ...
                    # A wrong key or removed model will not fix itself: go to the next model
                    if getattr(error, "status_code", None) in (400, 401, 403, 404):
                        break
                    if attempt + 1 < self.s.attempts_per_model:
                        time.sleep(self.s.backoff_seconds * 2 ** attempt)
        self.breaker.failure()
        raise LLMUnavailable("llm_unavailable")

    @staticmethod
    def _count(budget: dict, reply, estimated_input: int, model: str) -> None:
        """Use the provider's token counts when given, otherwise the estimate."""
        usage = getattr(reply, "usage_metadata", None) or {}
        tokens_in = usage.get("input_tokens", estimated_input)
        tokens_out = usage.get("output_tokens", estimate_tokens(reply.content or ""))
        budget["left"] -= tokens_in + tokens_out
        budget["input_tokens"] = budget.get("input_tokens", 0) + tokens_in
        budget["output_tokens"] = budget.get("output_tokens", 0) + tokens_out
        budget["model"] = model
