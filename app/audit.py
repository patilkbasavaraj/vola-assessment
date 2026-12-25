"""One JSON line per request. Names and merchants are removed before writing."""
import json
import logging
import os

from app.guardrails import redact


class AuditLog:
    def __init__(self, path: str, private_terms: list):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.private_terms = private_terms
        self.logger = logging.getLogger(f"audit:{path}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            handler = logging.FileHandler(path)
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.logger.addHandler(handler)

    def write(self, user_id: str, prompt: str, response: str, latency_ms: int, flags: list):
        self.logger.info(json.dumps({
            "user_id": redact(str(user_id), self.private_terms),
            # redact first, then shorten, so a name is never cut in half
            "prompt": redact(str(prompt), self.private_terms)[:200],
            "response_summary": redact(response, self.private_terms)[:120],
            "latency_ms": latency_ms,
            "guardrail_flags": flags,
        }))
