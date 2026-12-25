"""LangSmith tracing with names and merchants removed BEFORE anything leaves the machine."""
import os

from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from app.guardrails import redact


def build_tracer(settings, private_terms: list):
    """Return (tracer, client), or (None, None) when tracing is off."""
    # Switch off LangChain's automatic tracing: it would send data without redaction
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    if not (settings.trace and settings.langsmith_key):
        return None, None
    client = Client(api_key=settings.langsmith_key,
                    anonymizer=create_anonymizer(lambda text, path: redact(text, private_terms)))
    return LangChainTracer(project_name=settings.langsmith_project, client=client), client
