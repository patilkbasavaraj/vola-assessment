"""Workflow shape, trace redaction and evaluation metrics."""
import json

from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from app.guardrails import redact
from eval import metrics
from tests.conftest import JOSE


def test_graph_has_the_expected_nodes(pipeline):
    nodes = set(pipeline.graph.get_graph().nodes)
    assert {"input_guard", "agent", "run_tools", "rules", "output_guard"} <= nodes


def test_traces_contain_no_names_or_merchants(pipeline):
    sent = []

    class Capture(Client):
        def request_with_retries(self, method, path, **kwargs):
            body = kwargs.get("data") or kwargs.get("request_kwargs", {}).get("data") or b""
            sent.append(body.decode() if isinstance(body, bytes) else str(body))

    terms = pipeline.private_terms
    client = Capture(api_key="test", api_url="http://localhost:9", auto_batch_tracing=False,
                     info={}, anonymizer=create_anonymizer(lambda t, p: redact(t, terms)))
    from langchain_core.tracers.langchain import LangChainTracer
    pipeline.tracer = LangChainTracer(project_name="t", client=client)
    pipeline.run(JOSE, "Which merchant did I pay the most, AvalonBay or Delta?")
    pipeline.tracer.wait_for_futures()
    text = " ".join(sent)
    assert "[REDACTED]" in text
    for private in ["Jose", "BazBaz", "AvalonBay", "Delta"]:
        assert private not in text


def test_metrics():
    results = [{"total": 3099, "items": [{"amount": 2122}]}]
    assert metrics.context_precision({"a", "b"}, {"a"}) == 0.5
    assert metrics.context_recall(results, [3099, 999]) == 0.5
    assert metrics.groundedness("You spent $3,099 and $999.", {"results": results}) == 0.5


def test_dataset_upload_contains_no_names(pipeline):
    from unittest.mock import MagicMock

    from eval.upload_to_langsmith import upload

    client = MagicMock()
    client.has_dataset.return_value = False
    upload(client, pipeline.private_terms)
    examples = client.create_examples.call_args.kwargs["examples"]
    assert len(examples) == 13 and "Sarah" not in str(examples)
    assert client.push_prompt.call_count == 1
