"""Write crates/eval/tests/fixtures/http-inference-golden.json: what the HTTP judge client
(`judges/inference.InferenceClient.chat_json`) sends and returns for scripted provider answers
from a local stand-in server: each request's path, auth headers, and JSON body, the waits
between retries, the activity events (elapsed times removed), and the result or error with its
attempt count and provider code and message. The Rust client must match. Every value is
synthetic; nothing reaches a real provider. Temporary: it goes with the Python package at the
cutover.

    .venv/bin/python scripts/golden_http_inference.py
"""

from __future__ import annotations

import http.server
import json
import os
import re
import threading
from pathlib import Path

from weave_agent_signals.judges import inference

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "http-inference-golden.json"
SCHEMA = {
    "name": "judge_verdict",
    "schema": {
        "type": "object",
        "properties": {"score": {"type": "number"}},
        "required": ["score"],
        "additionalProperties": False,
    },
    "examples": [{"score": 0.75}],
}


def completion(content='{"score":0.75}', finish="stop", completion_tokens=None, details=None):
    usage = {"total_tokens": 7, "prompt_tokens": 5}
    if completion_tokens is not None:
        usage["completion_tokens"] = completion_tokens
    if details is not None:
        usage["completion_tokens_details"] = details
    return {
        "status": 200,
        "json": {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "model": "resolved-model",
            "usage": usage,
        },
    }


def error(status, message, code="unsupported_value", param="response_format", kind=None):
    return {
        "status": status,
        "json": {
            "error": {
                "message": message,
                "type": kind or "invalid_request_error",
                "param": param,
                "code": code,
            }
        },
    }


OK = completion()
GLM = "zai-org/GLM-5.3"
SCENARIOS = [
    ("openai schema", "openai", "gpt-x", True, "default", [[OK]]),
    ("openai no schema", "openai", "gpt-x", False, "default", [[OK]]),
    ("wandb reasoning off", "wandb", "deepseek-ai/D", True, "disabled", [[OK]]),
    ("wandb glm reasoning off", "wandb", GLM, True, "disabled", [[OK]]),
    (
        "rate limit then ok",
        "openai",
        "gpt-x",
        True,
        "default",
        [[{"status": 429, "json": {}, "headers": {"retry-after": "2.5"}}, OK]],
    ),
    (
        "rate limit retry-after junk",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                {"status": 429, "json": {}, "headers": {"retry-after": "soon"}},
                {"status": 429, "json": {}},
                OK,
            ]
        ],
    ),
    (
        "rate limit exhausted",
        "openai",
        "gpt-x",
        True,
        "default",
        [[{"status": 429, "json": {"error": {"message": "slow down", "code": "rate_limit"}}}] * 3],
    ),
    (
        "insufficient quota",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(429, "You exceeded your quota", code="insufficient_quota")]],
    ),
    (
        "quota by type",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[error(429, "no credits", code=None, kind="credit_balance_exhausted")]],
    ),
    (
        "server errors",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                {"status": 500, "json": {}},
                {"status": 502, "json": {}},
                {"status": 503, "json": {"error": {"message": "down"}}},
            ]
        ],
    ),
    (
        "wandb server error recovers",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[{"status": 503, "json": {}}, OK]],
    ),
    (
        "credits disabled 402",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[error(402, "Payment required", code="payment_required")]],
    ),
    (
        "explicit schema rejection",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(400, "response_format json_schema is not supported by this model"), OK]],
    ),
    (
        "param code rejection",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(400, "bad", code="unsupported_parameter"), OK]],
    ),
    (
        "wandb unimplemented keyword",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [
            [
                error(
                    400,
                    'Grammar error: Unimplemented keys: ["additionalProperties"]',
                    code=None,
                    param=None,
                ),
                OK,
            ]
        ],
    ),
    (
        "schema validation not fallback",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(400, "json_schema validation failed: schema is invalid")]],
    ),
    (
        "auth not fallback",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(401, "Invalid api_key=sk-secret-1 for json_schema", code="invalid_api_key")]],
    ),
    (
        "bearer redacted",
        "openai",
        "gpt-x",
        True,
        "default",
        [[error(403, "Header Bearer abc.def rejected; token: xyz", code="forbidden")]],
    ),
    (
        "context rejection",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                error(
                    400,
                    "This model's maximum context length is 8192 tokens",
                    code="context_length_exceeded",
                )
            ]
        ],
    ),
    (
        "negative max tokens",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[error(400, "max_tokens must be at least 1, got -12", code=None)]],
    ),
    (
        "context 413 text",
        "openai",
        "gpt-x",
        False,
        "default",
        [[{"status": 413, "text": "Prompt is too long"}]],
    ),
    ("non-json body", "openai", "gpt-x", True, "default", [[{"status": 200, "text": "<html>"}]]),
    (
        "rate then non-json",
        "openai",
        "gpt-x",
        True,
        "default",
        [[{"status": 429, "json": {}}, {"status": 200, "text": "nope"}]],
    ),
    (
        "missing choices",
        "openai",
        "gpt-x",
        True,
        "default",
        [[{"status": 200, "json": {"model": "m"}}]],
    ),
    (
        "content not string",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                {
                    "status": 200,
                    "json": {"choices": [{"message": {"content": None}, "finish_reason": 5}]},
                }
            ]
        ],
    ),
    (
        "invalid json below limit",
        "openai",
        "gpt-x",
        True,
        "default",
        [[completion("not json", completion_tokens=10)]],
    ),
    (
        "exhaustion then ok",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                completion(
                    '{"sc', finish="length", completion_tokens=100, details={"reasoning_tokens": 90}
                ),
                completion(completion_tokens=20),
            ]
        ],
    ),
    (
        "exhaustion twice",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                completion("", finish="length", completion_tokens=100),
                completion("{", finish="length", completion_tokens=150),
            ]
        ],
    ),
    (
        "wandb exhaustion then ok",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[completion("", finish="length", completion_tokens=100), OK]],
    ),
    (
        "glm exhaustion thrice",
        "wandb",
        GLM,
        True,
        "default",
        [[completion("", finish="length", completion_tokens=100)] * 3],
    ),
    (
        "exhaustion retry fails",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [completion("", finish="length", completion_tokens=100), error(500, "x")]
            + [{"status": 500, "json": {}}] * 2
        ],
    ),
    (
        "fallback then rate fail",
        "openai",
        "gpt-x",
        True,
        "default",
        [
            [
                {"status": 429, "json": {}},
                error(400, "json_schema is unsupported"),
                {"status": 429, "json": {}},
                {"status": 429, "json": {}},
                {"status": 429, "json": {}},
            ]
        ],
    ),
    (
        "wandb recovery reused",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[{"status": 503, "json": {}}, OK], [OK]],
    ),
    ("connection closed then ok", "openai", "gpt-x", True, "default", [[{"close": True}, OK]]),
    (
        "connection closed thrice",
        "wandb",
        "deepseek-ai/D",
        True,
        "default",
        [[{"close": True}] * 3],
    ),
]


class Stub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    answers: list = []
    seen: list = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        Stub.seen.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "project": self.headers.get("OpenAI-Project"),
                "body": body,
            }
        )
        answer = Stub.answers.pop(0)
        if answer.get("close"):
            self.close_connection = True
            self.connection.shutdown(2)
            return
        data = (json.dumps(answer["json"]) if "json" in answer else answer["text"]).encode()
        self.send_response(answer["status"])
        for key, value in answer.get("headers", {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def mask(event):
    event = {k: v for k, v in event.items() if k != "elapsed_seconds"}
    if isinstance(event.get("message"), str):
        event["message"] = re.sub(r"\d+\.\ds\b", "<s>", event["message"])
    return event


def outcome(call):
    try:
        parsed, response = call()
    except Exception as error:  # noqa: BLE001 - the golden records each failure
        found = {
            "type": type(error).__name__,
            "transport_request_count": getattr(error, "_transport_request_count", None),
            "provider_error_code": getattr(error, "_provider_error_code", None),
            "provider_error_message": getattr(error, "_provider_error_message", None),
        }
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None and not isinstance(error, inference.InferenceOutputExceeded):
            found["status"] = status
        prior = (
            error.response
            if isinstance(error, inference.InferenceOutputExceeded)
            else getattr(error, "_inference_response", None)
        )
        if prior is not None:
            found["response"] = dump(prior)
        return {"error": found}
    return {"ok": {"parsed": parsed, "response": dump(response)}}


def dump(response):
    return {
        "content": response.content,
        "model": response.model,
        "usage": dict(response.usage),
        "output_mode": response.output_mode,
        "schema_name": response.schema_name,
        "schema_fallback_reason": response.schema_fallback_reason,
        "transport_request_count": response.transport_request_count,
        "raw_output_digest": response.raw_output_digest,
        "response_diagnostics": [d.model_dump(mode="json") for d in response.response_diagnostics],
    }


def text() -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    saved = (
        inference.INFERENCE_BASE,
        inference.OPENAI_BASE,
        inference.time.sleep,
        dict(os.environ),
    )
    try:
        return _cases(base)
    finally:
        inference.INFERENCE_BASE, inference.OPENAI_BASE, inference.time.sleep, env = saved
        os.environ.clear()
        os.environ.update(env)
        server.shutdown()


def _cases(base: str) -> str:
    inference.INFERENCE_BASE = base + "/wandb/v1"
    inference.OPENAI_BASE = base + "/openai/v1"
    os.environ.update(WANDB_API_KEY="wandb-key", OPENAI_API_KEY="openai-key")
    sleeps: list[float] = []
    inference.time.sleep = sleeps.append
    schema = inference.JsonSchemaSpec(SCHEMA["name"], SCHEMA["schema"], tuple(SCHEMA["examples"]))
    cases = []
    for name, backend, model, with_schema, reasoning, calls in SCENARIOS:
        client = inference.InferenceClient(entity="team", project="evals", backend=backend)
        events: list = []
        client.set_activity(events.append)
        Stub.seen, sleeps[:] = [], []
        results = []
        for answers in calls:
            Stub.answers = [dict(a) for a in answers]
            results.append(
                outcome(
                    lambda: client.chat_json(
                        model=model,
                        messages=[{"role": "user", "content": "Return a verdict."}],
                        temperature=0.2,
                        max_tokens=100,
                        response_schema=schema if with_schema else None,
                        reasoning=reasoning,
                    )
                )
            )
        client.close()
        cases.append(
            {
                "name": name,
                "backend": backend,
                "model": model,
                "schema": with_schema,
                "reasoning": reasoning,
                "calls": calls,
                "results": results,
                "requests": list(Stub.seen),
                "sleeps": list(sleeps),
                "events": [mask(e) for e in events],
            }
        )
    return json.dumps({"schema": SCHEMA, "cases": cases}, ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
