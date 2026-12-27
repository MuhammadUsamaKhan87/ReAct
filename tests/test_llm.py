"""Runs the real SDK against a local stand-in for the API to check what goes over the wire."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from react_agent.llm import LLMError, OpenAILLM, tool_output, user_message
from react_agent.tools import default_toolbox


@pytest.fixture
def api(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body = self.server.replies.pop(0)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies = [], []
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield server
    server.shutdown()
    server.server_close()


def response(*output, status="completed", **extra):
    return 200, {"id": "resp_1", "object": "response", "created_at": 1, "model": "m", "status": status,
                 "output": list(output), "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                 **extra}


def said(text, phase="final_answer"):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": phase,
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


REASONING = {"type": "reasoning", "id": "rs_1", "encrypted_content": "secret",
             "summary": [{"type": "summary_text", "text": "Need a sum."}]}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "calculator",
        "arguments": '{"expression": "1+1"}', "status": "completed"}
QUESTION = [user_message("1+1?")]


def test_tool_call_round_trip(api):
    note = said("Adding.", phase="commentary")
    api.replies = [response(REASONING, note, CALL), response(said("2"))]
    llm, tools = OpenAILLM(summaries=True), default_toolbox().schemas()
    reply = llm.step("sys", QUESTION, tools)
    assert (reply.thinking, reply.text) == ("Need a sum.", "")
    assert reply.calls[0].input == {"expression": "1+1"}

    history = [*QUESTION, *reply.items, tool_output(reply.calls[0], "2")]
    final = llm.step("sys", history, tools, allow_tools=False)
    assert (final.text, final.stop_reason) == ("2", "done")
    first, second = api.requests
    assert first["tool_choice"] == "auto" and second["tool_choice"] == "none"
    assert first["store"] is False and first["tools"][0]["parameters"]["required"][0] == "reason"
    # The model's own items, encrypted reasoning included, must go back exactly as they came.
    assert second["input"][1:4] == [REASONING, note, CALL]
    assert second["input"][4] == {"type": "function_call_output", "call_id": "call_1", "output": "2"}


def test_truncated_tool_call_is_not_run(api):
    api.replies = [response(CALL, status="incomplete", incomplete_details={"reason": "max_output_tokens"})]
    reply = OpenAILLM().step("s", QUESTION, [])
    assert reply.calls == [] and reply.stop_reason == "max_output_tokens"


def test_invalid_arguments_are_passed_on_as_text(api):
    api.replies = [response({**CALL, "arguments": "{oops"})]
    assert OpenAILLM().step("s", QUESTION, []).calls[0].input == "{oops"


def test_ask_json(api):
    refusal = {**said(""), "content": [{"type": "refusal", "refusal": "no"}]}
    api.replies = [response(said('{"a": 1}')), response(refusal)]
    llm = OpenAILLM()
    assert llm.ask_json("s", "p", {"type": "object"}) == {"a": 1}
    assert api.requests[0]["text"]["format"]["type"] == "json_schema"
    with pytest.raises(LLMError, match="refusal"):
        llm.ask_json("s", "p", {"type": "object"})


@pytest.mark.parametrize("status, code, complaint", [
    (401, "invalid_api_key", "rejected the API key"),
    (429, "insufficient_quota", "no credit left"),
    (404, "model_not_found", "error 404"),
])
def test_api_errors_become_llm_errors(api, status, code, complaint):
    api.replies = [(status, {"error": {"message": "no", "type": "x", "code": code}})] * 3
    with pytest.raises(LLMError, match=complaint):
        OpenAILLM().step("s", QUESTION, [])


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(LLMError, match=".env"):
        OpenAILLM()
